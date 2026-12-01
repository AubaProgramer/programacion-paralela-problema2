/*
 * Trabajo Final: Implementacion de Programacion Paralela
 * Problema 2: Estadisticas descriptivas de un arreglo
 * Modalidad 4: CUDA (Procesamiento en GPU NVIDIA)
 * Archivo: cuda.cu
 *
 * Compilacion:
 *   nvcc cuda.cu -o cuda -O3
 * Ejecucion:
 *   ./cuda
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <cuda_runtime.h>

#define RANGO_MAX         1000000
#define CAPACIDAD_INIC    10000100
#define ARCHIVO_ENTRADA   "datos.txt"
#define MAX_MODAS_MOSTRAR 20

#define THREADS_PER_BLOCK 256
#define NUM_BLOCKS        256

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "Error CUDA en %s:%d -> %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

/* Funcion de alta velocidad para leer el archivo de texto en Host (CPU) */
int cargar_archivo(const char *nombre_archivo, int **arreglo_out) {
    FILE *fp = fopen(nombre_archivo, "rb");
    if (!fp) {
        fprintf(stderr, "Error: No se pudo abrir '%s'. Ejecuta primero el generador.\n", nombre_archivo);
        return -1;
    }

    fseek(fp, 0, SEEK_END);
    long tam_archivo = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    if (tam_archivo <= 0) {
        fclose(fp);
        return -1;
    }

    char *buffer = (char *)malloc((size_t)tam_archivo + 1);
    if (!buffer) {
        fclose(fp);
        return -1;
    }

    size_t leidos = fread(buffer, 1, (size_t)tam_archivo, fp);
    buffer[leidos] = '\0';
    fclose(fp);

    int capacidad = CAPACIDAD_INIC;
    int *datos = (int *)malloc((size_t)capacidad * sizeof(int));
    if (!datos) {
        free(buffer);
        return -1;
    }

    int n = 0;
    char *p = buffer;
    char *fin = buffer + leidos;

    while (p < fin) {
        while (p < fin && (*p < '0' || *p > '9')) {
            p++;
        }
        if (p >= fin) break;

        int val = 0;
        while (p < fin && (*p >= '0' && *p <= '9')) {
            val = val * 10 + (*p - '0');
            p++;
        }

        if (n >= capacidad) {
            capacidad *= 2;
            int *tmp = (int *)realloc(datos, (size_t)capacidad * sizeof(int));
            if (!tmp) {
                free(datos);
                free(buffer);
                return -1;
            }
            datos = tmp;
        }
        datos[n++] = val;
    }

    free(buffer);
    *arreglo_out = datos;
    return n;
}

/*
 * Kernel 1: Calcula en paralelo en la GPU:
 * - Suma total, suma de inversos (media armonica), suma de logaritmos (media geometrica)
 * - Valor minimo y valor maximo
 * - Histograma de frecuencias en paralelo con atomicAdd
 */
__global__ void kernel_estadisticas_pasada1(
    const int * __restrict__ d_datos,
    int n,
    unsigned long long *d_block_suma,
    double *d_block_inv,
    double *d_block_log,
    int *d_block_min,
    int *d_block_max,
    int *d_freq
) {
    __shared__ unsigned long long s_suma[THREADS_PER_BLOCK];
    __shared__ double s_inv[THREADS_PER_BLOCK];
    __shared__ double s_log[THREADS_PER_BLOCK];
    __shared__ int s_min[THREADS_PER_BLOCK];
    __shared__ int s_max[THREADS_PER_BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    unsigned long long local_suma = 0ULL;
    double local_inv = 0.0;
    double local_log = 0.0;
    int local_min = INT_MAX;
    int local_max = INT_MIN;

    /* Grid-stride loop sobre los >10,000,000 de elementos */
    for (int i = idx; i < n; i += stride) {
        int x = d_datos[i];
        local_suma += (unsigned long long)x;

        if (x > 0) {
            local_inv += 1.0 / (double)x;
            local_log += log((double)x);
        }

        if (x < local_min) local_min = x;
        if (x > local_max) local_max = x;

        if (x >= 0 && x <= RANGO_MAX) {
            atomicAdd(&d_freq[x], 1);
        }
    }

    s_suma[tid] = local_suma;
    s_inv[tid]  = local_inv;
    s_log[tid]  = local_log;
    s_min[tid]  = local_min;
    s_max[tid]  = local_max;
    __syncthreads();

    /* Reduccion en arbol dentro de la memoria compartida del bloque */
    for (int salto = blockDim.x / 2; salto > 0; salto >>= 1) {
        if (tid < salto) {
            s_suma[tid] += s_suma[tid + salto];
            s_inv[tid]  += s_inv[tid + salto];
            s_log[tid]  += s_log[tid + salto];
            if (s_min[tid + salto] < s_min[tid]) s_min[tid] = s_min[tid + salto];
            if (s_max[tid + salto] > s_max[tid]) s_max[tid] = s_max[tid + salto];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_block_suma[blockIdx.x] = s_suma[0];
        d_block_inv[blockIdx.x]  = s_inv[0];
        d_block_log[blockIdx.x]  = s_log[0];
        d_block_min[blockIdx.x]  = s_min[0];
        d_block_max[blockIdx.x]  = s_max[0];
    }
}

/*
 * Kernel 2: Calcula en paralelo en la GPU la suma de diferencias al cuadrado
 * respecto a la media para obtener la Varianza, Desviacion Estandar y CV.
 */
__global__ void kernel_varianza_pasada2(
    const int * __restrict__ d_datos,
    int n,
    double media,
    double *d_block_var
) {
    __shared__ double s_var[THREADS_PER_BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    double local_var = 0.0;
    for (int i = idx; i < n; i += stride) {
        double diff = (double)d_datos[i] - media;
        local_var += diff * diff;
    }

    s_var[tid] = local_var;
    __syncthreads();

    for (int salto = blockDim.x / 2; salto > 0; salto >>= 1) {
        if (tid < salto) {
            s_var[tid] += s_var[tid + salto];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_block_var[blockIdx.x] = s_var[0];
    }
}

int main(void) {
    printf("=========================================================\n");
    printf("Integrantes:\n");
    printf("  - ANGUIANO GARCIA ANGEL YAHIR GUADALUPE\n");
    printf("  - FIGUEROA ROBLES AXEL ISRAEL\n");
    printf("=========================================================\n");
    printf("=== Problema 2: Estadisticas Descriptivas [Modalidad: CUDA (GPU)] ===\n");

    int device_id = 0;
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));
    printf("GPU detectada: %s (Multiprocesadores: %d)\n", props.name, props.multiProcessorCount);
    printf("Leyendo archivo '%s' (excluido del tiempo de procesamiento)...\n", ARCHIVO_ENTRADA);

    int *h_datos = NULL;
    int n = cargar_archivo(ARCHIVO_ENTRADA, &h_datos);
    if (n <= 0) {
        return EXIT_FAILURE;
    }
    printf("Datos cargados en Host: %d elementos.\n\n", n);

    /* Reservar buffers en Host y Device (GPU) */
    int *h_freq  = (int *)malloc((RANGO_MAX + 1) * sizeof(int));
    int *h_modas = (int *)malloc(MAX_MODAS_MOSTRAR * sizeof(int));

    unsigned long long h_block_suma[NUM_BLOCKS];
    double h_block_inv[NUM_BLOCKS];
    double h_block_log[NUM_BLOCKS];
    double h_block_var[NUM_BLOCKS];
    int h_block_min[NUM_BLOCKS];
    int h_block_max[NUM_BLOCKS];

    int *d_datos = NULL, *d_freq = NULL;
    unsigned long long *d_block_suma = NULL;
    double *d_block_inv = NULL, *d_block_log = NULL, *d_block_var = NULL;
    int *d_block_min = NULL, *d_block_max = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_datos, (size_t)n * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_freq, (RANGO_MAX + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_suma, NUM_BLOCKS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_inv,  NUM_BLOCKS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_log,  NUM_BLOCKS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_var,  NUM_BLOCKS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_min,  NUM_BLOCKS * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_max,  NUM_BLOCKS * sizeof(int)));

    /* Eventos de CUDA para medir el tiempo exacto de procesamiento */
    cudaEvent_t ev_inicio, ev_fin;
    CUDA_CHECK(cudaEventCreate(&ev_inicio));
    CUDA_CHECK(cudaEventCreate(&ev_fin));

    /* =====================================================================
     * INICIO DEL CRONOMETRO (Unicamente procesamiento en GPU)
     * ===================================================================== */
    CUDA_CHECK(cudaEventRecord(ev_inicio, 0));

    CUDA_CHECK(cudaMemcpy(d_datos, h_datos, (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_freq, 0, (RANGO_MAX + 1) * sizeof(int)));

    /* Lanzar Kernel 1 en la GPU */
    kernel_estadisticas_pasada1<<<NUM_BLOCKS, THREADS_PER_BLOCK>>>(
        d_datos, n, d_block_suma, d_block_inv, d_block_log, d_block_min, d_block_max, d_freq
    );
    CUDA_CHECK(cudaGetLastError());

    /* Copiar resultados parciales de los bloques de vuelta al Host */
    CUDA_CHECK(cudaMemcpy(h_block_suma, d_block_suma, NUM_BLOCKS * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_block_inv,  d_block_inv,  NUM_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_block_log,  d_block_log,  NUM_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_block_min,  d_block_min,  NUM_BLOCKS * sizeof(int),    cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_block_max,  d_block_max,  NUM_BLOCKS * sizeof(int),    cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_freq,       d_freq,       (RANGO_MAX + 1) * sizeof(int), cudaMemcpyDeviceToHost));

    unsigned long long suma_total = 0ULL;
    double suma_inversos = 0.0;
    double suma_logs = 0.0;
    int val_min = INT_MAX;
    int val_max = INT_MIN;

    for (int b = 0; b < NUM_BLOCKS; b++) {
        suma_total    += h_block_suma[b];
        suma_inversos += h_block_inv[b];
        suma_logs     += h_block_log[b];
        if (h_block_min[b] < val_min) val_min = h_block_min[b];
        if (h_block_max[b] > val_max) val_max = h_block_max[b];
    }

    double media            = (double)suma_total / (double)n;
    double media_armonica   = (double)n / suma_inversos;
    double media_geometrica = exp(suma_logs / (double)n);

    /* Lanzar Kernel 2 en la GPU para la Varianza */
    kernel_varianza_pasada2<<<NUM_BLOCKS, THREADS_PER_BLOCK>>>(
        d_datos, n, media, d_block_var
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_block_var, d_block_var, NUM_BLOCKS * sizeof(double), cudaMemcpyDeviceToHost));

    double suma_var = 0.0;
    for (int b = 0; b < NUM_BLOCKS; b++) {
        suma_var += h_block_var[b];
    }

    double varianza            = suma_var / (double)n;
    double desviacion_estandar = sqrt(varianza);
    double coef_variacion      = (desviacion_estandar / media) * 100.0;

    /* Obtener Mediana y Moda(s) del histograma calculado por la GPU */
    long long acumulado = 0;
    long long idx1 = (n - 1) / 2;
    long long idx2 = n / 2;
    int med1 = -1, med2 = -1;

    int max_frecuencia = 0;
    int total_modas = 0;

    for (int v = 0; v <= RANGO_MAX; v++) {
        int f = h_freq[v];
        if (f > 0) {
            acumulado += f;
            if (med1 == -1 && acumulado > idx1) med1 = v;
            if (med2 == -1 && acumulado > idx2) med2 = v;

            if (f > max_frecuencia) {
                max_frecuencia = f;
                total_modas = 1;
                h_modas[0] = v;
            } else if (f == max_frecuencia) {
                if (total_modas < MAX_MODAS_MOSTRAR) {
                    h_modas[total_modas] = v;
                }
                total_modas++;
            }
        }
    }
    double mediana = ((double)med1 + (double)med2) / 2.0;

    CUDA_CHECK(cudaEventRecord(ev_fin, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_fin));

    float tiempo_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&tiempo_ms, ev_inicio, ev_fin));
    double tiempo_ejecucion = (double)tiempo_ms / 1000.0;
    /* =====================================================================
     * FIN DEL CRONOMETRO
     * ===================================================================== */

    printf("---------------- RESULTADOS ESTADISTICOS ----------------\n");
    printf("1.  Media (promedio)        : %.6f\n", media);
    printf("2.  Mediana                 : %.2f\n", mediana);
    printf("3.  Moda(s)                 : ");
    int mostrar = (total_modas < MAX_MODAS_MOSTRAR) ? total_modas : MAX_MODAS_MOSTRAR;
    for (int i = 0; i < mostrar; i++) {
        printf("%d%s", h_modas[i], (i < mostrar - 1) ? ", " : "");
    }
    if (total_modas > MAX_MODAS_MOSTRAR) {
        printf(" ... (%d modas en total)", total_modas);
    }
    printf(" (frecuencia: %d apariciones)\n", max_frecuencia);
    printf("4.  Desviacion estandar     : %.6f\n", desviacion_estandar);
    printf("5.  Varianza                : %.6f\n", varianza);
    printf("6.  Valor maximo            : %d\n", val_max);
    printf("7.  Valor minimo            : %d\n", val_min);
    printf("8.  Coeficiente de variacion: %.6f %% (%.6f)\n", coef_variacion, desviacion_estandar / media);
    printf("9.  Media armonica          : %.6f\n", media_armonica);
    printf("10. Media geometrica        : %.6f\n", media_geometrica);
    printf("---------------------------------------------------------\n");
    printf("Tiempo de ejecucion (solo procesamiento GPU): %.6f segundos (%.3f ms)\n",
           tiempo_ejecucion, tiempo_ms);
    printf("=========================================================\n");
    printf("Integrantes:\n");
    printf("  - ANGUIANO GARCIA ANGEL YAHIR GUADALUPE\n");
    printf("  - FIGUEROA ROBLES AXEL ISRAEL\n");
    printf("=========================================================\n");

    CUDA_CHECK(cudaEventDestroy(ev_inicio));
    CUDA_CHECK(cudaEventDestroy(ev_fin));
    CUDA_CHECK(cudaFree(d_datos));
    CUDA_CHECK(cudaFree(d_freq));
    CUDA_CHECK(cudaFree(d_block_suma));
    CUDA_CHECK(cudaFree(d_block_inv));
    CUDA_CHECK(cudaFree(d_block_log));
    CUDA_CHECK(cudaFree(d_block_var));
    CUDA_CHECK(cudaFree(d_block_min));
    CUDA_CHECK(cudaFree(d_block_max));

    free(h_modas);
    free(h_freq);
    free(h_datos);
    return EXIT_SUCCESS;
}
