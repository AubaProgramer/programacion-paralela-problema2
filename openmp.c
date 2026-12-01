/*
 * Trabajo Final: Implementacion de Programacion Paralela
 * Problema 2: Estadisticas descriptivas de un arreglo
 * Modalidad 2: OpenMP
 * Archivo: openmp.c
 *
 * Requisito: Utilizar un hilo por nucleo del procesador. Si tiene menos
 * de cuatro nucleos, utilizar al menos cuatro hilos.
 *
 * Compilacion:
 *   gcc openmp.c -o openmp -fopenmp -O3 -lm
 * Ejecucion:
 *   ./openmp
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <omp.h>

#define RANGO_MAX       1000000
#define CAPACIDAD_INIC  10000100
#define ARCHIVO_ENTRADA "datos.txt"
#define MAX_MODAS_MOSTRAR 20

/* Funcion de alta velocidad para leer el archivo de texto a un arreglo en RAM */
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
        fprintf(stderr, "Error de memoria al leer el archivo.\n");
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

int main(void) {
    /* Configurar un hilo por nucleo del procesador (minimo 4 hilos) */
    int nucleos_detectados = omp_get_num_procs();
    int num_hilos = (nucleos_detectados < 4) ? 4 : nucleos_detectados;
    omp_set_num_threads(num_hilos);

    printf("=========================================================\n");
    printf("Integrantes:\n");
    printf("  - ANGUIANO GARCIA ANGEL YAHIR GUADALUPE\n");
    printf("  - FIGUEROA ROBLES AXEL ISRAEL\n");
    printf("=========================================================\n");
    printf("=== Problema 2: Estadisticas Descriptivas [Modalidad: OPENMP] ===\n");
    printf("Nucleos detectados en el procesador : %d\n", nucleos_detectados);
    printf("Hilos OpenMP configurados           : %d\n", num_hilos);
    printf("Leyendo archivo '%s' (excluido del tiempo de procesamiento)...\n", ARCHIVO_ENTRADA);

    int *datos = NULL;
    int n = cargar_archivo(ARCHIVO_ENTRADA, &datos);
    if (n <= 0) {
        return EXIT_FAILURE;
    }
    printf("Datos cargados en el arreglo: %d elementos.\n\n", n);

    int *freq = (int *)calloc(RANGO_MAX + 1, sizeof(int));
    int *modas = (int *)malloc(MAX_MODAS_MOSTRAR * sizeof(int));
    if (!freq || !modas) {
        fprintf(stderr, "Error al reservar memoria auxiliar.\n");
        free(datos);
        return EXIT_FAILURE;
    }

    /* =====================================================================
     * INICIO DEL CRONOMETRO (Unicamente procesamiento con OpenMP)
     * ===================================================================== */
    double t_inicio = omp_get_wtime();

    unsigned long long suma_total = 0ULL;
    double suma_inversos = 0.0;
    double suma_logs = 0.0;
    int val_min = INT_MAX;
    int val_max = INT_MIN;

    /* Pasada 1 paralela: Reducciones de sumas, minimo, maximo e histograma atomico */
    #pragma omp parallel for schedule(static) \
        reduction(+:suma_total, suma_inversos, suma_logs) \
        reduction(min:val_min) reduction(max:val_max)
    for (int i = 0; i < n; i++) {
        int x = datos[i];
        suma_total += (unsigned long long)x;

        if (x > 0) {
            suma_inversos += 1.0 / (double)x;
            suma_logs += log((double)x);
        }

        if (x < val_min) val_min = x;
        if (x > val_max) val_max = x;

        if (x >= 0 && x <= RANGO_MAX) {
            #pragma omp atomic
            freq[x]++;
        }
    }

    /* 1. Media (promedio) */
    double media = (double)suma_total / (double)n;

    /* 9. Media armonica */
    double media_armonica = (double)n / suma_inversos;

    /* 10. Media geometrica */
    double media_geometrica = exp(suma_logs / (double)n);

    /* Pasada 2 paralela: Varianza, Desviacion Estandar y Coeficiente de Variacion */
    double suma_var = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:suma_var)
    for (int i = 0; i < n; i++) {
        double diff = (double)datos[i] - media;
        suma_var += diff * diff;
    }

    double varianza = suma_var / (double)n;
    double desviacion_estandar = sqrt(varianza);
    double coef_variacion = (desviacion_estandar / media) * 100.0;

    /* 2. Mediana y 3. Moda(s) sobre el histograma de frecuencias */
    long long acumulado = 0;
    long long idx1 = (n - 1) / 2;
    long long idx2 = n / 2;
    int med1 = -1, med2 = -1;

    int max_frecuencia = 0;
    int total_modas = 0;

    for (int v = 0; v <= RANGO_MAX; v++) {
        int f = freq[v];
        if (f > 0) {
            acumulado += f;
            if (med1 == -1 && acumulado > idx1) med1 = v;
            if (med2 == -1 && acumulado > idx2) med2 = v;

            if (f > max_frecuencia) {
                max_frecuencia = f;
                total_modas = 1;
                modas[0] = v;
            } else if (f == max_frecuencia) {
                if (total_modas < MAX_MODAS_MOSTRAR) {
                    modas[total_modas] = v;
                }
                total_modas++;
            }
        }
    }
    double mediana = ((double)med1 + (double)med2) / 2.0;

    double t_fin = omp_get_wtime();
    double tiempo_ejecucion = t_fin - t_inicio;
    /* =====================================================================
     * FIN DEL CRONOMETRO
     * ===================================================================== */

    /* Impresion de resultados (excluida del tiempo de procesamiento) */
    printf("---------------- RESULTADOS ESTADISTICOS ----------------\n");
    printf("1.  Media (promedio)        : %.6f\n", media);
    printf("2.  Mediana                 : %.2f\n", mediana);
    printf("3.  Moda(s)                 : ");
    int mostrar = (total_modas < MAX_MODAS_MOSTRAR) ? total_modas : MAX_MODAS_MOSTRAR;
    for (int i = 0; i < mostrar; i++) {
        printf("%d%s", modas[i], (i < mostrar - 1) ? ", " : "");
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
    printf("Tiempo de ejecucion (solo procesamiento): %.6f segundos\n", tiempo_ejecucion);
    printf("=========================================================\n");
    printf("Integrantes:\n");
    printf("  - ANGUIANO GARCIA ANGEL YAHIR GUADALUPE\n");
    printf("  - FIGUEROA ROBLES AXEL ISRAEL\n");
    printf("=========================================================\n");

    free(modas);
    free(freq);
    free(datos);
    return EXIT_SUCCESS;
}
