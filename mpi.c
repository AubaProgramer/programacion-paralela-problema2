/*
 * Trabajo Final: Implementacion de Programacion Paralela
 * Problema 2: Estadisticas descriptivas de un arreglo
 * Modalidad 3: MPI (Ejecucion en red con 3 o mas equipos, 1 proceso por nodo)
 * Archivo: mpi.c
 *
 * Compilacion:
 *   mpicc mpi.c -o mpi -O3 -lm
 *
 * Ejecucion en 3 laptops por red (1 proceso por nodo):
 *   mpirun -np 3 --hostfile hosts.txt ./mpi
 *
 * Ejecucion de prueba local:
 *   mpirun -np 3 ./mpi
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <mpi.h>

#define RANGO_MAX         1000000
#define CAPACIDAD_INIC    10000100
#define ARCHIVO_ENTRADA   "datos.txt"
#define MAX_MODAS_MOSTRAR 20

/* Solo el Nodo Maestro (rank 0) lee el archivo y luego lo reparte por la red */
int cargar_archivo(const char *nombre_archivo, int **arreglo_out) {
    FILE *fp = fopen(nombre_archivo, "rb");
    if (!fp) {
        fprintf(stderr, "Error [Rank 0]: No se pudo abrir '%s'.\n", nombre_archivo);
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

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0, num_procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    char nombre_nodo[MPI_MAX_PROCESSOR_NAME];
    int len_nombre = 0;
    MPI_Get_processor_name(nombre_nodo, &len_nombre);

    int *datos_globales = NULL;
    int n = 0;

    /* Lectura del archivo en Rank 0 (excluida del tiempo de procesamiento) */
    if (rank == 0) {
        printf("=== Problema 2: Estadisticas Descriptivas [Modalidad: MPI (%d nodos)] ===\n", num_procs);
        printf("Leyendo archivo '%s' en el Nodo Maestro (%s)...\n", ARCHIVO_ENTRADA, nombre_nodo);
        n = cargar_archivo(ARCHIVO_ENTRADA, &datos_globales);
        if (n <= 0) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        printf("Datos cargados: %d elementos. Iniciando distribucion y calculo en red...\n", n);
    }

    /* Mostrar que cada proceso corre en su respectivo nodo de red */
    printf(" -> [Proceso MPI %d/%d] Activo en el equipo: %s\n", rank, num_procs, nombre_nodo);
    fflush(stdout);

    int *local_freq = (int *)calloc(RANGO_MAX + 1, sizeof(int));
    int *global_freq = NULL;
    int *modas = NULL;

    if (rank == 0) {
        global_freq = (int *)calloc(RANGO_MAX + 1, sizeof(int));
        modas = (int *)malloc(MAX_MODAS_MOSTRAR * sizeof(int));
    }

    int *sendcounts = (int *)malloc((size_t)num_procs * sizeof(int));
    int *displs = (int *)malloc((size_t)num_procs * sizeof(int));

    /* Sincronizar todos los nodos antes de iniciar el cronometro */
    MPI_Barrier(MPI_COMM_WORLD);

    /* =====================================================================
     * INICIO DEL CRONOMETRO (Unicamente procesamiento distribuido en MPI)
     * ===================================================================== */
    double t_inicio = MPI_Wtime();

    /* Enviar el total de elementos N a todas las laptops */
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Calcular cuantos elementos le tocan a cada una de las 3 (o N) laptops */
    int base = n / num_procs;
    int resto = n % num_procs;
    int offset = 0;
    for (int p = 0; p < num_procs; p++) {
        sendcounts[p] = base + (p < resto ? 1 : 0);
        displs[p] = offset;
        offset += sendcounts[p];
    }

    int local_n = sendcounts[rank];
    int *local_datos = (int *)malloc((size_t)local_n * sizeof(int));

    /* Repartir el arreglo por la red desde el Nodo 0 hacia todas las laptops */
    MPI_Scatterv(datos_globales, sendcounts, displs, MPI_INT,
                 local_datos, local_n, MPI_INT,
                 0, MPI_COMM_WORLD);

    /* Pasada 1 local en cada laptop */
    unsigned long long local_suma = 0ULL;
    double local_suma_inv = 0.0;
    double local_suma_log = 0.0;
    int local_min = INT_MAX;
    int local_max = INT_MIN;

    for (int i = 0; i < local_n; i++) {
        int x = local_datos[i];
        local_suma += (unsigned long long)x;

        if (x > 0) {
            local_suma_inv += 1.0 / (double)x;
            local_suma_log += log((double)x);
        }

        if (x < local_min) local_min = x;
        if (x > local_max) local_max = x;

        if (x >= 0 && x <= RANGO_MAX) {
            local_freq[x]++;
        }
    }

    /* Compartir la suma total entre todos los nodos para calcular la Media y Varianza */
    unsigned long long global_suma = 0ULL;
    MPI_Allreduce(&local_suma, &global_suma, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    double media = (double)global_suma / (double)n;

    /* Pasada 2 local en cada laptop: Varianza */
    double local_suma_var = 0.0;
    for (int i = 0; i < local_n; i++) {
        double diff = (double)local_datos[i] - media;
        local_suma_var += diff * diff;
    }

    /* Reducir sumas flotantes, minimo, maximo e histograma hacia el Nodo 0 */
    double local_dbl[3] = { local_suma_inv, local_suma_log, local_suma_var };
    double global_dbl[3] = { 0.0, 0.0, 0.0 };
    MPI_Reduce(local_dbl, global_dbl, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    int val_min = 0, val_max = 0;
    MPI_Reduce(&local_min, &val_min, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_max, &val_max, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Reduce(local_freq, global_freq, RANGO_MAX + 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    /* Variables finales en Rank 0 */
    double mediana = 0.0;
    double varianza = 0.0;
    double desviacion_estandar = 0.0;
    double coef_variacion = 0.0;
    double media_armonica = 0.0;
    double media_geometrica = 0.0;
    int max_frecuencia = 0;
    int total_modas = 0;

    if (rank == 0) {
        double suma_inversos = global_dbl[0];
        double suma_logs     = global_dbl[1];
        double suma_var      = global_dbl[2];

        media_armonica      = (double)n / suma_inversos;
        media_geometrica    = exp(suma_logs / (double)n);
        varianza            = suma_var / (double)n;
        desviacion_estandar = sqrt(varianza);
        coef_variacion      = (desviacion_estandar / media) * 100.0;

        /* Obtener Mediana y Moda(s) del histograma global */
        long long acumulado = 0;
        long long idx1 = (n - 1) / 2;
        long long idx2 = n / 2;
        int med1 = -1, med2 = -1;

        for (int v = 0; v <= RANGO_MAX; v++) {
            int f = global_freq[v];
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
        mediana = ((double)med1 + (double)med2) / 2.0;
    }

    double t_fin = MPI_Wtime();
    double tiempo_ejecucion = t_fin - t_inicio;
    /* =====================================================================
     * FIN DEL CRONOMETRO
     * ===================================================================== */

    if (rank == 0) {
        printf("\n---------------- RESULTADOS ESTADISTICOS ----------------\n");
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
        printf("Tiempo de ejecucion (solo procesamiento MPI): %.6f segundos\n", tiempo_ejecucion);

        free(modas);
        free(global_freq);
        free(datos_globales);
    }

    free(local_datos);
    free(local_freq);
    free(sendcounts);
    free(displs);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
