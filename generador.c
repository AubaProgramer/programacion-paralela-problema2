/*
 * Trabajo Final: Implementacion de Programacion Paralela
 * Problema 2: Estadisticas descriptivas de un arreglo
 * Archivo: generador.c
 *
 * Descripcion:
 * Genera de forma paralela (con OpenMP) mas de 10,000,000 de numeros
 * en el rango [1, 1,000,000] (dentro del rango 0 a 1,000,000, evitando el 0
 * para no indeterminar la media armonica ni la media geometrica) y los
 * guarda en el archivo de texto plano "datos.txt".
 *
 * Nota: Se usan 10,000,080 datos porque es > 10,000,000 y ademas es
 * divisible exactamente entre 3 laptops (3,333,360 c/u) y 4 laptops (2,500,020 c/u).
 *
 * Compilacion:
 *   gcc generador.c -o generador -fopenmp -O3
 * Ejecucion:
 *   ./generador
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>

#define TOTAL_DATOS 10000080
#define RANGO_MIN   1
#define RANGO_MAX   1000000
#define ARCHIVO_SALIDA "datos.txt"

/*
 * Generador pseudoaleatorio Xorshift32 (thread-safe).
 * Se usa en lugar de rand() porque en Windows RAND_MAX es solo 32,767
 * y necesitamos cubrir todo el rango hasta 1,000,000 de forma uniforme.
 */
static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

int main(void) {
    printf("=== Generador Paralelo de Datos (Problema 2) ===\n");
    printf("Cantidad de numeros a generar: %d\n", TOTAL_DATOS);
    printf("Rango: [%d, %d]\n", RANGO_MIN, RANGO_MAX);

    int *datos = (int *)malloc((size_t)TOTAL_DATOS * sizeof(int));
    if (!datos) {
        fprintf(stderr, "Error: No se pudo reservar memoria para generar los datos.\n");
        return EXIT_FAILURE;
    }

    double t_inicio = omp_get_wtime();
    int num_hilos = 8;

    /* Fijamos 8 hilos en el generador para que genere EXACTAMENTE los mismos
     * 10,000,080 numeros en cualquier equipo (Windows, Linux o Google Colab) */
    omp_set_num_threads(num_hilos);

    /* Generacion en paralelo con OpenMP */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        #pragma omp single
        {
            num_hilos = omp_get_num_threads();
            printf("Generando datos en paralelo con %d hilos...\n", num_hilos);
        }

        /* Semilla unica por hilo */
        uint32_t semilla = 2463534242U + (uint32_t)(tid * 7919 + 1);

        #pragma omp for schedule(static)
        for (int i = 0; i < TOTAL_DATOS; i++) {
            uint32_t r = xorshift32(&semilla);
            datos[i] = RANGO_MIN + (int)(r % (uint32_t)(RANGO_MAX - RANGO_MIN + 1));
        }
    }

    double t_gen = omp_get_wtime() - t_inicio;
    printf("Datos generados en memoria en %.4f segundos.\n", t_gen);
    printf("Guardando en '%s'...\n", ARCHIVO_SALIDA);

    FILE *fp = fopen(ARCHIVO_SALIDA, "wb");
    if (!fp) {
        fprintf(stderr, "Error: No se pudo crear el archivo '%s'.\n", ARCHIVO_SALIDA);
        free(datos);
        return EXIT_FAILURE;
    }

    /* Buffer de escritura de 4 MB para guardar los 10 millones de numeros rapido */
    setvbuf(fp, NULL, _IOFBF, 4 * 1024 * 1024);

    char linea_buf[65536];
    size_t pos = 0;

    for (int i = 0; i < TOTAL_DATOS; i++) {
        /* Convertir entero a texto rapido en buffer */
        int val = datos[i];
        char temp[16];
        int len = 0;
        do {
            temp[len++] = (char)('0' + (val % 10));
            val /= 10;
        } while (val > 0);

        if (pos + (size_t)len + 2 >= sizeof(linea_buf)) {
            fwrite(linea_buf, 1, pos, fp);
            pos = 0;
        }
        while (len > 0) {
            linea_buf[pos++] = temp[--len];
        }
        linea_buf[pos++] = '\n';
    }
    if (pos > 0) {
        fwrite(linea_buf, 1, pos, fp);
    }

    fclose(fp);
    free(datos);

    printf("Archivo '%s' guardado exitosamente con %d numeros.\n", ARCHIVO_SALIDA, TOTAL_DATOS);
    return EXIT_SUCCESS;
}
