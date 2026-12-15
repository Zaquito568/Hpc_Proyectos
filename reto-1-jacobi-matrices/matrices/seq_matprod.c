#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>
#include <stdint.h>
#include <inttypes.h>

/**
 * Producto de Matrices Cuadradas - Version Secuencial
 * Registra tiempo de reloj (real) y tiempo de procesador (CPU)
 *
 * Compilar:
 *   gcc -std=c11 -O0 -Wall -Wextra seq_matprod.c -o seq_matprod
 *
 * Ejecutar:
 *   ./seq_matprod 1000
 */
int main(int argc, char *argv[]) {
    /*
     * dim        : dimension de la matriz cuadrada (dim x dim)
     * t_real_ini : marca de inicio para tiempo de reloj
     * t_real_fin : marca de fin para tiempo de reloj
     * t_cpu_ini  : ciclos de CPU al inicio
     * t_cpu_fin  : ciclos de CPU al final
     * uint32_t   : entero sin signo de 32 bits (0 .. 4,294,967,295)
     */

    size_t dim;

    struct timespec t_real_ini, t_real_fin;
    clock_t t_cpu_ini, t_cpu_fin;

    if (argc != 2) {
        fprintf(stderr, "Uso: %s <DIM>\nEjemplo: %s 500\n", argv[0], argv[0]);
        return 1;
    }

    errno = 0;
    char *ptr_fin = NULL;
    unsigned long entrada = strtoul(argv[1], &ptr_fin, 10);

    if (errno != 0 || ptr_fin == argv[1] || *ptr_fin != '\0') {
        fprintf(stderr, "Error: DIM debe ser un entero valido.\n");
        return 1;
    }

    if (entrada == 0 || entrada > 100000UL) {
        fprintf(stderr, "Error: DIM debe ser > 0 y razonable.\n");
        return 1;
    }

    dim = (size_t)entrada;

    /* Reserva de memoria para tres matrices de enteros sin signo 32 bits */
    uint32_t **M1 = (uint32_t **)malloc(dim * sizeof(uint32_t *));
    uint32_t **M2 = (uint32_t **)malloc(dim * sizeof(uint32_t *));
    uint32_t **MR = (uint32_t **)malloc(dim * sizeof(uint32_t *));
    if (!M1 || !M2 || !MR) {
        fprintf(stderr, "Error: fallo al reservar punteros de filas.\n");
        free(M1); free(M2); free(MR);
        return 1;
    }

    for (size_t i = 0; i < dim; i++) {
        M1[i] = (uint32_t *)malloc(dim * sizeof(uint32_t));
        M2[i] = (uint32_t *)malloc(dim * sizeof(uint32_t));
        MR[i] = (uint32_t *)malloc(dim * sizeof(uint32_t));
        if (!M1[i] || !M2[i] || !MR[i]) {
            fprintf(stderr, "Error: fallo al reservar fila %zu.\n", i);
            for (size_t r = 0; r <= i; r++) {
                free(M1[r]); free(M2[r]); free(MR[r]);
            }
            free(M1); free(M2); free(MR);
            return 1;
        }
    }

    /*
     * Rango de valores: 0 a 1036
     * Producto maximo por celda: 1036 * 1036 = 1,073,296
     * Con dim=4000: 4000 * 1,073,296 = 4,293,184,000 < 4,294,967,295 (uint32_t max)
     * Se usa acumulador uint64_t para evitar desbordamiento intermedio
     */
    srand((unsigned)time(NULL));
    for (size_t i = 0; i < dim; i++) {
        for (size_t j = 0; j < dim; j++) {
            M1[i][j] = (uint32_t)(rand() % 1037);
            M2[i][j] = (uint32_t)(rand() % 1037);
            MR[i][j] = 0u;
        }
    }

    printf("\nCalculando producto para DIM = %zu...\n", dim);

    /* Inicio de mediciones */
    t_cpu_ini = clock();
    clock_gettime(CLOCK_MONOTONIC, &t_real_ini);

    /* Algoritmo triple bucle O(N^3) */
    for (size_t i = 0; i < dim; i++) {
        for (size_t j = 0; j < dim; j++) {
            uint64_t acum = 0ULL;
            for (size_t k = 0; k < dim; k++) {
                acum += (uint64_t)M1[i][k] * (uint64_t)M2[k][j];
            }
            MR[i][j] = (uint32_t)acum;
        }
    }

    /* Fin de mediciones */
    clock_gettime(CLOCK_MONOTONIC, &t_real_fin);
    t_cpu_fin = clock();

    double tiempo_real = (t_real_fin.tv_sec  - t_real_ini.tv_sec) +
                         (t_real_fin.tv_nsec - t_real_ini.tv_nsec) / 1e9;

    double tiempo_cpu  = ((double)(t_cpu_fin - t_cpu_ini)) / CLOCKS_PER_SEC;

    printf("\n--------------------------------------------\n");
    printf("RESULTADOS DE TIEMPO:\n");
    printf("Tiempo de reloj (real):      %.6f segundos\n", tiempo_real);
    printf("Tiempo de procesador (CPU):  %.6f segundos\n", tiempo_cpu);
    printf("--------------------------------------------\n");

    for (size_t i = 0; i < dim; i++) {
        free(M1[i]); free(M2[i]); free(MR[i]);
    }
    free(M1); free(M2); free(MR);

    return 0;
}
