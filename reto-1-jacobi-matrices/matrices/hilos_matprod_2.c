#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <stdint.h>
#include <inttypes.h>
#include <pthread.h>

#define NUM_HILOS 2

/* Estructura con los datos que recibe cada hilo al iniciarse */
typedef struct {
    size_t id_hilo;
    size_t dim;
    uint32_t **M1;
    uint32_t **M2;
    uint32_t **MR;
    pthread_barrier_t *sincro;
} ConfigHilo;

/* Funcion que ejecuta cada hilo: calcula su bloque de filas de MR */
static void* ejecutar_bloque(void *arg) {
    ConfigHilo *h = (ConfigHilo *)arg;
    size_t dim = h->dim;

    /* Cada hilo calcula un rango de filas de la matriz resultado */
    size_t fila_ini = (dim * h->id_hilo) / NUM_HILOS;
    size_t fila_fin = (dim * (h->id_hilo + 1)) / NUM_HILOS;

    /* Esperar a que el hilo principal inicie el cronometro */
    pthread_barrier_wait(h->sincro);

    for (size_t i = fila_ini; i < fila_fin; i++) {
        for (size_t j = 0; j < dim; j++) {
            uint64_t acum = 0ULL;
            for (size_t k = 0; k < dim; k++) {
                acum += (uint64_t)h->M1[i][k] * (uint64_t)h->M2[k][j];
            }
            h->MR[i][j] = (uint32_t)acum;
        }
    }
    return NULL;
}

/**
 * Producto de Matrices Cuadradas con 2 hilos POSIX
 *
 * Compilar:
 *   gcc -std=c11 -Wall -Wextra -pthread hilos_matprod_2.c -o hilos_matprod_2
 *
 * Ejecutar:
 *   ./hilos_matprod_2 1000
 */
int main(int argc, char *argv[]) {
    size_t dim;

    struct timespec t_real_ini, t_real_fin;
    struct timespec t_cpu_ini,  t_cpu_fin;

    if (argc != 2) {
        fprintf(stderr, "Uso: %s <DIM>\nEjemplo: %s 1000\n", argv[0], argv[0]);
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

    srand((unsigned)time(NULL));
    for (size_t i = 0; i < dim; i++) {
        for (size_t j = 0; j < dim; j++) {
            M1[i][j] = (uint32_t)(rand() % 1037);
            M2[i][j] = (uint32_t)(rand() % 1037);
            MR[i][j] = 0u;
        }
    }

    printf("\nCalculando producto para DIM = %zu con %d hilos...\n", dim, NUM_HILOS);

    pthread_t hilos[NUM_HILOS];
    ConfigHilo config[NUM_HILOS];
    pthread_barrier_t sincro;

    /* La barrera espera a NUM_HILOS trabajadores + 1 hilo principal */
    if (pthread_barrier_init(&sincro, NULL, NUM_HILOS + 1) != 0) {
        fprintf(stderr, "Error: no se pudo crear la barrera.\n");
        return 1;
    }

    for (size_t h = 0; h < NUM_HILOS; h++) {
        config[h].id_hilo = h;
        config[h].dim     = dim;
        config[h].M1      = M1;
        config[h].M2      = M2;
        config[h].MR      = MR;
        config[h].sincro  = &sincro;

        if (pthread_create(&hilos[h], NULL, ejecutar_bloque, &config[h]) != 0) {
            fprintf(stderr, "Error: no se pudo lanzar hilo %zu.\n", h);
            return 1;
        }
    }

    /* Inicio de mediciones: el main llega a la barrera y libera a todos */
    clock_gettime(CLOCK_MONOTONIC,       &t_real_ini);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t_cpu_ini);

    pthread_barrier_wait(&sincro);

    for (size_t h = 0; h < NUM_HILOS; h++) {
        pthread_join(hilos[h], NULL);
    }

    /* Fin de mediciones */
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t_cpu_fin);
    clock_gettime(CLOCK_MONOTONIC,          &t_real_fin);

    pthread_barrier_destroy(&sincro);

    double tiempo_real = (t_real_fin.tv_sec  - t_real_ini.tv_sec) +
                         (t_real_fin.tv_nsec - t_real_ini.tv_nsec) / 1e9;

    double tiempo_cpu  = (t_cpu_fin.tv_sec  - t_cpu_ini.tv_sec) +
                         (t_cpu_fin.tv_nsec - t_cpu_ini.tv_nsec) / 1e9;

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
