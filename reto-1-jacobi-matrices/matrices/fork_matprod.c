#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <stdint.h>
#include <inttypes.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <sys/resource.h>

#ifndef NUM_PROCS
#define NUM_PROCS 1
#endif

/* Convierte struct timeval a segundos en punto flotante */
static double tv_seg(struct timeval tv) {
    return (double)tv.tv_sec + (double)tv.tv_usec / 1e6;
}

/* Suma tiempo de usuario + tiempo de sistema de una estructura rusage */
static double rusage_seg(const struct rusage *ru) {
    return tv_seg(ru->ru_utime) + tv_seg(ru->ru_stime);
}

/**
 * Producto de Matrices Cuadradas con procesos fork()
 * La memoria compartida entre procesos se gestiona con mmap MAP_SHARED
 * La sincronizacion de arranque usa pipes (un byte por proceso)
 *
 * Compilar (ejemplo con 4 procesos):
 *   gcc -std=c11 -O0 -Wall -Wextra -DNUM_PROCS=4 fork_matprod.c -o fork_matprod_p4
 *
 * Ejecutar:
 *   ./fork_matprod_p4 1000
 */
int main(int argc, char *argv[]) {
    size_t dim;

    struct timespec t_real_ini, t_real_fin;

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

    /* Reserva de memoria compartida entre procesos mediante mmap */
    size_t total_celdas = dim * dim;
    size_t mem_bytes    = total_celdas * sizeof(uint32_t);

    uint32_t *datos_M1 = mmap(NULL, mem_bytes,
                               PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    uint32_t *datos_M2 = mmap(NULL, mem_bytes,
                               PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    uint32_t *datos_MR = mmap(NULL, mem_bytes,
                               PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_ANONYMOUS, -1, 0);

    if (datos_M1 == MAP_FAILED || datos_M2 == MAP_FAILED || datos_MR == MAP_FAILED) {
        fprintf(stderr, "Error: mmap fallo.\n");
        return 1;
    }

    /* Punteros de fila (se heredan por fork, no necesitan ser compartidos) */
    uint32_t **M1 = (uint32_t **)malloc(dim * sizeof(uint32_t *));
    uint32_t **M2 = (uint32_t **)malloc(dim * sizeof(uint32_t *));
    uint32_t **MR = (uint32_t **)malloc(dim * sizeof(uint32_t *));
    if (!M1 || !M2 || !MR) {
        fprintf(stderr, "Error: fallo al reservar punteros de filas.\n");
        return 1;
    }

    for (size_t i = 0; i < dim; i++) {
        M1[i] = datos_M1 + i * dim;
        M2[i] = datos_M2 + i * dim;
        MR[i] = datos_MR + i * dim;
    }

    srand((unsigned)time(NULL));
    for (size_t i = 0; i < dim; i++) {
        for (size_t j = 0; j < dim; j++) {
            M1[i][j] = (uint32_t)(rand() % 1037);
            M2[i][j] = (uint32_t)(rand() % 1037);
            MR[i][j] = 0u;
        }
    }

    printf("\nCalculando producto para DIM = %zu con %d procesos...\n", dim, NUM_PROCS);

    /* Crear procesos hijos y sincronizar inicio con pipes */
    pid_t *lista_pids = (pid_t *)malloc(NUM_PROCS * sizeof(pid_t));
    int (*canales)[2] = (int (*)[2])malloc(NUM_PROCS * sizeof(int[2]));
    if (!lista_pids || !canales) {
        fprintf(stderr, "Error: fallo al reservar lista de pids/canales.\n");
        return 1;
    }

    for (int proc = 0; proc < NUM_PROCS; proc++) {
        if (pipe(canales[proc]) != 0) {
            fprintf(stderr, "Error: fallo al crear pipe.\n");
            return 1;
        }

        pid_t pid = fork();
        if (pid < 0) {
            fprintf(stderr, "Error: fallo al hacer fork.\n");
            return 1;
        }

        if (pid == 0) {
            /* Proceso hijo: cierra el extremo de escritura y espera senal */
            close(canales[proc][1]);

            char senal;
            if (read(canales[proc][0], &senal, 1) != 1) {
                _exit(1);
            }
            close(canales[proc][0]);

            /* Cada proceso calcula su bloque de filas de MR */
            size_t fila_ini = (dim * (size_t)proc) / (size_t)NUM_PROCS;
            size_t fila_fin = (dim * (size_t)(proc + 1)) / (size_t)NUM_PROCS;

            for (size_t i = fila_ini; i < fila_fin; i++) {
                for (size_t j = 0; j < dim; j++) {
                    uint64_t acum = 0ULL;
                    for (size_t k = 0; k < dim; k++) {
                        acum += (uint64_t)M1[i][k] * (uint64_t)M2[k][j];
                    }
                    MR[i][j] = (uint32_t)acum;
                }
            }

            _exit(0);
        }

        /* Proceso padre: cierra el extremo de lectura, guarda el pid */
        close(canales[proc][0]);
        lista_pids[proc] = pid;
    }

    /* Inicio de mediciones: captura CPU antes de liberar los hijos */
    clock_gettime(CLOCK_MONOTONIC, &t_real_ini);

    struct rusage ru_self_ini, ru_hijos_ini, ru_self_fin, ru_hijos_fin;
    getrusage(RUSAGE_SELF,     &ru_self_ini);
    getrusage(RUSAGE_CHILDREN, &ru_hijos_ini);

    /* Enviar senal de arranque a cada hijo (1 byte por pipe) */
    for (int proc = 0; proc < NUM_PROCS; proc++) {
        char senal = 'S';
        (void)write(canales[proc][1], &senal, 1);
        close(canales[proc][1]);
    }

    /* Esperar a que todos los hijos terminen */
    for (int proc = 0; proc < NUM_PROCS; proc++) {
        int estado = 0;
        waitpid(lista_pids[proc], &estado, 0);
    }

    getrusage(RUSAGE_SELF,     &ru_self_fin);
    getrusage(RUSAGE_CHILDREN, &ru_hijos_fin);

    /* Fin de mediciones */
    clock_gettime(CLOCK_MONOTONIC, &t_real_fin);

    double tiempo_real = (t_real_fin.tv_sec  - t_real_ini.tv_sec) +
                         (t_real_fin.tv_nsec - t_real_ini.tv_nsec) / 1e9;

    double t_cpu_ini_total = rusage_seg(&ru_self_ini)  + rusage_seg(&ru_hijos_ini);
    double t_cpu_fin_total = rusage_seg(&ru_self_fin)  + rusage_seg(&ru_hijos_fin);
    double tiempo_cpu      = t_cpu_fin_total - t_cpu_ini_total;

    printf("\n--------------------------------------------\n");
    printf("RESULTADOS DE TIEMPO:\n");
    printf("Tiempo de reloj (real):      %.6f segundos\n", tiempo_real);
    printf("Tiempo de procesador (CPU):  %.6f segundos\n", tiempo_cpu);
    printf("--------------------------------------------\n");

    free(M1); free(M2); free(MR);
    munmap(datos_M1, mem_bytes);
    munmap(datos_M2, mem_bytes);
    munmap(datos_MR, mem_bytes);
    free(lista_pids);
    free(canales);

    return 0;
}
