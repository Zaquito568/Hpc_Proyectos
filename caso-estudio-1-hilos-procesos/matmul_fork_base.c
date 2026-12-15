#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>    // clock(), time(), struct timespec
#include <errno.h>   // errno (para strtoul)
#include <stdint.h>  // uint32_t, uint64_t
#include <inttypes.h> // PRIu32 (opcional para prints de uint32_t)

#include <unistd.h>        // fork, pipe, read, write, close
#include <sys/wait.h>      // waitpid
#include <sys/mman.h>      // mmap, munmap
#include <sys/resource.h>  // getrusage

#ifndef PROCS
#define PROCS 1
#endif

static double tv_to_sec(struct timeval tv) {
    return (double)tv.tv_sec + (double)tv.tv_usec / 1e6;
}

static double rusage_cpu_sec(const struct rusage *ru) {
    return tv_to_sec(ru->ru_utime) + tv_to_sec(ru->ru_stime);
}

/**
 * Multiplicacion de Matrices Cuadradas
 * Medicion de Wall Clock Time vs CPU Time
 * Para ejecutar en terminal:
gcc -std=c11 -O0 -Wall -Wextra -DPROCS=4 matmul_fork_base.c -o matmul_fork_p4

luego

./matmul_fork_p4 1000
 */
int main(int argc, char *argv[]) {
    /* 
    argc: Número de argumentos de línea de comandos 
    argv: Array de strings con los argumentos pasados al programa 
    n: Tamaño de la matriz (N x N) (positivo)
    struct timespec: Estructura que almacena segundos y nanosegundos (para tiempo real)
    clock_t: Tipo para almacenar tiempo de CPU 
    uint32_t: Entero sin signo de 32 bits (0 .. 4,294,967,295)
    */

    size_t n;

    // Variables para Wall Clock (tiempo real)
    struct timespec wall_inicio, wall_fin;

    // 1. Entrada de datos (SOLO por línea de comandos)
    if (argc != 2) {
        fprintf(stderr, "Uso: %s <N>\nEjemplo: %s 100\n", argv[0], argv[0]);
        return 1;
    }

    // Convertir argv[1] a entero sin signo de forma segura (mejor que atoi)
    errno = 0;
    char *endptr = NULL;
    unsigned long tmp = strtoul(argv[1], &endptr, 10);

    // Validaciones: conversión correcta, sin basura, sin overflow
    if (errno != 0 || endptr == argv[1] || *endptr != '\0') {
        fprintf(stderr, "Error: N debe ser un entero válido.\n");
        return 1;
    }

    if (tmp == 0 || tmp > 100000UL) { // límite arbitrario para evitar valores absurdos
        fprintf(stderr, "Error: N debe ser > 0 y razonable.\n");
        return 1;
    }

    n = (size_t)tmp;

    // ---- Memoria compartida contigua (A, B, C) ----
    size_t nn = n * n;
    size_t bytes = nn * sizeof(uint32_t);

    uint32_t *Adata = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    uint32_t *Bdata = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    uint32_t *Cdata = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);

    if (Adata == MAP_FAILED || Bdata == MAP_FAILED || Cdata == MAP_FAILED) {
        fprintf(stderr, "Error: mmap fallo (memoria compartida).\n");
        return 1;
    }

    // Row pointers (no necesitan ser compartidos; se heredan por fork)
    uint32_t **A = (uint32_t **)malloc(n * sizeof(uint32_t *));
    uint32_t **B = (uint32_t **)malloc(n * sizeof(uint32_t *));
    uint32_t **C = (uint32_t **)malloc(n * sizeof(uint32_t *));
    if (!A || !B || !C) {
        fprintf(stderr, "Error: no se pudo reservar memoria para punteros.\n");
        return 1;
    }

    for (size_t i = 0; i < n; i++) {
        A[i] = Adata + i * n;
        B[i] = Bdata + i * n;
        C[i] = Cdata + i * n;
    }

    /*Límite de un entero de 32 bits SIN SIGNO = 4.294'967.295

    con un rango de hasta 1036 (0 a 1036)  -> 1036*1036 = 1,073,296

    Con n = 4000
    4000 * 1'073.296 = 4.293'184.000
    */
    // 3. Llenado aleatorio (solo positivos: 0..1036)
    srand((unsigned)time(NULL));
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            A[i][j] = (uint32_t)(rand() % 1037);  // 0..1036
            B[i][j] = (uint32_t)(rand() % 1037);  // 0..1036
            C[i][j] = 0u;
        }
    }

    printf("\nEjecutando multiplicacion para N = %zu...\n", n);

    // ---- Crear procesos y sincronizar inicio del kernel con pipes ----
    pid_t *pids = (pid_t *)malloc(PROCS * sizeof(pid_t));
    int (*pipes)[2] = (int (*)[2])malloc(PROCS * sizeof(int[2]));
    if (!pids || !pipes) {
        fprintf(stderr, "Error: no se pudo reservar memoria para pids/pipes.\n");
        return 1;
    }

    for (int p = 0; p < PROCS; p++) {
        if (pipe(pipes[p]) != 0) {
            fprintf(stderr, "Error: pipe fallo.\n");
            return 1;
        }

        pid_t pid = fork();
        if (pid < 0) {
            fprintf(stderr, "Error: fork fallo.\n");
            return 1;
        }

        if (pid == 0) {
            // Hijo: cerrar escritura, esperar señal de inicio
            close(pipes[p][1]);

            char token;
            if (read(pipes[p][0], &token, 1) != 1) {
                _exit(1);
            }
            close(pipes[p][0]);

            // Kernel: cada proceso calcula un bloque de filas de C
            size_t start = (n * (size_t)p) / (size_t)PROCS;
            size_t end   = (n * (size_t)(p + 1)) / (size_t)PROCS;

            for (size_t i = start; i < end; i++) {
                for (size_t j = 0; j < n; j++) {
                    uint64_t sum = 0ULL;
                    for (size_t k = 0; k < n; k++) {
                        sum += (uint64_t)A[i][k] * (uint64_t)B[k][j];
                    }
                    C[i][j] = (uint32_t)sum;
                }
            }

            _exit(0);
        }

        // Padre: cerrar lectura, guardar pid
        close(pipes[p][0]);
        pids[p] = pid;
    }

    // --- INICIO DE MEDICIONES ---
    // Wall: tiempo real
    clock_gettime(CLOCK_MONOTONIC, &wall_inicio);

    // CPU: sumamos CPU del padre + hijos durante el kernel usando getrusage
    struct rusage self_start, child_start, self_end, child_end;
    getrusage(RUSAGE_SELF, &self_start);
    getrusage(RUSAGE_CHILDREN, &child_start);

    // Liberar a los hijos para que arranquen el kernel (1 byte por pipe)
    for (int p = 0; p < PROCS; p++) {
        char token = 'S';
        (void)write(pipes[p][1], &token, 1);
        close(pipes[p][1]);
    }

    // Esperar fin del kernel
    for (int p = 0; p < PROCS; p++) {
        int status = 0;
        waitpid(pids[p], &status, 0);
    }

    getrusage(RUSAGE_SELF, &self_end);
    getrusage(RUSAGE_CHILDREN, &child_end);

    // --- FIN DE MEDICIONES ---
    clock_gettime(CLOCK_MONOTONIC, &wall_fin);

    // 5. Cálculos de tiempo
    double wall_total = (wall_fin.tv_sec - wall_inicio.tv_sec) +
                        (wall_fin.tv_nsec - wall_inicio.tv_nsec) / 1e9;

    double cpu_start = rusage_cpu_sec(&self_start) + rusage_cpu_sec(&child_start);
    double cpu_end   = rusage_cpu_sec(&self_end)   + rusage_cpu_sec(&child_end);
    double cpu_total = cpu_end - cpu_start;

    // 6. Resultados
    printf("\n--------------------------------------------\n");
    printf("RESULTADOS DE TIEMPO:\n");
    printf("Wall Clock Time (Real):   %.6f segundos\n", wall_total);
    printf("CPU Time (Procesador):    %.6f segundos\n", cpu_total);
    printf("--------------------------------------------\n");

    // 7. Liberar memoria
    free(A); free(B); free(C);
    munmap(Adata, bytes);
    munmap(Bdata, bytes);
    munmap(Cdata, bytes);

    free(pids);
    free(pipes);

    return 0;
}