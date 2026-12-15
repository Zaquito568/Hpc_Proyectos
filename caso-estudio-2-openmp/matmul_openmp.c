/**
 * Multiplicacion de Matrices Cuadradas con OpenMP
 * Perfilado de CPU, Memoria y Benchmark
 *
 * Compilar:
 *   gcc -std=c11 -O2 -fopenmp -Wall -Wextra matmul_openmp.c -o matmul_openmp
 *
 * Ejecutar:
 *   OMP_NUM_THREADS=4 ./matmul_openmp 1000
 *   ./matmul_openmp 1000          (usa todos los nucleos disponibles)
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <errno.h>
#include <time.h>
#include <omp.h>

/* -----------------------------------------------------------------------
 * Perfilado de memoria: lee /proc/self/status en Linux
 * Devuelve VmRSS (Resident Set Size) en KB, o -1 si no esta disponible
 * ----------------------------------------------------------------------- */
static long get_rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1L;
    char line[256];
    long rss = -1L;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %ld kB", &rss) == 1) break;
    }
    fclose(f);
    return rss;
}

static long get_vmsize_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1L;
    char line[256];
    long vm = -1L;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmSize: %ld kB", &vm) == 1) break;
    }
    fclose(f);
    return vm;
}

static long get_vmpeak_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1L;
    char line[256];
    long vm = -1L;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmPeak: %ld kB", &vm) == 1) break;
    }
    fclose(f);
    return vm;
}

/* -----------------------------------------------------------------------
 * Funcion principal
 * ----------------------------------------------------------------------- */
int main(int argc, char *argv[]) {

    size_t n;

    /* Parseo del argumento N */
    if (argc != 2) {
        fprintf(stderr, "Uso: %s <N>\nEjemplo: %s 1000\n", argv[0], argv[0]);
        return 1;
    }
    errno = 0;
    char *endptr = NULL;
    unsigned long tmp = strtoul(argv[1], &endptr, 10);
    if (errno != 0 || endptr == argv[1] || *endptr != '\0') {
        fprintf(stderr, "Error: N debe ser un entero valido.\n");
        return 1;
    }
    if (tmp == 0 || tmp > 20000UL) {
        fprintf(stderr, "Error: N debe ser > 0 y <= 20000.\n");
        return 1;
    }
    n = (size_t)tmp;

    int num_threads = omp_get_max_threads();
    printf("\n============================================================\n");
    printf("  BENCHMARK: Multiplicacion de Matrices con OpenMP\n");
    printf("  N = %zu   |   Hilos OpenMP = %d\n", n, num_threads);
    printf("============================================================\n");

    /* ----- PERFIL DE MEMORIA: ANTES DE ALOCAR ----- */
    long rss_antes    = get_rss_kb();
    long vmsize_antes = get_vmsize_kb();

    /* Reserva de memoria contigua (row-major, cache friendly) */
    uint32_t *Adata = (uint32_t *)malloc(n * n * sizeof(uint32_t));
    uint32_t *Bdata = (uint32_t *)malloc(n * n * sizeof(uint32_t));
    uint32_t *Cdata = (uint32_t *)calloc(n * n, sizeof(uint32_t));

    if (!Adata || !Bdata || !Cdata) {
        fprintf(stderr, "Error: no se pudo reservar memoria.\n");
        free(Adata); free(Bdata); free(Cdata);
        return 1;
    }

    /* ----- PERFIL DE MEMORIA: DESPUES DE ALOCAR ----- */
    long rss_despues    = get_rss_kb();
    long vmsize_despues = get_vmsize_kb();

    double mem_teorica_mb = (3.0 * n * n * sizeof(uint32_t)) / (1024.0 * 1024.0);

    printf("\n[PERFIL DE MEMORIA - Antes de computar]\n");
    printf("  Memoria teorica 3 matrices (%.0fx%.0f uint32): %.2f MB\n",
           (double)n, (double)n, mem_teorica_mb);
    if (rss_antes >= 0) {
        printf("  RSS antes de alocar  : %ld KB\n",  rss_antes);
        printf("  RSS despues de alocar: %ld KB\n",  rss_despues);
        printf("  Delta RSS            : %ld KB  (%.2f MB)\n",
               rss_despues - rss_antes,
               (rss_despues - rss_antes) / 1024.0);
        printf("  VmSize antes         : %ld KB\n",  vmsize_antes);
        printf("  VmSize despues       : %ld KB\n",  vmsize_despues);
    } else {
        printf("  (Perfil /proc no disponible en este SO)\n");
    }

    /* Inicializacion de matrices con semilla fija para reproducibilidad */
    unsigned int seed = 42;
    #pragma omp parallel for schedule(static) firstprivate(seed)
    for (size_t i = 0; i < n * n; i++) {
        /* LCG simple thread-safe por firstprivate */
        seed = seed * 1664525u + 1013904223u;
        Adata[i] = (uint32_t)(seed % 1037);
        seed = seed * 1664525u + 1013904223u;
        Bdata[i] = (uint32_t)(seed % 1037);
    }

    printf("\n[PERFILADO DE CPU]\n");
    printf("  Nucleos disponibles (OpenMP): %d\n", omp_get_num_procs());
    printf("  Hilos configurados          : %d\n", num_threads);

    /* ----------------------------------------------------------------
     * MEDICION: Wall Clock y CPU
     * omp_get_wtime() es el timer de alta resolucion de OpenMP
     * clock_gettime(CLOCK_PROCESS_CPUTIME_ID) mide CPU total del proceso
     * ---------------------------------------------------------------- */
    struct timespec cpu_ini, cpu_fin;
    double wall_ini, wall_fin, wall_total, cpu_total;

    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_ini);
    wall_ini = omp_get_wtime();

    /* ----------------------------------------------------------------
     *  KERNEL: Multiplicacion de matrices con OpenMP
     *  Optimizaciones aplicadas:
     *   1. Memoria contigua (row-major) -> mejor localidad de cache
     *   2. schedule(dynamic, 16) -> balance de carga adaptivo
     *   3. Acumulador uint64 -> evita overflow intermedio
     * ---------------------------------------------------------------- */
    #pragma omp parallel for schedule(dynamic, 16) shared(Adata, Bdata, Cdata)
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            uint64_t sum = 0ULL;
            for (size_t k = 0; k < n; k++) {
                sum += (uint64_t)Adata[i * n + k] * (uint64_t)Bdata[k * n + j];
            }
            Cdata[i * n + j] = (uint32_t)sum;
        }
    }

    wall_fin = omp_get_wtime();
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_fin);

    wall_total = wall_fin - wall_ini;
    cpu_total  = (cpu_fin.tv_sec  - cpu_ini.tv_sec) +
                 (cpu_fin.tv_nsec - cpu_ini.tv_nsec) / 1e9;

    /* ----- PERFIL DE MEMORIA: PICO EN EJECUCION ----- */
    long vmpeak   = get_vmpeak_kb();
    long rss_post = get_rss_kb();

    /* ----------------------------------------------------------------
     *  METRICAS DE RENDIMIENTO
     * ---------------------------------------------------------------- */
    double gflops = (2.0 * (double)n * (double)n * (double)n) / (wall_total * 1e9);
    double eficiencia = (num_threads > 0) ? (cpu_total / (wall_total * num_threads)) * 100.0 : 0.0;

    printf("\n[RESULTADOS DE TIEMPO]\n");
    printf("  Wall Clock Time (Real):   %.6f segundos\n", wall_total);
    printf("  CPU Time (Procesador):    %.6f segundos\n", cpu_total);
    printf("  Rendimiento:              %.4f GFLOP/s\n", gflops);
    printf("  Eficiencia OpenMP:        %.1f%%\n", eficiencia);
    printf("  Speedup estimado:         %.2fx  (CPU_total / Wall)\n",
           cpu_total / wall_total);

    printf("\n[PERFIL DE MEMORIA - Post-computo]\n");
    if (rss_post >= 0) {
        printf("  RSS post-computo  : %ld KB  (%.2f MB)\n",
               rss_post, rss_post / 1024.0);
    }
    if (vmpeak >= 0) {
        printf("  VmPeak (pico VM)  : %ld KB  (%.2f MB)\n",
               vmpeak, vmpeak / 1024.0);
    }
    printf("  Memoria 3 matrices: %.2f MB  (teorico)\n", mem_teorica_mb);

    printf("\n============================================================\n");
    printf("  N=%zu | Hilos=%d | Wall=%.4fs | GFLOP/s=%.3f\n",
           n, num_threads, wall_total, gflops);
    printf("============================================================\n\n");

    /* Liberar memoria */
    free(Adata);
    free(Bdata);
    free(Cdata);

    return 0;
}
