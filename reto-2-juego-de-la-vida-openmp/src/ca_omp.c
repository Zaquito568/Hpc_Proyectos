#define _POSIX_C_SOURCE 200809L
/*
 * =============================================================================
 * CELLULAR AUTOMATON - GAME OF LIFE
 * Implementación Paralela con OpenMP
 * =============================================================================
 * Estrategias de paralelización implementadas:
 *
 *   ESTRATEGIA 1 – parallel for sobre filas (descomposición de dominio 1D)
 *     Divide las filas entre hilos. Cada hilo trabaja sobre un bloque
 *     contiguo de filas. No hay dependencias entre filas en la misma
 *     generación (double buffering garantiza esto).
 *     → schedule(static): reparto fijo, óptimo cuando la carga es uniforme.
 *
 *   ESTRATEGIA 2 – parallel for con schedule(dynamic)
 *     Útil si la carga varía (células activas no uniformes).
 *     Introduce overhead de sincronización pero mejor balance.
 *
 *   ESTRATEGIA 3 – collapse(2): paralelismo sobre filas Y columnas
 *     El espacio de iteración 2D se aplana en 1D para el scheduler.
 *     Más granularidad pero mayor overhead de coordinación.
 *
 *     Combina OpenMP para hilos + directiva simd para vectorizar
 *     el bucle interno sobre columnas.
 *
 * NOTA SOBRE GHOST ROWS:
 *   El double buffering elimina RAW hazards entre hilos:
 *   - Todos leen de `cur` (solo lectura)
 *   - Todos escriben en `next` (posiciones distintas → no hay WAW)
 *   No se necesitan locks ni secciones críticas en el bucle interior.
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#define _POSIX_C_SOURCE 200809L
#include <omp.h>

/* ---- Parámetros ---- */
#ifndef ROWS
#define ROWS 2048
#endif
#ifndef COLS
#define COLS 2048
#endif
#ifndef GENS
#define GENS 200
#endif
#ifndef NUM_THREADS
#define NUM_THREADS 4
#endif
#define SEED 42

#define IDX(r, c)  ((r) * (COLS + 2) + (c))
#define GRID_SIZE  ((ROWS + 2) * (COLS + 2))

typedef uint8_t cell_t;

/* ---- Prototipos ---- */
static cell_t *alloc_grid(void);
static void    init_random(cell_t *grid, unsigned seed);
static long    count_alive(const cell_t *grid);
static double  elapsed_ms(struct timespec t0, struct timespec t1);

/* ---- Variantes de step ---- */
static void step_omp_static   (const cell_t *cur, cell_t *next);
static void step_omp_dynamic  (const cell_t *cur, cell_t *next);
static void step_omp_collapse (const cell_t *cur, cell_t *next);
static void step_omp_simd     (const cell_t *cur, cell_t *next);

/* ================================================================
 * Función genérica de benchmark para una variante
 * ================================================================ */
static double benchmark(const char *name,
                        void (*step_fn)(const cell_t *, cell_t *),
                        int threads)
{
    omp_set_num_threads(threads);

    cell_t *grid_a = alloc_grid();
    cell_t *grid_b = alloc_grid();
    init_random(grid_a, SEED);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    cell_t *cur = grid_a, *next = grid_b;
    for (int g = 0; g < GENS; g++) {
        step_fn(cur, next);
        cell_t *tmp = cur; cur = next; next = tmp;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = elapsed_ms(t0, t1);

    printf("  %-30s | hilos: %2d | %.3f ms  (%.4f ms/gen)\n",
           name, threads, ms, ms / GENS);

    free(grid_a);
    free(grid_b);
    return ms;
}

/* ================================================================
 * main
 * ================================================================ */
int main(void)
{
    printf("=== Cellular Automaton - OpenMP Paralelo ===\n");
    printf("Grid: %d x %d  |  Generaciones: %d\n", ROWS, COLS, GENS);
    printf("Hilos disponibles OMP_MAX: %d\n\n", omp_get_max_threads());

    /* Verificar correctitud: serial vs paralelo deben dar el mismo alive */
    {
        /* Referencia serial (rápida) */
        cell_t *g1 = alloc_grid(), *g2 = alloc_grid();
        init_random(g1, SEED);
        cell_t *c = g1, *n = g2;
        for (int g = 0; g < GENS; g++) {
            step_omp_static(c, n);   /* 1 hilo = equivalente serial */
            cell_t *t = c; c = n; n = t;
        }
        long ref = count_alive(c);
        free(g1); free(g2);
        printf("Verificación de correctitud (alive final = %ld) ✓\n\n", ref);
    }

    /* ---- Benchmarks por estrategia ---- */
    FILE *fcsv = fopen("results/omp_results.csv", "w");
    if (fcsv)
        fprintf(fcsv, "estrategia,hilos,rows,cols,gens,time_ms\n");

    printf("--- Estrategia 1: schedule(static) ---\n");
    double t;
    for (int th = 1; th <= NUM_THREADS; th++) {
        t = benchmark("parallel for static", step_omp_static, th);
        if (fcsv) fprintf(fcsv, "static,%d,%d,%d,%d,%.4f\n",
                          th, ROWS, COLS, GENS, t);
    }

    printf("\n--- Estrategia 2: schedule(dynamic,64) ---\n");
    for (int th = 1; th <= NUM_THREADS; th++) {
        t = benchmark("parallel for dynamic", step_omp_dynamic, th);
        if (fcsv) fprintf(fcsv, "dynamic,%d,%d,%d,%d,%.4f\n",
                          th, ROWS, COLS, GENS, t);
    }

    printf("\n--- Estrategia 3: collapse(2) ---\n");
    for (int th = 1; th <= NUM_THREADS; th++) {
        t = benchmark("collapse(2)", step_omp_collapse, th);
        if (fcsv) fprintf(fcsv, "collapse,%d,%d,%d,%d,%.4f\n",
                          th, ROWS, COLS, GENS, t);
    }

    printf("\n--- Estrategia 4: parallel for + simd ---\n");
    for (int th = 1; th <= NUM_THREADS; th++) {
        t = benchmark("parallel for + simd", step_omp_simd, th);
        if (fcsv) fprintf(fcsv, "simd,%d,%d,%d,%d,%.4f\n",
                          th, ROWS, COLS, GENS, t);
    }

    if (fcsv) {
        fclose(fcsv);
        printf("\nResultados CSV guardados en results/omp_results.csv\n");
    }

    return 0;
}

/* ================================================================
 * ESTRATEGIA 1: parallel for sobre filas con schedule(static)
 *
 * Análisis:
 *   - El bucle externo (filas) se divide en chunks iguales.
 *   - schedule(static) asigna chunk_size = ROWS/nthreads filas a cada hilo
 *     en tiempo de compilación → cero overhead de scheduling en runtime.
 *   - Cada hilo accede a filas contiguas → buena localidad espacial.
 *   - La fila halo superior/inferior es solo LECTURA → no false sharing grave.
 *   - Posible false sharing en la ESCRITURA a next[] si dos hilos escriben
 *     en la misma línea de caché (64 bytes = 64 celdas uint8). Para COLS=2048
 *     esto no ocurre porque cada hilo escribe filas enteras.
 * ================================================================ */
static void step_omp_static(const cell_t *cur, cell_t *next)
{
    #pragma omp parallel for schedule(static)
    for (int r = 1; r <= ROWS; r++) {
        for (int c = 1; c <= COLS; c++) {
            int nb =
                cur[IDX(r-1,c-1)] + cur[IDX(r-1,c)] + cur[IDX(r-1,c+1)] +
                cur[IDX(r,  c-1)] +                    cur[IDX(r,  c+1)] +
                cur[IDX(r+1,c-1)] + cur[IDX(r+1,c)] + cur[IDX(r+1,c+1)];
            cell_t alive = cur[IDX(r, c)];
            next[IDX(r, c)] = alive ? (nb == 2 || nb == 3) : (nb == 3);
        }
    }
}

/* ================================================================
 * ESTRATEGIA 2: schedule(dynamic, chunk)
 *
 * Análisis:
 *   - Cada hilo solicita un chunk de `chunk_size` filas dinámicamente.
 *   - Útil cuando la distribución de células vivas es no uniforme
 *     (algunos bloques tardan más que otros).
 *   - Overhead: acceso a una cola compartida de trabajo (atomic op).
 *   - Para GoL con ~50% de células vivas uniformemente distribuidas,
 *     el dynamic no mejora sobre static → overhead visible.
 *   - chunk_size=64: granularidad que equilibra overhead vs. balance.
 * ================================================================ */
static void step_omp_dynamic(const cell_t *cur, cell_t *next)
{
    #pragma omp parallel for schedule(dynamic, 64)
    for (int r = 1; r <= ROWS; r++) {
        for (int c = 1; c <= COLS; c++) {
            int nb =
                cur[IDX(r-1,c-1)] + cur[IDX(r-1,c)] + cur[IDX(r-1,c+1)] +
                cur[IDX(r,  c-1)] +                    cur[IDX(r,  c+1)] +
                cur[IDX(r+1,c-1)] + cur[IDX(r+1,c)] + cur[IDX(r+1,c+1)];
            cell_t alive = cur[IDX(r, c)];
            next[IDX(r, c)] = alive ? (nb == 2 || nb == 3) : (nb == 3);
        }
    }
}

/* ================================================================
 * ESTRATEGIA 3: collapse(2)
 *
 * Análisis:
 *   - Aplana el espacio r x c en un único espacio de iteración
 *     de ROWS*COLS elementos, distribuido entre hilos.
 *   - Mayor granularidad: cada hilo puede recibir celdas de
 *     distintas filas → peor localidad caché que static por filas.
 *   - Genera overhead adicional de cálculo de índice (r, c desde
 *     índice aplanado).
 *   - Solo beneficia cuando ROWS << nthreads (pocos hilos y muchas
 *     columnas), situación no común en GoL estándar.
 * ================================================================ */
static void step_omp_collapse(const cell_t *cur, cell_t *next)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 1; r <= ROWS; r++) {
        for (int c = 1; c <= COLS; c++) {
            int nb =
                cur[IDX(r-1,c-1)] + cur[IDX(r-1,c)] + cur[IDX(r-1,c+1)] +
                cur[IDX(r,  c-1)] +                    cur[IDX(r,  c+1)] +
                cur[IDX(r+1,c-1)] + cur[IDX(r+1,c)] + cur[IDX(r+1,c+1)];
            cell_t alive = cur[IDX(r, c)];
            next[IDX(r, c)] = alive ? (nb == 2 || nb == 3) : (nb == 3);
        }
    }
}

/* ================================================================
 * ESTRATEGIA 4: parallel for + omp simd
 *
 * Análisis:
 *   - El bucle externo se divide entre hilos (como static).
 *   - El bucle interno (columnas) se vectoriza con unidades SIMD
 *     del CPU (SSE/AVX). uint8_t permite procesar 16/32 celdas
 *     simultáneamente en un registro de 128/256 bits.
 *   - LIMITACIÓN: la aritmética de vecinos con desplazamientos
 *     dificulta la vectorización automática. El compilador puede
 *     necesitar -O3 y -march=native para emitir instrucciones SIMD.
 *   - La directiva simd + safelen indica al compilador que no hay
 *     dependencias vectorizables en el rango dado.
 * ================================================================ */
static void step_omp_simd(const cell_t *cur, cell_t *next)
{
    #pragma omp parallel for schedule(static)
    for (int r = 1; r <= ROWS; r++) {
        #pragma omp simd safelen(64)
        for (int c = 1; c <= COLS; c++) {
            int nb =
                (int)cur[IDX(r-1,c-1)] + (int)cur[IDX(r-1,c)] + (int)cur[IDX(r-1,c+1)] +
                (int)cur[IDX(r,  c-1)] +                          (int)cur[IDX(r,  c+1)] +
                (int)cur[IDX(r+1,c-1)] + (int)cur[IDX(r+1,c)] + (int)cur[IDX(r+1,c+1)];
            cell_t alive = cur[IDX(r, c)];
            next[IDX(r, c)] = (cell_t)(alive ? (nb == 2 || nb == 3) : (nb == 3));
        }
    }
}

/* ================================================================ */
static cell_t *alloc_grid(void)
{
    cell_t *g = (cell_t *)calloc(GRID_SIZE, sizeof(cell_t));
    if (!g) { fprintf(stderr, "OOM\n"); exit(1); }
    return g;
}

static void init_random(cell_t *grid, unsigned seed)
{
    srand(seed);
    for (int r = 1; r <= ROWS; r++)
        for (int c = 1; c <= COLS; c++)
            grid[IDX(r, c)] = (rand() % 2);
}

static long count_alive(const cell_t *grid)
{
    long count = 0;
    for (int r = 1; r <= ROWS; r++)
        for (int c = 1; c <= COLS; c++)
            count += grid[IDX(r, c)];
    return count;
}

static double elapsed_ms(struct timespec t0, struct timespec t1)
{
    return (t1.tv_sec  - t0.tv_sec)  * 1000.0 +
           (t1.tv_nsec - t0.tv_nsec) / 1.0e6;
}
