#define _POSIX_C_SOURCE 200809L
/*
 * =============================================================================
 * CELLULAR AUTOMATON - GAME OF LIFE
 * Implementación Serial (Versión Base)
 * =============================================================================
 * Reglas de Conway:
 *   1. Una célula viva con 2 o 3 vecinos vivos sobrevive.
 *   2. Una célula muerta con exactamente 3 vecinos vivos nace.
 *   3. Cualquier otra célula muere o permanece muerta.
 *
 * Estructura de memoria:
 *   Grid con filas halo (ghost rows) arriba y abajo para simplificar
 *   el manejo de bordes. Tamaño real: (ROWS+2) x (COLS+2)
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

/* ---- Parámetros configurables ---- */
#ifndef ROWS
#define ROWS 2048
#endif
#ifndef COLS
#define COLS 2048
#endif
#ifndef GENS
#define GENS 200
#endif
#define SEED 42

/* Acceso con ghost rows/cols: fila real [1..ROWS], col real [1..COLS] */
#define IDX(r, c)  ((r) * (COLS + 2) + (c))
#define GRID_SIZE  ((ROWS + 2) * (COLS + 2))

/* ---- Tipos ---- */
typedef uint8_t cell_t;   /* 0=muerta, 1=viva */

/* ---- Prototipos ---- */
static cell_t *alloc_grid(void);
static void    init_random(cell_t *grid, unsigned seed);
static void    step(const cell_t *cur, cell_t *next);
static long    count_alive(const cell_t *grid);
static double  elapsed_ms(struct timespec t0, struct timespec t1);

/* ================================================================
 * main
 * ================================================================ */
int main(void)
{
    printf("=== Cellular Automaton - Serial ===\n");
    printf("Grid: %d x %d  |  Generaciones: %d\n\n", ROWS, COLS, GENS);

    /* Alocar dos grids (double buffering) */
    cell_t *grid_a = alloc_grid();
    cell_t *grid_b = alloc_grid();

    init_random(grid_a, SEED);

    printf("Células vivas iniciales: %ld  (%.2f%%)\n",
           count_alive(grid_a),
           100.0 * count_alive(grid_a) / (ROWS * COLS));

    /* ---- Bucle principal ---- */
    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    cell_t *cur  = grid_a;
    cell_t *next = grid_b;

    for (int g = 0; g < GENS; g++) {
        step(cur, next);
        /* Intercambiar punteros (zero-copy) */
        cell_t *tmp = cur;
        cur  = next;
        next = tmp;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);

    double total_ms = elapsed_ms(t_start, t_end);
    long   alive    = count_alive(cur);

    printf("Células vivas finales:   %ld  (%.2f%%)\n",
           alive, 100.0 * alive / (ROWS * COLS));
    printf("\n--- Resultados de rendimiento ---\n");
    printf("Tiempo total:       %.3f ms\n", total_ms);
    printf("Tiempo por gen:     %.4f ms\n", total_ms / GENS);
    printf("Células/seg:        %.2e\n",
           (double)ROWS * COLS * GENS / (total_ms / 1000.0));

    /* Guardar métricas para comparación */
    FILE *fout = fopen("results/serial_results.txt", "w");
    if (fout) {
        fprintf(fout, "version,threads,rows,cols,gens,time_ms,alive_final\n");
        fprintf(fout, "serial,1,%d,%d,%d,%.4f,%ld\n",
                ROWS, COLS, GENS, total_ms, alive);
        fclose(fout);
        printf("Métricas guardadas en results/serial_results.txt\n");
    }

    free(grid_a);
    free(grid_b);
    return 0;
}

/* ================================================================
 * Aloca un grid inicializado a cero
 * ================================================================ */
static cell_t *alloc_grid(void)
{
    cell_t *g = (cell_t *)calloc(GRID_SIZE, sizeof(cell_t));
    if (!g) {
        fprintf(stderr, "Error: no hay memoria suficiente.\n");
        exit(EXIT_FAILURE);
    }
    return g;
}

/* ================================================================
 * Inicializa el grid con ~50% de células vivas aleatoriamente
 * ================================================================ */
static void init_random(cell_t *grid, unsigned seed)
{
    srand(seed);
    for (int r = 1; r <= ROWS; r++)
        for (int c = 1; c <= COLS; c++)
            grid[IDX(r, c)] = (rand() % 2);
}

/* ================================================================
 * step: calcula una generación completa
 *   cur  -> estado actual (lectura)
 *   next -> estado siguiente (escritura)
 *
 * NOTA: las ghost rows (r=0, r=ROWS+1) permanecen en 0 →
 *       bordes con condición de contorno fija (todos muertos).
 *       Para bordes periódicos habría que copiar bordes primero.
 * ================================================================ */
static void step(const cell_t *cur, cell_t *next)
{
    for (int r = 1; r <= ROWS; r++) {
        for (int c = 1; c <= COLS; c++) {
            /* Contar vecinos vivos (8 vecindad de Moore) */
            int neighbors =
                cur[IDX(r-1, c-1)] + cur[IDX(r-1, c)] + cur[IDX(r-1, c+1)] +
                cur[IDX(r,   c-1)] +                     cur[IDX(r,   c+1)] +
                cur[IDX(r+1, c-1)] + cur[IDX(r+1, c)] + cur[IDX(r+1, c+1)];

            cell_t alive = cur[IDX(r, c)];

            /* Aplicar reglas de Conway */
            if (alive) {
                next[IDX(r, c)] = (neighbors == 2 || neighbors == 3) ? 1 : 0;
            } else {
                next[IDX(r, c)] = (neighbors == 3) ? 1 : 0;
            }
        }
    }
}

/* ================================================================
 * Cuenta células vivas en el área activa
 * ================================================================ */
static long count_alive(const cell_t *grid)
{
    long count = 0;
    for (int r = 1; r <= ROWS; r++)
        for (int c = 1; c <= COLS; c++)
            count += grid[IDX(r, c)];
    return count;
}

/* ================================================================
 * Diferencia de tiempo en milisegundos
 * ================================================================ */
static double elapsed_ms(struct timespec t0, struct timespec t1)
{
    return (t1.tv_sec  - t0.tv_sec)  * 1000.0 +
           (t1.tv_nsec - t0.tv_nsec) / 1.0e6;
}
