#define _POSIX_C_SOURCE 200809L
/*
 * =============================================================================
 * CELLULAR AUTOMATON - MODELO DE TRÁFICO 1D
 * Implementación Serial
 * =============================================================================
 * Modelo:
 *   - Carretera de N celdas: R[i] = 1 (carro presente) o 0 (vacía).
 *   - Condiciones de borde periódicas: celda N+1 = celda 1, celda 0 = celda N.
 *
 * Reglas de actualización (dependen de R[i-1], R[i], R[i+1]):
 *
 *   Tabla 1: Si R_t(i) = 0 (celda vacía)
 *   ┌────────────┬─────────────────┬─────────────────┐
 *   │            │ R_t(i-1) = 0   │ R_t(i-1) = 1   │
 *   ├────────────┼─────────────────┼─────────────────┤
 *   │ R_t(i+1)=0 │ 0 (nadie entra)│ 0 (carro atrás, │
 *   │            │                 │  espacio libre  │
 *   │            │                 │  pero no avanza │
 *   │            │                 │  hacia aquí)    │
 *   ├────────────┼─────────────────┼─────────────────┤
 *   │ R_t(i+1)=1 │ 0               │ 0               │
 *   └────────────┴─────────────────┴─────────────────┘
 *   → Celda vacía siempre permanece 0 EXCEPTO si hay carro en i-1 Y
 *     la celda i+1 (frente del carro de i-1) está vacía → el carro avanza.
 *
 *   Tabla 2: Si R_t(i) = 1 (hay carro)
 *   ┌────────────┬─────────────────┬─────────────────┐
 *   │            │ R_t(i-1) = 0   │ R_t(i-1) = 1   │
 *   ├────────────┼─────────────────┼─────────────────┤
 *   │ R_t(i+1)=0 │ 1 (avanza)     │ 1 (avanza)     │
 *   ├────────────┼─────────────────┼─────────────────┤
 *   │ R_t(i+1)=1 │ 0 (se queda)  │ 0 (se queda)   │
 *   └────────────┴─────────────────┴─────────────────┘
 *   Simplificado: si hay carro en i y la celda de adelante (i+1) está libre,
 *                 el carro avanza → R_{t+1}(i) = 0.
 *                 Si la celda adelante está ocupada, el carro se queda →
 *                 R_{t+1}(i) = 1.
 *
 * Regla unificada:
 *   R_{t+1}(i) = R_t(i) AND (R_t(i+1) = 1)    [carro se queda]
 *              OR (R_t(i-1) = 1 AND R_t(i) = 0) [carro de atrás avanza]
 *
 *   Más compacto: new[i] = (old[i] && old[(i+1)%N]) || (old[(i-1+N)%N] && !old[i])
 *   Equivalente: new[i] = old[i-1] AND NOT old[i]   (carro llega desde atrás)
 *              OR old[i]  AND old[i+1]               (carro se queda bloqueado)
 *
 * Velocidad promedio:
 *   v = (número de carros que se mueven) / (total de carros)
 *   Un carro SE MUEVE si estaba en i y la celda i+1 estaba libre.
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Parámetros configurables ---- */
#ifndef N
#define N     1000   /* longitud de la carretera */
#endif
#ifndef GENS
#define GENS  500    /* número de iteraciones */
#endif
#ifndef DENSITY
/* Densidad inicial de carros (0.0 – 1.0) × 100 = porcentaje */
#define DENSITY 30   /* 30% de celdas con carro */
#endif
#define SEED  42

/* ================================================================
 * Función: elapsed_ms
 * ================================================================ */
static double elapsed_ms(struct timespec t0, struct timespec t1)
{
    return (t1.tv_sec  - t0.tv_sec)  * 1000.0
         + (t1.tv_nsec - t0.tv_nsec) / 1.0e6;
}

/* ================================================================
 * Función: init_road
 * Inicializa la carretera con una densidad dada de carros (%).
 * ================================================================ */
static void init_road(int *road, int n, int density_pct, unsigned seed)
{
    srand(seed);
    for (int i = 0; i < n; i++)
        road[i] = ((rand() % 100) < density_pct) ? 1 : 0;
}

/* ================================================================
 * Función: count_cars
 * ================================================================ */
static int count_cars(const int *road, int n)
{
    int total = 0;
    for (int i = 0; i < n; i++) total += road[i];
    return total;
}

/* ================================================================
 * Función: step_serial
 *   Calcula una generación completa con condiciones de borde periódicas.
 *   Devuelve el número de carros que se movieron en este paso.
 *
 *   Algoritmo (double buffering):
 *     Para cada celda i (0..N-1):
 *       left  = old[(i-1+N) % N]   ← celda detrás
 *       here  = old[i]
 *       right = old[(i+1)   % N]   ← celda delante
 *
 *       new[i] = (here && right)    ← carro se queda (bloqueado)
 *              | (left && !here)    ← carro llega desde la izquierda
 *
 *   Un carro SE MUEVE cuando: here=1 AND right=0 (avanza a i+1)
 * ================================================================ */
static int step_serial(const int *old, int *new_road, int n)
{
    int moved = 0;
    for (int i = 0; i < n; i++) {
        int left  = old[(i - 1 + n) % n];
        int here  = old[i];
        int right = old[(i + 1) % n];

        /* Regla de actualización */
        new_road[i] = (here && right) | (left && !here);

        /* Cuenta movimientos: el carro en i avanzó si here=1 y right=0 */
        if (here && !right) moved++;
    }
    return moved;
}

/* ================================================================
 * main
 * ================================================================ */
int main(void)
{
    printf("=== Cellular Automaton - Tráfico 1D (Serial) ===\n");
    printf("Carretera: %d celdas  |  Generaciones: %d  |  Densidad: %d%%\n\n",
           N, GENS, DENSITY);

    /* Alocar dos arrays (double buffering) */
    int *road_a = (int *)malloc(N * sizeof(int));
    int *road_b = (int *)malloc(N * sizeof(int));
    if (!road_a || !road_b) {
        fprintf(stderr, "Error: memoria insuficiente.\n");
        return 1;
    }

    init_road(road_a, N, DENSITY, SEED);

    int total_cars = count_cars(road_a, N);
    printf("Carros iniciales: %d  (%.1f%%)\n",
           total_cars, 100.0 * total_cars / N);

    /* ---- Bucle principal ---- */
    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    int   *cur  = road_a;
    int   *next = road_b;
    double avg_velocity = 0.0;

    for (int g = 0; g < GENS; g++) {
        int moved = step_serial(cur, next, N);

        /* Velocidad promedio en esta generación */
        double v = (total_cars > 0) ? (double)moved / total_cars : 0.0;
        avg_velocity += v;

        /* Imprimir cada 50 generaciones para ver progreso */
        if ((g + 1) % 50 == 0)
            printf("  Gen %4d: movidos=%4d  velocidad=%.4f\n", g+1, moved, v);

        /* Intercambiar punteros (zero-copy) */
        int *tmp = cur;
        cur  = next;
        next = tmp;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);

    avg_velocity /= GENS;
    double total_ms = elapsed_ms(t_start, t_end);

    printf("\n--- Resultados ---\n");
    printf("Carros finales:       %d\n",  count_cars(cur, N));
    printf("Velocidad promedio:   %.4f\n", avg_velocity);
    printf("Tiempo total:         %.3f ms\n", total_ms);
    printf("Tiempo por gen:       %.4f ms\n", total_ms / GENS);
    printf("Celdas/seg:           %.2e\n",
           (double)N * GENS / (total_ms / 1000.0));

    /* Guardar resultados */
    FILE *fout = fopen("results/serial_traffic_results.txt", "w");
    if (fout) {
        fprintf(fout, "version,procs,N,gens,density,time_ms,avg_velocity\n");
        fprintf(fout, "serial,1,%d,%d,%d,%.4f,%.6f\n",
                N, GENS, DENSITY, total_ms, avg_velocity);
        fclose(fout);
        printf("Métricas en results/serial_traffic_results.txt\n");
    }

    free(road_a);
    free(road_b);
    return 0;
}
