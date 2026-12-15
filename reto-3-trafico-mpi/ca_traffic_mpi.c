#define _POSIX_C_SOURCE 200809L
/*
 * =============================================================================
 * CELLULAR AUTOMATON - MODELO DE TRÁFICO 1D
 * Implementación Paralela con MPI
 * =============================================================================
 *
 * ESTRATEGIA DE PARALELIZACIÓN (descomposición de dominio 1D):
 *
 *   La carretera de N celdas se divide en P segmentos aproximadamente iguales,
 *   uno por proceso MPI. Cada proceso rank r maneja las celdas:
 *     [ r * local_n , (r+1) * local_n - 1 ]   (ajustado para el último proceso)
 *
 *   ┌──────────────────────────────────────────────────────────┐
 *   │  Proceso 0     │  Proceso 1     │  ...  │  Proceso P-1  │
 *   │  celdas 0..k-1 │  celdas k..2k-1│       │  celdas ...   │
 *   └──────────────────────────────────────────────────────────┘
 *
 * GHOST CELLS (halo):
 *   Cada proceso necesita las celdas vecinas del proceso de su izquierda
 *   (la celda left-ghost) y derecha (la celda right-ghost) para calcular
 *   la actualización de sus celdas de borde.
 *
 *   Array local: [ left_ghost | cell_0 ... cell_{local_n-1} | right_ghost ]
 *   Índice:             0     |    1   ...     local_n      |  local_n+1
 *
 *   Intercambio de halos por generación:
 *     - Proceso r envía su primera celda real → proceso (r-1) como right_ghost
 *     - Proceso r envía su última celda real  → proceso (r+1) como left_ghost
 *     (con wrap-around periódico: proceso 0 ↔ proceso P-1)
 *
 * CONDICIONES DE BORDE PERIÓDICAS:
 *   Las ghost cells implementan naturalmente las condiciones de borde:
 *   el proceso 0 recibe como left_ghost la última celda del proceso P-1,
 *   y el proceso P-1 recibe como right_ghost la primera celda del proceso 0.
 *   → El intercambio de halos y las condiciones periódicas se resuelven
 *     con la MISMA operación MPI. Esto unifica ambas necesidades.
 *
 * CÁLCULO DE VELOCIDAD:
 *   Cada proceso cuenta localmente cuántos carros se movieron.
 *   Se usa MPI_Reduce (suma) para obtener el total global en el proceso 0.
 *
 * COMUNICACIÓN ASÍNCRONA (MPI_Isend / MPI_Irecv):
 *   Se usa comunicación no bloqueante para solapar comunicación con
 *   cómputo posible y evitar deadlock de forma natural:
 *     1. Lanzar MPI_Irecv para recibir ghost cells (izquierda y derecha)
 *     2. Lanzar MPI_Isend para enviar las celdas de borde propias
 *     3. Esperar con MPI_Waitall
 *     4. Actualizar todas las celdas locales
 *   Este patrón evita el deadlock que ocurriría si todos los procesos
 *   hacen MPI_Send (bloqueante) antes de MPI_Recv.
 *
 * COMUNICACIÓN SÍNCRONA (alternativa con MPI_Sendrecv):
 *   Se puede usar MPI_Sendrecv que intercambia en un solo paso sin deadlock:
 *   todos los procesos envían y reciben simultáneamente porque MPI_Sendrecv
 *   maneja el buffer internamente.
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mpi.h>

/* ---- Parámetros configurables ---- */
#ifndef N
#define N     1000000   /* longitud total de la carretera */
#endif
#ifndef GENS
#define GENS  500       /* número de iteraciones */
#endif
#ifndef DENSITY
#define DENSITY 30      /* porcentaje de carros inicial */
#endif
#define SEED  42

/* ================================================================
 * Función: init_road_segment
 *   Inicializa el segmento local del proceso.
 *   Usa un generador determinista basado en la posición global
 *   para que el resultado sea independiente del número de procesos.
 * ================================================================ */
static void init_road_segment(int *local, int local_n, int global_offset,
                               int density_pct)
{
    /* Inicializamos usando la posición global como semilla auxiliar
     * para reproducibilidad independiente de P */
    for (int i = 0; i < local_n; i++) {
        unsigned val = (unsigned)(SEED * 1000003u + (global_offset + i) * 999983u);
        /* pseudo-random determinista: xorshift ligero */
        val ^= val << 13; val ^= val >> 17; val ^= val << 5;
        local[i + 1] = ((val % 100) < (unsigned)density_pct) ? 1 : 0;
    }
}

/* ================================================================
 * Función: elapsed_ms
 * ================================================================ */
static double elapsed_ms(double t0, double t1)
{
    return (t1 - t0) * 1000.0;
}

/* ================================================================
 * Función: exchange_halos
 *   Intercambia ghost cells con los procesos vecinos de forma NO
 *   BLOQUEANTE (asíncrona).
 *
 *   Diseño del buffer local (tamaño local_n + 2):
 *     índice 0          → left ghost  (celda del proceso izquierdo)
 *     índice 1..local_n → celdas propias
 *     índice local_n+1  → right ghost (celda del proceso derecho)
 *
 *   Topología periódica (ring):
 *     left_rank  = (rank - 1 + size) % size
 *     right_rank = (rank + 1) % size
 * ================================================================ */
static void exchange_halos(int *buf, int local_n, int rank, int size,
                            MPI_Comm comm)
{
    int left_rank  = (rank - 1 + size) % size;
    int right_rank = (rank + 1) % size;

    MPI_Request reqs[4];

    /* Lanzar receives primero (para no bloquear los sends) */
    /* Recibir left ghost: viene de left_rank (su última celda real) */
    MPI_Irecv(&buf[0], 1, MPI_INT, left_rank,  1, comm, &reqs[0]);
    /* Recibir right ghost: viene de right_rank (su primera celda real) */
    MPI_Irecv(&buf[local_n + 1], 1, MPI_INT, right_rank, 0, comm, &reqs[1]);

    /* Enviar nuestra primera celda real → left_rank como su right ghost */
    MPI_Isend(&buf[1],       1, MPI_INT, left_rank,  0, comm, &reqs[2]);
    /* Enviar nuestra última celda real → right_rank como su left ghost */
    MPI_Isend(&buf[local_n], 1, MPI_INT, right_rank, 1, comm, &reqs[3]);

    MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);
}

/* ================================================================
 * Función: step_mpi
 *   Calcula una generación sobre el segmento local.
 *   Requiere que los ghost cells (buf[0] y buf[local_n+1]) ya estén
 *   actualizados por exchange_halos.
 *   Devuelve el número de carros que se movieron localmente.
 * ================================================================ */
static int step_mpi(const int *old, int *new_buf, int local_n)
{
    int moved = 0;
    for (int i = 1; i <= local_n; i++) {
        int left  = old[i - 1];   /* puede ser ghost cell */
        int here  = old[i];
        int right = old[i + 1];   /* puede ser ghost cell */

        new_buf[i] = (here && right) | (left && !here);

        if (here && !right) moved++;
    }
    return moved;
}

/* ================================================================
 * main
 * ================================================================ */
int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* ---- Distribución del dominio ---- */
    /* Reparto: los primeros (N % size) procesos toman una celda extra */
    int local_n = N / size + (rank < N % size ? 1 : 0);
    int offset  = rank * (N / size) + (rank < N % size ? rank : N % size);

    if (rank == 0) {
        printf("=== Cellular Automaton - Tráfico 1D (MPI) ===\n");
        printf("Carretera: %d celdas  |  Generaciones: %d  |  Densidad: %d%%\n",
               N, GENS, DENSITY);
        printf("Procesos MPI: %d  |  Celdas por proceso: ~%d\n\n",
               size, N / size);
    }

    /* ---- Alocar buffers locales con ghost cells ---- */
    /* Tamaño: local_n + 2 (un ghost a cada lado) */
    int buf_size = local_n + 2;
    int *buf_a = (int *)calloc(buf_size, sizeof(int));
    int *buf_b = (int *)calloc(buf_size, sizeof(int));
    if (!buf_a || !buf_b) {
        fprintf(stderr, "Proceso %d: memoria insuficiente.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Inicializar celdas locales (índices 1..local_n) */
    init_road_segment(buf_a, local_n, offset, DENSITY);

    /* Contar carros iniciales globalmente */
    int local_cars = 0;
    for (int i = 1; i <= local_n; i++) local_cars += buf_a[i];
    int total_cars = 0;
    MPI_Reduce(&local_cars, &total_cars, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("Carros iniciales: %d  (%.1f%%)\n\n", total_cars,
               100.0 * total_cars / N);

    /* ---- Bucle principal ---- */
    double t_start = MPI_Wtime();

    int   *cur  = buf_a;
    int   *next = buf_b;
    double avg_velocity = 0.0;

    for (int g = 0; g < GENS; g++) {
        /* 1. Intercambiar ghost cells con vecinos */
        exchange_halos(cur, local_n, rank, size, MPI_COMM_WORLD);

        /* 2. Actualizar celdas locales */
        int local_moved = step_mpi(cur, next, local_n);

        /* 3. Reducción global del número de carros que se movieron */
        int global_moved = 0;
        MPI_Reduce(&local_moved, &global_moved, 1, MPI_INT, MPI_SUM, 0,
                   MPI_COMM_WORLD);

        if (rank == 0) {
            double v = (total_cars > 0) ? (double)global_moved / total_cars : 0.0;
            avg_velocity += v;
            if ((g + 1) % 50 == 0)
                printf("  Gen %4d: movidos=%6d  velocidad=%.4f\n",
                       g+1, global_moved, v);
        }

        /* 4. Intercambiar punteros (zero-copy) */
        int *tmp = cur; cur = next; next = tmp;
    }

    double t_end = MPI_Wtime();

    /* ---- Resultados ---- */
    if (rank == 0) {
        avg_velocity /= GENS;
        double total_ms = elapsed_ms(t_start, t_end);

        printf("\n--- Resultados de rendimiento ---\n");
        printf("Velocidad promedio:   %.4f\n", avg_velocity);
        printf("Tiempo total:         %.3f ms\n", total_ms);
        printf("Tiempo por gen:       %.4f ms\n", total_ms / GENS);
        printf("Celdas/seg:           %.2e\n",
               (double)N * GENS / (total_ms / 1000.0));

        /* Guardar CSV para comparación */
        FILE *fout = fopen("results/mpi_traffic_results.txt", "a");
        if (fout) {
            /* Encabezado solo si el archivo está vacío */
            fseek(fout, 0, SEEK_END);
            if (ftell(fout) == 0)
                fprintf(fout, "version,procs,N,gens,density,time_ms,avg_velocity\n");
            fprintf(fout, "mpi,%d,%d,%d,%d,%.4f,%.6f\n",
                    size, N, GENS, DENSITY, total_ms, avg_velocity);
            fclose(fout);
            printf("Métricas en results/mpi_traffic_results.txt\n");
        }
    }

    free(buf_a);
    free(buf_b);
    MPI_Finalize();
    return 0;
}
