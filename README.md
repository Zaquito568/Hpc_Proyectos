# Proyectos de High Performance Computing

Casos de estudio y retos sobre optimización y programación paralela en C: hilos (pthreads), procesos (`fork`), OpenMP y MPI. Asignatura de Computación de Alto Rendimiento, Ingeniería de Sistemas (2025).

## Contenido

| Carpeta | Problema | Técnicas |
|---|---|---|
| [Caso de estudio 1](caso-estudio-1-hilos-procesos) | Multiplicación de matrices | Flags de GCC, acceso cache-friendly, pthreads, `fork` + `mmap` |
| [Caso de estudio 2](caso-estudio-2-openmp) | Multiplicación de matrices, perfilado y benchmark | OpenMP |
| [Reto 1](reto-1-jacobi-matrices) | Ecuación de Poisson 1D (Jacobi) y matrices | Secuencial, pthreads, `fork` |
| [Reto 2](reto-2-juego-de-la-vida-openmp) | Autómata celular: Juego de la Vida | OpenMP (`static`, `dynamic`, `collapse`, `simd`) |
| [Reto 3](reto-3-trafico-mpi) | Autómata celular: tráfico 1D | MPI con celdas fantasma |

## Resultados destacados

**Caso de estudio 1** (i5-12450H, WSL2, N=2000, frente a secuencial `-O0` de 31,12 s). [Informe](caso-estudio-1-hilos-procesos/informe.pdf)

| Versión | Tiempo (s) | Speedup |
|---|---|---|
| Cache-friendly (secuencial) | 12,57 | 2,48x |
| Pthreads, 12 hilos | 5,38 | 5,79x |
| `fork`, 12 procesos | 5,32 | 5,85x |

**Caso de estudio 2** (N=1000, mejor resultado por máquina). [Informe](caso-estudio-2-openmp/informe.pdf)

| Procesador | Hilos | GFLOP/s | Speedup |
|---|---|---|---|
| i5-12450H | 6 | 11,14 | 4,18x |
| i5-13450HX | 12 | 23,47 | 6,19x |

## Compilar y ejecutar
Requiere Linux o WSL, GCC y, para el reto 3, OpenMPI.

```bash
# Casos de estudio
cd caso-estudio-1-hilos-procesos
gcc -std=c11 -O2 -pthread matmul_pthreads_4.c -o matmul && ./matmul 1000
cd ../caso-estudio-2-openmp
gcc -std=c11 -O2 -fopenmp matmul_openmp.c -o matmul && OMP_NUM_THREADS=4 ./matmul 1000

# Reto 1: K define la malla (2^K + 1 puntos)
cd ../reto-1-jacobi-matrices/jacobi
gcc -O2 -pthread hilos.c -o hilos -lm && ./hilos 6 4

# Reto 2
cd ../../reto-2-juego-de-la-vida-openmp
make && make run_parallel THREADS=4

# Reto 3
cd ../reto-3-trafico-mpi
make && make run_mpi P=4
```

Los tiempos dependen del hardware y de las opciones de compilación.

## Equipo
Los casos de estudio fueron desarrollados por Santiago Ocampo Muñoz, Isaías Soto Bernal y Carlos Andrés Ramírez Arbeláez.
