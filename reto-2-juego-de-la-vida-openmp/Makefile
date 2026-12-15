# ==============================================================================
# Makefile - Cellular Automaton con OpenMP
# ==============================================================================

CC      = gcc
CFLAGS_BASE  = -Wall -Wextra -std=c11
CFLAGS_OPT   = -O3 -march=native -funroll-loops -ffast-math
CFLAGS_DEBUG = -O0 -g3 -fsanitize=address

ROWS    ?= 2048
COLS    ?= 2048
GENS    ?= 200
THREADS ?= 4

DEFINES = -DROWS=$(ROWS) -DCOLS=$(COLS) -DGENS=$(GENS) -DNUM_THREADS=$(THREADS)

.PHONY: all serial parallel clean run_serial run_parallel \
        profile_serial profile_parallel run_small benchmark

all: serial parallel

# ---- Versión serial con optimizaciones O3 ----
serial: src/ca_serial.c | results
	$(CC) $(CFLAGS_BASE) $(CFLAGS_OPT) $(DEFINES) \
	      -o serial $<
	@echo "[OK] Compilado: ./serial"

# ---- Versión paralela con OpenMP ----
parallel: src/ca_omp.c | results
	$(CC) $(CFLAGS_BASE) $(CFLAGS_OPT) $(DEFINES) \
	      -fopenmp -o parallel $<
	@echo "[OK] Compilado: ./parallel"

# ---- Versión serial sin optimizar (para profiling limpio) ----
serial_debug: src/ca_serial.c | results
	$(CC) $(CFLAGS_BASE) $(CFLAGS_DEBUG) $(DEFINES) \
	      -o serial_debug $<

# ---- Versión con instrumentación gprof ----
serial_gprof: src/ca_serial.c | results
	$(CC) $(CFLAGS_BASE) -O2 -pg $(DEFINES) \
	      -o serial_gprof $<
	@echo "[OK] Listo para gprof: ./serial_gprof && gprof serial_gprof gmon.out"

parallel_gprof: src/ca_omp.c | results
	$(CC) $(CFLAGS_BASE) -O2 -pg $(DEFINES) \
	      -fopenmp -o parallel_gprof $<

results:
	mkdir -p results profiling

# ---- Ejecuciones ----
run_serial: serial
	@echo "\n>>> Ejecutando versión serial..."
	./serial

run_parallel: parallel
	@echo "\n>>> Ejecutando versión paralela ($(THREADS) hilos)..."
	OMP_NUM_THREADS=$(THREADS) ./parallel

run_small: ROWS=512
run_small: COLS=512
run_small: GENS=100
run_small: all
	@echo "\n>>> Grid pequeño 512x512, 100 generaciones"
	./serial
	OMP_NUM_THREADS=$(THREADS) ./parallel

# ---- Profiling con gprof ----
profile_serial: serial_gprof
	@echo "\n>>> Profiling serial con gprof..."
	./serial_gprof
	gprof serial_gprof gmon.out > profiling/gprof_serial.txt 2>&1 || \
	  echo "gprof no disponible, ver perf"
	@cat profiling/gprof_serial.txt 2>/dev/null | head -60

# ---- Benchmark completo con distintos tamaños ----
benchmark: src/ca_serial.c src/ca_omp.c | results
	@echo "=== BENCHMARK COMPLETO ==="
	@echo "--- 512x512, 200 gens ---"
	$(CC) $(CFLAGS_BASE) $(CFLAGS_OPT) -DROWS=512 -DCOLS=512 -DGENS=200 \
	      -o _b_serial_512 src/ca_serial.c
	$(CC) $(CFLAGS_BASE) $(CFLAGS_OPT) -DROWS=512 -DCOLS=512 -DGENS=200 \
	      -DNUM_THREADS=4 -fopenmp -o _b_omp_512 src/ca_omp.c
	./_b_serial_512
	OMP_NUM_THREADS=4 ./_b_omp_512

	@echo "--- 2048x2048, 200 gens ---"
	$(CC) $(CFLAGS_BASE) $(CFLAGS_OPT) -DROWS=2048 -DCOLS=2048 -DGENS=200 \
	      -o _b_serial_2k src/ca_serial.c
	$(CC) $(CFLAGS_BASE) $(CFLAGS_OPT) -DROWS=2048 -DCOLS=2048 -DGENS=200 \
	      -DNUM_THREADS=4 -fopenmp -o _b_omp_2k src/ca_omp.c
	./_b_serial_2k
	OMP_NUM_THREADS=4 ./_b_omp_2k
	@rm -f _b_*

clean:
	rm -f serial parallel serial_debug serial_gprof parallel_gprof \
	      gmon.out _b_* *.o
	rm -f results/*.txt results/*.csv
