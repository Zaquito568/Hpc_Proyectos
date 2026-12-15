# =============================================================================
# Makefile - Cellular Automaton Tráfico 1D (Serial + MPI)
# =============================================================================
# Uso:
#   make              → compila todo
#   make run_serial   → ejecuta versión serial
#   make run_mpi P=4  → ejecuta versión MPI con 4 procesos
#   make bench        → benchmark con 1,2,4,8 procesos
#   make clean        → limpia binarios y resultados
#
# Parámetros sobreescribibles:
#   make run_serial N=500000 GENS=200 DENSITY=40
#   make run_mpi    N=500000 GENS=200 P=8
# =============================================================================

CC      = gcc
MPICC   = mpicc
CFLAGS  = -O3 -march=native -Wall -Wextra
LDFLAGS = -lm

# Parámetros por defecto
N       ?= 1000000
GENS    ?= 500
DENSITY ?= 30
P       ?= 4

SERIAL_SRC = ca_traffic_serial.c
MPI_SRC    = ca_traffic_mpi.c
SERIAL_BIN = ca_traffic_serial
MPI_BIN    = ca_traffic_mpi

.PHONY: all run_serial run_mpi bench clean

all: results $(SERIAL_BIN) $(MPI_BIN)

results:
	mkdir -p results

$(SERIAL_BIN): $(SERIAL_SRC)
	$(CC) $(CFLAGS) -DN=$(N) -DGENS=$(GENS) -DDENSITY=$(DENSITY) \
	      -o $@ $< $(LDFLAGS)
	@echo "Compilado: $@"

$(MPI_BIN): $(MPI_SRC)
	$(MPICC) $(CFLAGS) -DN=$(N) -DGENS=$(GENS) -DDENSITY=$(DENSITY) \
	         -o $@ $< $(LDFLAGS)
	@echo "Compilado: $@"

run_serial: results $(SERIAL_BIN)
	@echo "=== Ejecutando Serial (N=$(N), GENS=$(GENS), DENSITY=$(DENSITY)) ==="
	./$(SERIAL_BIN)

run_mpi: results $(MPI_BIN)
	@echo "=== Ejecutando MPI con P=$(P) procesos (N=$(N), GENS=$(GENS)) ==="
	mpirun -np $(P) ./$(MPI_BIN)

# Benchmark completo: serial + MPI con 1,2,4,8 procesos
bench: results
	@echo "=============================================="
	@echo " BENCHMARK CELLULAR AUTOMATON TRÁFICO 1D"
	@echo " N=$(N)  GENS=$(GENS)  DENSITY=$(DENSITY)%"
	@echo "=============================================="
	@# Recompilar con los parámetros actuales
	$(MAKE) $(SERIAL_BIN) N=$(N) GENS=$(GENS) DENSITY=$(DENSITY) --no-print-directory
	$(MAKE) $(MPI_BIN)    N=$(N) GENS=$(GENS) DENSITY=$(DENSITY) --no-print-directory
	@echo ""
	@echo "--- Serial ---"
	./$(SERIAL_BIN)
	@echo ""
	@echo "--- MPI 1 proceso ---"
	mpirun -np 1 ./$(MPI_BIN)
	@echo ""
	@echo "--- MPI 2 procesos ---"
	mpirun -np 2 ./$(MPI_BIN)
	@echo ""
	@echo "--- MPI 4 procesos ---"
	mpirun -np 4 ./$(MPI_BIN)
	@echo ""
	@echo "--- MPI 8 procesos ---"
	mpirun -np 8 ./$(MPI_BIN)

clean:
	rm -f $(SERIAL_BIN) $(MPI_BIN)
	rm -rf results/
	@echo "Limpieza completada."
