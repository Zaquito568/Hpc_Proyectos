#define _XOPEN_SOURCE 700
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

double *xk, *fk, *uek, *udk, *ujk, *u_old;
double a = 0.0, b = 1.0;
double ua = 0.0, ub = 0.0;
double hk, tol = 1e-6;
double residual_rms;
int nk, it = 0, max_it = 100000;
int num_hilos;
int continuar = 1;

pthread_barrier_t barrera;

double exact_solution(double x) {
    return x * (x - 1.0) * exp(x);
}

double force(double x) {
    return -x * (x + 3.0) * exp(x);
}

typedef struct {
    int id;
    int inicio;
    int fin;
} DatosHilo;

void *trabajo_hilo(void *arg) {
    DatosHilo *datos = (DatosHilo *)arg;
    int id = datos->id;
    int i;

    while (1) {
        if (id == 0) {
            for (i = 0; i < nk; i++) {
                u_old[i] = ujk[i];
            }
            ujk[0] = ua;
            ujk[nk - 1] = ub;
        }

        pthread_barrier_wait(&barrera);

        for (i = datos->inicio; i <= datos->fin; i++) {
            if (i > 0 && i < nk - 1) {
                ujk[i] = 0.5 * (u_old[i - 1] + u_old[i + 1] + hk * hk * fk[i]);
            }
        }

        pthread_barrier_wait(&barrera);

        if (id == 0) {
            double residual_sum = 0.0;

            for (i = 0; i < nk; i++) {
                double r;

                if (i == 0) {
                    r = ujk[i] - fk[i];
                } else if (i == nk - 1) {
                    r = ujk[i] - fk[i];
                } else {
                    r = (-ujk[i - 1] + 2.0 * ujk[i] - ujk[i + 1]) / (hk * hk) - fk[i];
                }

                residual_sum += r * r;
            }

            residual_rms = sqrt(residual_sum / nk);
            it++;

            if (residual_rms <= tol || it >= max_it) {
                continuar = 0;
            }
        }

        pthread_barrier_wait(&barrera);

        if (!continuar) {
            break;
        }
    }

    return NULL;
}

int main(int argc, char *argv[]) {
    int k, i;

    if (argc != 3) {
        printf("Uso: %s K num_hilos\n", argv[0]);
        printf("Ejemplo: %s 10 4\n", argv[0]);
        return 1;
    }

    k = atoi(argv[1]);
    num_hilos = atoi(argv[2]);

    if (num_hilos <= 0) {
        printf("El numero de hilos debe ser mayor que 0\n");
        return 1;
    }

    nk = (int)pow(2, k) + 1;
    hk = (b - a) / (nk - 1);

    xk = (double *)malloc(nk * sizeof(double));
    fk = (double *)malloc(nk * sizeof(double));
    uek = (double *)malloc(nk * sizeof(double));
    udk = (double *)malloc(nk * sizeof(double));
    ujk = (double *)malloc(nk * sizeof(double));
    u_old = (double *)malloc(nk * sizeof(double));

    if (xk == NULL || fk == NULL || uek == NULL || udk == NULL || ujk == NULL || u_old == NULL) {
        printf("Error reservando memoria\n");
        return 1;
    }

    for (i = 0; i < nk; i++) {
        xk[i] = a + i * hk;
        fk[i] = force(xk[i]);
        uek[i] = exact_solution(xk[i]);
        udk[i] = uek[i];
        ujk[i] = 0.0;
    }

    fk[0] = ua;
    fk[nk - 1] = ub;

    pthread_t *hilos = (pthread_t *)malloc(num_hilos * sizeof(pthread_t));
    DatosHilo *datos = (DatosHilo *)malloc(num_hilos * sizeof(DatosHilo));

    if (hilos == NULL || datos == NULL) {
        printf("Error reservando memoria para hilos\n");
        return 1;
    }

    pthread_barrier_init(&barrera, NULL, num_hilos);

    int puntos_internos = nk - 2;
    int base = puntos_internos / num_hilos;
    int resto = puntos_internos % num_hilos;
    int actual = 1;

    for (i = 0; i < num_hilos; i++) {
        int cantidad = base;

        if (i < resto) {
            cantidad++;
        }

        datos[i].id = i;
        datos[i].inicio = actual;
        datos[i].fin = actual + cantidad - 1;
        actual = datos[i].fin + 1;
    }

    struct timespec inicio, fin;
    double tiempo_ejecucion;

    clock_gettime(CLOCK_MONOTONIC, &inicio);

    for (i = 0; i < num_hilos; i++) {
        pthread_create(&hilos[i], NULL, trabajo_hilo, &datos[i]);
    }

    for (i = 0; i < num_hilos; i++) {
        pthread_join(hilos[i], NULL);
    }

    clock_gettime(CLOCK_MONOTONIC, &fin);

    tiempo_ejecucion = (fin.tv_sec - inicio.tv_sec) +
                   (fin.tv_nsec - inicio.tv_nsec) / 1e9;

    double error_linear_sum = 0.0;
    double error_poisson_sum = 0.0;

    for (i = 0; i < nk; i++) {
        double e1 = udk[i] - ujk[i];
        double e2 = uek[i] - ujk[i];
        error_linear_sum += e1 * e1;
        error_poisson_sum += e2 * e2;
    }

    printf("Usando grid index K = %d\n", k);
    printf("Tamano del sistema NK = %d\n", nk);
    printf("Numero de hilos = %d\n", num_hilos);
    printf("Tolerancia del residual = %g\n", tol);
    printf("Numero de iteraciones Jacobi = %d\n", it);
    printf("Tiempo de ejecucion de Jacobi = %f segundos\n", tiempo_ejecucion);
    printf("RMS error respecto a U_Direct = %g\n", sqrt(error_linear_sum / nk));
    printf("RMS error de discretizacion = %g\n", sqrt(error_poisson_sum / nk));

    pthread_barrier_destroy(&barrera);
    free(hilos);
    free(datos);
    free(xk);
    free(fk);
    free(uek);
    free(udk);
    free(ujk);
    free(u_old);

    return 0;
}