#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

double exact_solution(double x) {
    return x * (x - 1.0) * exp(x);
}

double force(double x) {
    return -x * (x + 3.0) * exp(x);
}

int main(int argc, char *argv[]) {
    int k, nk, i, it = 0;
    double a = 0.0, b = 1.0;
    double ua = 0.0, ub = 0.0;
    double hk, tol = 1e-6;
    double residual_rms;
    int max_it = 100000;

    if (argc != 2) {
        printf("Uso: %s K\n", argv[0]);
        return 1;
    }

    k = atoi(argv[1]);
    nk = (int)pow(2, k) + 1;
    hk = (b - a) / (nk - 1);

    double *xk = (double *)malloc(nk * sizeof(double));
    double *fk = (double *)malloc(nk * sizeof(double));
    double *uek = (double *)malloc(nk * sizeof(double));
    double *udk = (double *)malloc(nk * sizeof(double));
    double *ujk = (double *)malloc(nk * sizeof(double));
    double *u_old = (double *)malloc(nk * sizeof(double));

    if (xk == NULL || fk == NULL || uek == NULL || udk == NULL || ujk == NULL || u_old == NULL) {
        printf("Error reservando memoria\n");
        return 1;
    }

    for (i = 0; i < nk; i++) {
        xk[i] = a + i * hk;
        fk[i] = force(xk[i]);
        uek[i] = exact_solution(xk[i]);
        ujk[i] = 0.0;
    }

    fk[0] = ua;
    fk[nk - 1] = ub;

    for (i = 0; i < nk; i++) {
        udk[i] = uek[i];
    }

    clock_t inicio, fin;
    double tiempo_ejecucion;

    inicio = clock();

    while (1) {
        for (i = 0; i < nk; i++) {
            u_old[i] = ujk[i];
        }

        ujk[0] = ua;
        ujk[nk - 1] = ub;

        for (i = 1; i < nk - 1; i++) {
            ujk[i] = 0.5 * (u_old[i - 1] + u_old[i + 1] + hk * hk * fk[i]);
        }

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
            break;
        }
    }

    fin = clock();
    tiempo_ejecucion = (double)(fin - inicio) / CLOCKS_PER_SEC;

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
    printf("Tolerancia del residual = %g\n", tol);
    printf("Numero de iteraciones Jacobi = %d\n", it);
    printf("Tiempo de ejecucion de Jacobi = %f segundos\n", tiempo_ejecucion);
    printf("RMS error respecto a U_Direct = %g\n", sqrt(error_linear_sum / nk));
    printf("RMS error de discretizacion = %g\n", sqrt(error_poisson_sum / nk));

    free(xk);
    free(fk);
    free(uek);
    free(udk);
    free(ujk);
    free(u_old);

    return 0;
}