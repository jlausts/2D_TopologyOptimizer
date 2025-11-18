#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>


typedef const float *restrict cfr;
typedef float *restrict fr;
typedef const int32_t ci;
typedef const float cf;

#define CELL_INDEX(cx, cy, nx_cells) ((cy) * (nx_cells) + (cx))
#define NODE_INDEX(ix, iy, nx_nodes) ((iy) * (nx_nodes) + (ix))

static double get_time_seconds(void)
{
    const clock_t c = clock();
    return (double)c / (double)CLOCKS_PER_SEC;
}

static void *xcalloc(ci count, ci size)
{
    void *ptr = calloc((size_t)count, (size_t)size);
    if (ptr == NULL)
    {
        fprintf(stderr, "calloc failed\n");
        exit(1);
    }
    return ptr;
}

static float dot(cfr a, cfr b, ci n)
{
    float s = 0.0;
    for (int32_t i = 0; i < n; ++i)
        s += a[i] * b[i];
    return s;
}

static void matvec(cfr A, cfr x, fr y, ci n)
{
    for (int32_t i = 0; i < n; ++i)
    {
        float sum = 0.0;
        cf *row = A + (int64_t)i * (int64_t)n;
        for (int32_t j = 0; j < n; ++j)
            sum += row[j] * x[j];
        y[i] = sum;
    }
}

static void cg_solve(cfr A, cfr b, fr x, fr r, fr p, fr Ap, ci n, ci max_iter, const float tol)
{
    /* r = b - A x  (warm start with current x) */
    matvec(A, x, r, n);
    for (int32_t i = 0; i < n; ++i)
    {
        r[i] = b[i] - r[i];
        p[i] = r[i];
    }

    double rsold = dot(r, r, n);
    if (sqrtf(rsold) < tol)
        return;

    for (int32_t it = 0; it < max_iter; ++it)
    {
        matvec(A, p, Ap, n);
        double pAp = dot(p, Ap, n);
        if (fabsf(pAp) < 1e-20)
            break;

        double alpha = rsold / pAp;

        for (int32_t i = 0; i < n; ++i)
        {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double rsnew = dot(r, r, n);
        if (sqrtf(rsnew) < tol)
            break;

        double beta = rsnew / rsold;
        rsold = rsnew;

        for (int32_t i = 0; i < n; ++i)
        {
            p[i] = r[i] + beta * p[i];
        }
    }
}

static void setup_default_cell_types(uint8_t *restrict cell_type, ci nx_cells, ci ny_cells)
{
    ci nelem = nx_cells * ny_cells;

    /* Clear all cells: 0 = removable */
    for (int32_t i = 0; i < nelem; ++i)
        cell_type[i] = 0u;

    /* Two stationary cells on the left side */
    cell_type[CELL_INDEX(0, ny_cells-1, nx_cells)] = 1u;
    cell_type[CELL_INDEX(nx_cells-1, ny_cells-1, nx_cells)] = 1u;

    /* One downward force cell at the top-right corner */
    cell_type[CELL_INDEX((int)(nx_cells/2), 0, nx_cells)] = 2u;

    /* Now:
        - 1u = fixed support cells
        - 2u = force input cell
        - 0u = removable cells
    */
}

static void assemble_system(fr K, fr F, cfr dens, const uint8_t *restrict cell_type, ci nx_cells, ci ny_cells, ci nx_nodes, ci ndof, cf spring_k, cf load_value)
{
    ci nelem = nx_cells * ny_cells;
    for (int32_t i = 0; i < ndof * ndof; ++i)
        K[i] = 0.0;
    for (int32_t i = 0; i < ndof; ++i)
        F[i] = 0.0;

    for (int32_t cy = 0; cy < ny_cells; ++cy)
    {
        for (int32_t cx = 0; cx < nx_cells; ++cx)
        {
            ci eid = CELL_INDEX(cx, cy, nx_cells);
            cf rho = dens[eid];
            if (rho <= 0.0)
                continue;

            cf k = spring_k * rho;
            ci n0 = NODE_INDEX(cx, cy, nx_nodes);
            ci n1 = NODE_INDEX(cx + 1, cy, nx_nodes);
            ci n2 = NODE_INDEX(cx + 1, cy + 1, nx_nodes);
            ci n3 = NODE_INDEX(cx, cy + 1, nx_nodes);

            ci nodes[4] = {n0, n1, n2, n3};

            for (int32_t a = 0; a < 4; ++a)
            {
                ci i = nodes[a];
                for (int32_t b = 0; b < 4; ++b)
                {
                    ci j = nodes[b];
                    cf sign = (a == b) ? 1.0 : -1.0 / 3.0;
                    K[(int64_t)i * ndof + j] += k * sign;
                }
            }

            if (cell_type[eid] == 2u)
            {
                cf fshare = load_value / 4.0;
                F[n0] += fshare;
                F[n1] += fshare;
                F[n2] += fshare;
                F[n3] += fshare;
            }
        }
    }

    (void)nelem;
}

static void apply_fixed_bc(fr K, fr F, const uint8_t *restrict cell_type, ci nx_cells, ci ny_cells, ci nx_nodes, ci ndof)
{
    uint8_t *node_fixed = (uint8_t *)xcalloc(ndof, sizeof(uint8_t));

    for (int32_t cy = 0; cy < ny_cells; ++cy)
    {
        for (int32_t cx = 0; cx < nx_cells; ++cx)
        {
            ci eid = CELL_INDEX(cx, cy, nx_cells);
            if (cell_type[eid] != 1u)
                continue;

            ci n0 = NODE_INDEX(cx, cy, nx_nodes);
            ci n1 = NODE_INDEX(cx + 1, cy, nx_nodes);
            ci n2 = NODE_INDEX(cx + 1, cy + 1, nx_nodes);
            ci n3 = NODE_INDEX(cx, cy + 1, nx_nodes);

            node_fixed[n0] = 1u;
            node_fixed[n1] = 1u;
            node_fixed[n2] = 1u;
            node_fixed[n3] = 1u;
        }
    }

    for (int32_t i = 0; i < ndof; ++i)
    {
        if (node_fixed[i] == 0u)
            continue;

        for (int32_t j = 0; j < ndof; ++j)
        {
            K[(int64_t)i * ndof + j] = 0.0;
            K[(int64_t)j * ndof + i] = 0.0;
        }
        K[(int64_t)i * ndof + i] = 1.0;
        F[i] = 0.0;
    }

    free(node_fixed);
}

static void compute_cell_energy(fr energy, cfr dens, cfr U, ci nx_cells, ci ny_cells, ci nx_nodes, cf spring_k)
{
    ci nelem = nx_cells * ny_cells;
    for (int32_t i = 0; i < nelem; ++i)
        energy[i] = 0.0;

    for (int32_t cy = 0; cy < ny_cells; ++cy)
    {
        for (int32_t cx = 0; cx < nx_cells; ++cx)
        {
            ci eid = CELL_INDEX(cx, cy, nx_cells);
            cf rho = dens[eid];
            if (rho <= 0.0)
                continue;

            cf k = spring_k * rho;
            ci n0 = NODE_INDEX(cx, cy, nx_nodes);
            ci n1 = NODE_INDEX(cx + 1, cy, nx_nodes);
            ci n2 = NODE_INDEX(cx + 1, cy + 1, nx_nodes);
            ci n3 = NODE_INDEX(cx, cy + 1, nx_nodes);

            cf u0 = U[n0];
            cf u1 = U[n1];
            cf u2 = U[n2];
            cf u3 = U[n3];

            cf e01 = 0.5 * k * (u0 - u1) * (u0 - u1);
            cf e12 = 0.5 * k * (u1 - u2) * (u1 - u2);
            cf e23 = 0.5 * k * (u2 - u3) * (u2 - u3);
            cf e30 = 0.5 * k * (u3 - u0) * (u3 - u0);

            energy[eid] = e01 + e12 + e23 + e30;
        }
    }
}

static void remove_lowest_energy_cell(fr dens, cfr energy, const uint8_t *restrict cell_type, ci nelem)
{
    float min_e = 1e300;
    int32_t min_id = -1;

    for (int32_t i = 0; i < nelem; ++i)
    {
        if (cell_type[i] != 0u)
            continue;
        if (dens[i] <= 0.0)
            continue;
        if (energy[i] < min_e)
        {
            min_e = energy[i];
            min_id = i;
        }
    }

    if (min_id >= 0)
        dens[min_id] = 0.0;
}

static void write_iteration_csv(cfr dens, ci nx_cells, ci ny_cells, ci iter)
{
    char name[64];
    snprintf(name, sizeof(name), "output/iter_%03d.csv", iter);

    FILE *fp = fopen(name, "w");
    if (fp == NULL)
    {
        fprintf(stderr, "could not open %s\n", name);
        return;
    }

    fprintf(fp, "x,y,density\n");

    for (int32_t cy = 0; cy < ny_cells; ++cy)
    {
        for (int32_t cx = 0; cx < nx_cells; ++cx)
        {
            ci eid = CELL_INDEX(cx, cy, nx_cells);
            if (dens[eid] <= 0.0)
                continue;

            cf x = (float)cx + 0.5;
            cf y = (float)cy + 0.5;

            fprintf(fp, "%.6f,%.6f,%.6f\n", x, y, dens[eid]);
        }
    }

    fclose(fp);
}

static void parse_args(ci argc, char **argv, int32_t *w, int32_t *h, int32_t *iters)
{
    *w = 25;
    *h = 25;
    *iters = 400;

    if (argc > 1)
        *w = (int32_t)strtol(argv[1], NULL, 10);
    if (argc > 2)
        *h = (int32_t)strtol(argv[2], NULL, 10);
    if (argc > 3)
        *iters = (int32_t)strtol(argv[3], NULL, 10);

    if (*w < 2)
        *w = 2;
    if (*h < 2)
        *h = 2;
    if (*iters < 1)
        *iters = 1;
}

int32_t main(ci argc, char **argv)
{
    int32_t nx_cells;
    int32_t ny_cells;
    int32_t num_iters;

    parse_args(argc, argv, &nx_cells, &ny_cells, &num_iters);

    ci nx_nodes = nx_cells + 1;
    ci ny_nodes = ny_cells + 1;
    ci nnodes = nx_nodes * ny_nodes;
    ci ndof = nnodes;
    ci nelem = nx_cells * ny_cells;
    float *cg_r =  (float *)xcalloc(ndof, sizeof(float));
    float *cg_p =  (float *)xcalloc(ndof, sizeof(float));
    float *cg_Ap = (float *)xcalloc(ndof, sizeof(float));
    float *dens =  (float *)xcalloc(nelem, sizeof(float));
    float *K =     (float *)xcalloc((int64_t)ndof * (int64_t)ndof, sizeof(float));
    float *F =     (float *)xcalloc(ndof, sizeof(float));
    float *U =     (float *)xcalloc(ndof, sizeof(float));
    float *energy =(float *)xcalloc(nelem, sizeof(float));
    uint8_t *cell_type = (uint8_t *)xcalloc(nelem, sizeof(uint8_t));

    for (int32_t i = 0; i < nelem; ++i)
        dens[i] = 1.0;

    setup_default_cell_types(cell_type, nx_cells, ny_cells);

    cf spring_k = 1.0;
    cf load_value = -1.0;

    for (int32_t it = 0; it < num_iters; ++it)
    {
        assemble_system(K, F, dens, cell_type, nx_cells, ny_cells, nx_nodes, ndof, spring_k, load_value);
        apply_fixed_bc(K, F, cell_type, nx_cells, ny_cells, nx_nodes, ndof);
        cg_solve(K, F, U, cg_r, cg_p, cg_Ap, ndof, 2000, 1e-6);
        compute_cell_energy(energy, dens, U, nx_cells, ny_cells, nx_nodes, spring_k);
        write_iteration_csv(dens, nx_cells, ny_cells, it);
        remove_lowest_energy_cell(dens, energy, cell_type, nelem);
        printf("%d of %d\r", it, num_iters);
        fflush(stdout);
    }


    free(dens);
    free(K);
    free(F);
    free(U);
    free(energy);
    free(cell_type);
    free(cg_r);
    free(cg_p);
    free(cg_Ap);

    return 0;
}
