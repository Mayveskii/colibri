/* LudoShot marked-geometry joint compute gate — RED-first (test-before-implement).
 *
 * TRUTH established here: the fractal compute operates on MARKED GEOMETRY (LudoGeometry) — the
 * partition marking which output-row cells the current W·W needs — NOT on the full weight.
 * ludo_geometry_build partitions the output rows and marks the needed cells (ascending order);
 * ludoshot_fold_geometry then pulls ONLY those marked cells' weight rows from the source on
 * demand and matmuls each with the engine kernel (joint NVMe+matmul, woven). This is the
 * correct fractal use that gives the decode win: data movement is proportional to the marked
 * cells, full weight is never loaded by its driver, and the result stays bit-exact (output-row
 * partition, row-wise S-invariant) with ascending-cell compacting order.
 *
 * Generalises MaskInterval/eye_apply_mask (eye.c) into the fractal operating surface; the
 * three nested axes are encoded: DEPTH (nesting), MASK (which cells marked), ORDER (ascending).
 *
 * RED because LudoGeometry / ludo_geometry_build / ludoshot_fold_geometry do not exist yet.
 * Anti-tautology: expected bytes from the marked-cell geometry (independent), golden from
 * q38_weight_matmul on the full weight; a full-geometry mutation (all cells marked) must show
 * no reduction.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>
#include <stdio.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* Contract (impl + types in qwen38_core.h via ../qwen38.c):
 *   LudoCell{r0,r1}; LudoGeometry{cells,n_cells,depth,rows};
 *   LudoGeometry ludo_geometry_build(rows,n_blocks,need[],n_need,depth);
 *   int ludoshot_fold_geometry(geo, weight_path, cols, x, y, meter); */

static void write_weight_file(const char *path, const float *d, int rows, int cols) {
    FILE *f = fopen(path, "wb"); fwrite(d, sizeof(float), (size_t)rows*cols, f); fclose(f);
}

/* 1. GEOMETRY BUILD marks the needed cells, ascending, correct row ranges. */
static void test_geometry_build_marks_cells(void) {
    /* partition 64 rows into 4 blocks of 16; mark blocks 0 and 2 -> cells [0,16),[32,48) */
    int need[2] = {0, 2};
    LudoGeometry g = ludo_geometry_build(64, 4, need, 2, 2);
    CHECK(g.n_cells == 2, "geometry must mark 2 cells, got %d", g.n_cells);
    CHECK(g.rows == 64 && g.depth == 2, "geometry rows/depth must be 64/2");
    CHECK(g.cells[0].r0 == 0  && g.cells[0].r1 == 16, "cell0 must be [0,16)");
    CHECK(g.cells[1].r0 == 32 && g.cells[1].r1 == 48, "cell1 must be [32,48)");
    CHECK(g.cells[0].r1 <= g.cells[1].r0, "cells must be ascending (ORDER axis, bit-exact compact)");
    free(g.cells);
}

/* 2. FOLD over marked geometry: bit-exact vs golden + bytes == marked cells (< full). */
static void test_fold_geometry_bitexact_reduces(void) {
    const int O = 64, K = 32;
    float *w = malloc((size_t)O*K*sizeof(float));
    for (int i = 0; i < O*K; i++) w[i] = 0.4f + 0.001f*(float)i;
    const char *path = "/tmp/ludoshot_geo_w.bin";
    write_weight_file(path, w, O, K);

    float x[K], y_fold[O], y_gold[O];
    for (int i = 0; i < K; i++) x[i] = 0.05f*(float)(i%7);
    { Q38Weight gw; memset(&gw,0,sizeof gw); gw.kind=Q38_WEIGHT_F32; gw.rows=O; gw.cols=K;
      gw.elements=(int64_t)O*K; gw.data=w; q38_weight_matmul(y_gold, x, &gw, 1, K, O); }

    int need[2] = {0, 2};                       /* mark blocks 0,2 of 4 -> half the rows */
    LudoGeometry g = ludo_geometry_build(O, 4, need, 2, 2);
    memset(y_fold, 0, sizeof y_fold);
    LudoShotNvmeMeter meter = {0};
    int rows = ludoshot_fold_geometry(&g, path, K, x, y_fold, &meter);

    long long full = (long long)O*K*sizeof(float);
    long long marked = (long long)(O/2)*K*sizeof(float);   /* 2 of 4 blocks = half */
    CHECK(rows == O/2, "fold must compute the marked rows (%d), got %d", O/2, rows);
    CHECK(meter.nvme_bytes_pulled == marked,
          "joint leg must pull ONLY marked cells (%lld B), pulled %lld", marked, meter.nvme_bytes_pulled);
    CHECK(meter.nvme_bytes_pulled < full,
          "marked pull (%lld) < full (%lld) — data-reduction holds on the geometry path",
          meter.nvme_bytes_pulled, full);

    int exact = 1;
    for (int c = 0; c < g.n_cells; c++)
        for (int r = g.cells[c].r0; r < g.cells[c].r1; r++)
            if (memcmp(&y_fold[r], &y_gold[r], sizeof(float))) { exact = 0; break; }
    CHECK(exact, "marked-cell rows must be bit-identical to the engine golden");

    free(g.cells); free(w); remove(path);
}

/* 3. VARIATIONS + ORDER: bytes scale with marked cells; marking MORE cells pulls MORE. */
static void test_fold_geometry_variations(void) {
    const int O = 48, K = 16;
    float *w = malloc((size_t)O*K*sizeof(float));
    for (int i = 0; i < O*K; i++) w[i] = 0.2f + 0.001f*(float)i;
    const char *path = "/tmp/ludoshot_geo_w2.bin";
    write_weight_file(path, w, O, K);
    float x[K], y[O];
    for (int i = 0; i < K; i++) x[i] = 0.1f*(float)i;

    int need1[1] = {1};                 /* 1 of 4 blocks */
    LudoGeometry g1 = ludo_geometry_build(O, 4, need1, 1, 1);
    LudoShotNvmeMeter m1 = {0}; memset(y,0,sizeof y);
    ludoshot_fold_geometry(&g1, path, K, x, y, &m1);

    int need3[3] = {0,1,2};             /* 3 of 4 blocks */
    LudoGeometry g3 = ludo_geometry_build(O, 4, need3, 3, 2);
    LudoShotNvmeMeter m3 = {0}; memset(y,0,sizeof y);
    ludoshot_fold_geometry(&g3, path, K, x, y, &m3);

    CHECK(m3.nvme_bytes_pulled > m1.nvme_bytes_pulled,
          "marking more cells must pull more bytes (%lld > %lld)", m3.nvme_bytes_pulled, m1.nvme_bytes_pulled);
    CHECK(m1.nvme_bytes_pulled == (long long)(O/4)*K*sizeof(float),
          "1 of 4 blocks pulls a quarter, got %lld", m1.nvme_bytes_pulled);

    free(g1.cells); free(g3.cells); free(w); remove(path);
}

/* 4. MUTATION: full geometry (all blocks marked) must pull the FULL weight (no reduction) —
 *    proves the gate distinguishes marked-subset from full, i.e. it can fail. */
static void test_full_geometry_no_reduction(void) {
    const int O = 32, K = 8;
    float *w = malloc((size_t)O*K*sizeof(float));
    for (int i = 0; i < O*K; i++) w[i] = 0.3f + 0.001f*(float)i;
    const char *path = "/tmp/ludoshot_geo_w3.bin";
    write_weight_file(path, w, O, K);
    float x[K], y[O];
    for (int i = 0; i < K; i++) x[i] = 0.1f*(float)i;

    int need[4] = {0,1,2,3};            /* ALL blocks marked -> full weight */
    LudoGeometry g = ludo_geometry_build(O, 4, need, 4, 2);
    LudoShotNvmeMeter m = {0}; memset(y,0,sizeof y);
    ludoshot_fold_geometry(&g, path, K, x, y, &m);
    long long full = (long long)O*K*sizeof(float);
    CHECK(m.nvme_bytes_pulled == full,
          "full geometry must pull the full weight (%lld), got %lld", full, m.nvme_bytes_pulled);
    CHECK(!(m.nvme_bytes_pulled < full),
          "full geometry shows NO reduction — gate correctly distinguishes marked-subset");

    free(g.cells); free(w); remove(path);
}

int main(void) {
    test_geometry_build_marks_cells();
    test_fold_geometry_bitexact_reduces();
    test_fold_geometry_variations();
    test_full_geometry_no_reduction();
    if (fails) { fprintf(stderr, "test_ludoshot_geometry: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_geometry: ok\n");
    return 0;
}