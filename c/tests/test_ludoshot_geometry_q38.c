/* LudoShot Q38Weight marked-geometry fold gate — RED-first.
 *
 * ludoshot_fold_geometry_q38 is the engine-ready marked-geometry fold: it takes a Q38Weight
 * (the decode's resident expert weight) + a LudoGeometry (marked output-row cells) and computes
 * only the marked cells with the engine kernel — view-based for F32 (no copy), so the work cut
 * is real. This is the primitive the decode wires for eye-driven projections (need[] < all).
 * Bit-exact (output-row partition, row-wise S-invariant) + bytes measured.
 *
 * RED because ludoshot_fold_geometry_q38 does not exist yet. Anti-tautology: golden is
 * q38_weight_matmul on the full weight; expected bytes from the marked-cell geometry.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

static void fill_f32(Q38Weight *w, int rows, int cols, float base) {
    memset(w, 0, sizeof(*w));
    w->kind = Q38_WEIGHT_F32; w->rows = rows; w->cols = cols;
    w->elements = (int64_t)rows * cols;
    w->data = malloc((size_t)rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) ((float*)w->data)[i] = base + 0.001f * (float)i;
    w->owns_data = 1;
}

/* marked cells -> bit-exact vs golden + bytes == marked cells */
static void test_q38_geometry_fold_bitexact(void) {
    const int O = 64, K = 32;
    Q38Weight w; fill_f32(&w, O, K, 0.4f);
    float x[K], y_fold[O], y_gold[O];
    for (int i = 0; i < K; i++) x[i] = 0.05f * (float)(i % 7);
    q38_weight_matmul(y_gold, x, &w, 1, K, O);            /* golden: full engine kernel */

    int need[2] = {0, 2};                                 /* mark blocks 0,2 of 4 -> half */
    LudoGeometry g = ludo_geometry_build(O, 4, need, 2, 2);
    memset(y_fold, 0, sizeof y_fold);
    LudoShotNvmeMeter meter = {0};
    int rows = ludoshot_fold_geometry_q38(&g, &w, x, y_fold, &meter);

    long long full = (long long)O * K * sizeof(float);
    long long marked = (long long)(O / 2) * K * sizeof(float);
    CHECK(rows == O / 2, "must compute marked rows (%d), got %d", O / 2, rows);
    CHECK(meter.nvme_bytes_pulled == marked,
          "marked fold must move marked cells (%lld B), moved %lld", marked, meter.nvme_bytes_pulled);
    CHECK(meter.nvme_bytes_pulled < full, "marked (%lld) < full (%lld)", meter.nvme_bytes_pulled, full);

    int exact = 1;
    for (int c = 0; c < g.n_cells; c++)
        for (int r = g.cells[c].r0; r < g.cells[c].r1; r++)
            if (memcmp(&y_fold[r], &y_gold[r], sizeof(float))) { exact = 0; break; }
    CHECK(exact, "marked-cell rows bit-identical to golden");
    free(g.cells); free(w.data);
}

int main(void) {
    test_q38_geometry_fold_bitexact();
    if (fails) { fprintf(stderr, "test_ludoshot_geometry_q38: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_geometry_q38: ok\n");
    return 0;
}