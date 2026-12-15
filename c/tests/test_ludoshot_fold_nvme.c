/* LudoShot NVMe-resident joint marked-geometry compute gate — RED-first (test-before-implement).
 *
 * TRUTH established here: the production fractal compute reads ONLY the marked output-row
 * blocks from NVMe-resident weight on demand (no full-weight RAM load by its driver) and
 * matmuls each with the engine kernel — base (NVMe bytes pulled) and matmul advance together,
 * bit-exact. This is the «веса не нагружая ram своим драйвером» + joint NVMe+matmul realization
 * of the fold-extract prototype (test_ludoshot_fold_extract) on an on-disk weight source.
 *
 * Testable form: a weight file stands in for NVMe-resident weight; ludoshot_fold_nvme pulls only
 * the marked rows from it (counting the bytes the NVMe leg moves) and matmuls them with
 * q38_weight_matmul. Expected bytes come from the marked-block geometry (independent), the
 * bit-exact golden from q38_weight_matmul on the full weight — not recomputed the fold's way.
 *
 * RED because ludoshot_fold_nvme does not exist yet — the current path drags the full expert
 * weight into RAM (q38_expert_get) and matmuls the whole matrix. The implementation makes this pass.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>
#include <stdio.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* Contract (impl + struct in qwen38_core.h via ../qwen38.c): pull only the marked output-row
 * blocks from an on-disk weight source (NVMe-resident stand-in), matmul each with the engine
 * kernel, report bytes the NVMe leg moved. No full-weight load. */

/* Write a rows x cols f32 matrix to a file (the NVMe-resident weight stand-in). */
static void write_weight_file(const char *path, const float *data, int rows, int cols) {
    FILE *f = fopen(path, "wb");
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
}

static void test_nvme_fold_pulls_only_marked_bitexact(void) {
    const int O = 64, K = 32;
    float *w = malloc((size_t)O * K * sizeof(float));
    for (int i = 0; i < O * K; i++) w[i] = 0.4f + 0.001f * (float)i;
    const char *path = "/tmp/ludoshot_nvme_weight.bin";
    write_weight_file(path, w, O, K);

    float x[K], y_fold[O], y_gold[O];
    for (int i = 0; i < K; i++) x[i] = 0.05f * (float)(i % 7);
    /* golden: engine kernel on the FULL weight */
    {
        Q38Weight gw; memset(&gw,0,sizeof gw);
        gw.kind=Q38_WEIGHT_F32; gw.rows=O; gw.cols=K; gw.elements=(int64_t)O*K;
        gw.data=w; gw.owns_data=0;
        q38_weight_matmul(y_gold, x, &gw, 1, K, O);
    }

    /* marked geometry: first quarter of output rows [0, O/4) */
    int lo[1] = {0}, hi[1] = {O/4};
    memset(y_fold, 0, sizeof y_fold);
    LudoShotNvmeMeter meter = {0};
    int rows = ludoshot_fold_nvme(path, O, K, x, y_fold, lo, hi, 1, &meter);

    long long full_bytes  = (long long)O * K * (long long)sizeof(float);
    long long marked_bytes = (long long)(O/4) * K * (long long)sizeof(float);

    CHECK(rows == O/4, "nvme fold must compute the marked rows (%d), got %d", O/4, rows);
    CHECK(meter.nvme_bytes_pulled == marked_bytes,
          "NVMe leg must pull ONLY the marked rows (%lld B), pulled %lld — full weight (%lld B) "
          "must NOT be loaded by its driver", marked_bytes, meter.nvme_bytes_pulled, full_bytes);
    CHECK(meter.nvme_bytes_pulled < full_bytes,
          "marked pull (%lld B) must be LESS than the full weight (%lld B) — data-reduction holds "
          "on the NVMe-resident path too", meter.nvme_bytes_pulled, full_bytes);

    int exact = 1;
    for (int r = 0; r < O/4; r++)
        if (memcmp(&y_fold[r], &y_gold[r], sizeof(float)) != 0) { exact = 0; break; }
    CHECK(exact, "nvme-folded rows must be bit-identical to the engine-kernel golden");

    free(w); remove(path);
}

static void test_nvme_fold_variations(void) {
    const int O = 48, K = 16;
    float *w = malloc((size_t)O * K * sizeof(float));
    for (int i = 0; i < O * K; i++) w[i] = 0.2f + 0.001f * (float)i;
    const char *path = "/tmp/ludoshot_nvme_weight2.bin";
    write_weight_file(path, w, O, K);
    float x[K], y[O];
    for (int i = 0; i < K; i++) x[i] = 0.1f * (float)i;

    /* two disjoint quarter-blocks -> two quarters' bytes pulled */
    int lo[2] = {0, O/2}, hi[2] = {O/4, 3*O/4};
    LudoShotNvmeMeter m = {0}; memset(y,0,sizeof y);
    ludoshot_fold_nvme(path, O, K, x, y, lo, hi, 2, &m);
    CHECK(m.nvme_bytes_pulled == (long long)(O/2)*K*(long long)sizeof(float),
          "two quarters must pull half the weight bytes, got %lld", m.nvme_bytes_pulled);
    CHECK(m.nvme_bytes_pulled < (long long)O*K*(long long)sizeof(float),
          "partial marked pull must be less than full weight");

    free(w); remove(path);
}

int main(void) {
    test_nvme_fold_pulls_only_marked_bitexact();
    test_nvme_fold_variations();
    if (fails) { fprintf(stderr, "test_ludoshot_fold_nvme: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_fold_nvme: ok\n");
    return 0;
}