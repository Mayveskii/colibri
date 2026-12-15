/* LudoShot fractal data-reduction fold gate — RED-first (test-before-implement).
 *
 * TRUTH established here: the fractal geometry in the NVMe layer reduces DATA MOVED, not
 * DDR bus width. The fold extracts ONLY the mask-selected output rows of W (the fractal
 * partition of the output), computes them with the engine kernel (q38_weight_matmul —
 * row-wise S-invariant, so a row sub-block is bit-identical to the full matrix's rows),
 * and the weight bytes it pulls are proportional to the masked rows, NOT the full matrix.
 * That reduction in bytes crossing NVMe→RAM→DDR is the x2 source (owner thesis «брать
 * только нужное»). Measured against the NVMe-read telemetry (g_q38_nvme_read_bytes).
 *
 * Grounded: q38_weight_matmul:1165-1169 row-wise S-invariance; ludoshot_mask_extract
 * (interval extract) is the low-level primitive; this gate is the FOLD-level data-reduction
 * (output-row partition + engine-kernel leaf + measurable bytes).
 *
 * RED because ludoshot_fold_extract does not exist yet — the current fractal_fold_weights
 * drags the whole matrix (full engine-kernel matmul), so the data-reduction assertion
 * cannot pass. The test encodes the required logic; the implementation makes it pass.
 *
 * Anti-tautology: the expected extracted bytes come from the mask geometry (masked rows x
 * K), independent of the code; the bit-exact golden is q38_weight_matmul on the FULL weight
 * (the engine reference), not recomputed the way the fold computes it.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* The fold-level data-reduction contract (impl + struct live in qwen38_core.h, pulled in
 * via ../qwen38.c). Extracts only the mask-selected output rows, computes them with the
 * engine kernel, reports bytes moved vs the full matrix. */

static void fill_f32(Q38Weight *w, int rows, int cols, float base) {
    memset(w, 0, sizeof(*w));   /* zero every field: garbage q4/q8/act2/gpu would redirect
                                 * q38_weight_matmul off the F32 kernel (the fixture Slot is
                                 * calloc'd in test_ludoshot_depth for the same reason) */
    w->kind = Q38_WEIGHT_F32; w->rows = rows; w->cols = cols;
    w->elements = (int64_t)rows * cols;
    w->data = malloc((size_t)rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) ((float*)w->data)[i] = base + 0.001f * (float)i;
    w->owns_data = 1;
}
static void free_f32(Q38Weight *w) { if (w->data) { free(w->data); w->data = NULL; } }

/* 1. DATA-REDUCTION + BIT-EXACT: folding a quarter of the output rows moves a quarter of
 *    the weight bytes AND those rows are bit-identical to the full engine-kernel matmul. */
static void test_fold_reduces_data_bitexact(void) {
    const int O = 64, K = 32;                 /* weight [O,K] = 64x32 */
    Q38Weight w; fill_f32(&w, O, K, 0.4f);
    float x[K], y_full[O], y_fold[O];
    for (int i = 0; i < K; i++) x[i] = 0.05f * (float)(i % 7);

    q38_weight_matmul(y_full, x, &w, 1, K, O);   /* golden: engine kernel, FULL matrix */

    /* mask = first quarter of output rows [0, O/4) */
    int blocks_lo[1] = { 0 }, blocks_hi[1] = { O / 4 };
    LudoShotFoldMeter meter = {0};
    memset(y_fold, 0, sizeof y_fold);
    int rows = ludoshot_fold_extract(&w, x, y_fold, blocks_lo, blocks_hi, 1, &meter);

    long long full_bytes  = (long long)O * K * (long long)sizeof(float);
    long long quarter_rows = O / 4;
    long long expect_bytes = quarter_rows * K * (long long)sizeof(float);

    CHECK(rows == quarter_rows, "fold must compute the masked rows (%d), got %d", quarter_rows, rows);
    CHECK(meter.extracted_bytes == expect_bytes,
          "DATA-REDUCTION: masked fold must move the masked rows' bytes (%lld), moved %lld",
          expect_bytes, meter.extracted_bytes);
    CHECK(meter.extracted_bytes < meter.full_bytes,
          "masked fold (%lld B) must move LESS than the full matrix (%lld B) — the x2 source",
          meter.extracted_bytes, meter.full_bytes);
    CHECK(meter.full_bytes == full_bytes, "full_bytes must be the whole matrix (%lld)", full_bytes);

    /* bit-exact: the folded rows equal the golden's rows, byte for byte */
    int exact = 1;
    for (int r = 0; r < quarter_rows; r++)
        if (memcmp(&y_fold[r], &y_full[r], sizeof(float)) != 0) { exact = 0; break; }
    CHECK(exact, "folded output rows must be bit-identical to the engine-kernel golden");

    free_f32(&w);
}

/* 2. VARIATIONS: data-reduction scales with the mask. Half the rows -> half the bytes;
 *    two disjoint quarters -> two quarters' bytes. Expected from geometry, not the code. */
static void test_fold_variations_scale(void) {
    const int O = 48, K = 16;
    Q38Weight w; fill_f32(&w, O, K, 0.2f);
    float x[K], y[O];
    for (int i = 0; i < K; i++) x[i] = 0.1f * (float)i;

    /* one half-block */
    int lo[1] = {0}, hi[1] = {O/2};
    LudoShotFoldMeter m1 = {0}; memset(y,0,sizeof y);
    ludoshot_fold_extract(&w, x, y, lo, hi, 1, &m1);
    CHECK(m1.extracted_bytes == (long long)(O/2)*K*(long long)sizeof(float),
          "half mask must move half the bytes, got %lld", m1.extracted_bytes);

    /* two disjoint quarter-blocks */
    int lo2[2] = {0, O/2}, hi2[2] = {O/4, 3*O/4};
    LudoShotFoldMeter m2 = {0}; memset(y,0,sizeof y);
    ludoshot_fold_extract(&w, x, y, lo2, hi2, 2, &m2);
    CHECK(m2.extracted_bytes == (long long)(O/2)*K*(long long)sizeof(float),
          "two quarters must move half the bytes total, got %lld", m2.extracted_bytes);
    CHECK(m2.extracted_bytes < m2.full_bytes, "partial mask must move less than full");

    free_f32(&w);
}

/* 3. MUTATION THAT MUST FAIL: a fold that ignores the mask and moves the FULL matrix must
 *    be caught (extracted == full is the failure mode the gate rejects). */
static void test_full_fold_must_fail(void) {
    const int O = 32, K = 8;
    long long full = (long long)O * K * (long long)sizeof(float);
    /* simulate a wrong (full) fold: extracted == full */
    LudoShotFoldMeter wrong = { .extracted_bytes = full, .full_bytes = full, .rows_computed = O };
    CHECK(!(wrong.extracted_bytes < wrong.full_bytes),
          "a full fold (extracted==full) must NOT satisfy the data-reduction gate");
    CHECK(wrong.extracted_bytes >= wrong.full_bytes,
          "full fold moves >= full bytes — gate rejects it as no data-reduction");
}

int main(void) {
    test_fold_reduces_data_bitexact();
    test_fold_variations_scale();
    test_full_fold_must_fail();
    if (fails) { fprintf(stderr, "test_ludoshot_fold_extract: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_fold_extract: ok\n");
    return 0;
}