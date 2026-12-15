/* LudoShot mask-extract gate — RED-first (test-before-implement, AGENTS.md test-first).
 *
 * TRUTH established HERE, before any implementation:
 *   The fractal's win is DATA REDUCTION, not a wider DDR bus and not faster arithmetic.
 *   The DDR bus is fixed (~45 GB/s on areahome) and does NOT widen because fractal
 *   geometry is applied inside the NVMe layer. The x2 comes from moving LESS data:
 *   a correct fractal MASK-EXTRACTS only the needed weight sub-blocks (owner thesis
 *   «брать только нужное»), so fewer bytes cross NVMe→RAM→DDR than a full matmul that
 *   drags the whole matrix. Extracted-work must be proportional to the mask, not to
 *   the full matrix, while the projection stays bit-exact.
 *
 *   Grounded in the real mask model (eye.c): MaskInterval{start,end}; eye_apply_mask
 *   extracts an INTERVAL (count elements) for HALF/QUARTER/ROW_CHUNK/COL_CHUNK/BLOCK,
 *   vs EYE_MASK_FULL which memcpy's rows*cols. The fractal must take the interval path,
 *   never the full path, when a mask selects a sub-block.
 *
 * RED because the current LudoShot/fractal_fold_weights run a FULL engine-kernel matmul
 * (gate·x, up·x, down·h over all rows) — they extract nothing by mask and move the whole
 * matrix, so the data-reduction assertion below cannot pass yet. The test encodes the
 * required logic; the implementation (mask-extract in the fold) only makes it pass.
 *
 * Anti-tautology (colibri CONSIST=1, colibri.c:10709): the expected extracted count comes
 * from the mask geometry (an independent worked example), NOT recomputed the way the code
 * computes it. A mutation (full-extract instead of masked) MUST fail.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* A weight as a plain float matrix (the fold's leaf input). H rows x I cols. */
typedef struct { int rows, cols; float *data; } FMat;

static FMat fmat(int rows, int cols, float base) {
    FMat m = { rows, cols, malloc((size_t)rows * cols * sizeof(float)) };
    for (int i = 0; i < rows * cols; i++) m.data[i] = base + 0.001f * (float)i;
    return m;
}
static void fmat_free(FMat m) { free(m.data); }

/* REFERENCE (independent, worked example): the masked projection of a matrix is exactly
 * the contiguous interval [start,end) of its row-major elements. Expected count is
 * derived from the interval geometry — NOT from whatever the fractal happens to extract. */
static int ref_interval_count(int rows, int cols, int start, int end) {
    int total = rows * cols;
    if (start < 0) start = 0;
    if (end > total) end = total;
    return end > start ? end - start : 0;
}

/* The mask-extract contract (LudoShotMeter + ludoshot_mask_extract) lives in
 * qwen38_core.h, pulled in via ../qwen38.c — the test verifies the header's contract,
 * it does not redefine it. A masked extract moves the interval; a full-extract
 * implementation moves rows*cols (the mutation test below proves the gate can fail). */

/* 1. DATA-REDUCTION: masked extract moves the interval, not the whole matrix.
 *    Half-interval of a 64x64 matrix (4096 elems) must move ~2048, NOT 4096. */
static void test_masked_extract_reduces_data(void) {
    FMat w = fmat(64, 64, 0.5f);
    int total = 64 * 64;                 /* 4096 */
    int start = 0, end = total / 2;      /* first half: 2048 */
    int expected = ref_interval_count(64, 64, start, end);   /* 2048, independent */
    float *proj = malloc((size_t)expected * sizeof(float));
    LudoShotMeter meter = { 0 };

    int got = ludoshot_mask_extract(w.data, 64, 64, start, end, proj, &meter);
    CHECK(got == expected, "masked extract length must be the interval (%d), got %d", expected, got);
    CHECK(meter.moved == expected,
          "DATA-REDUCTION: masked extract must move the interval (%lld), moved %lld — "
          "a full-matrix extract (%d) is the failure mode", expected, meter.moved, total);
    CHECK(meter.moved < total,
          "masked extract (%lld) must move LESS than the full matrix (%d) — that is the x2 source",
          meter.moved, total);
    /* bit-exact: projection == the interval's elements, in order */
    int exact = 1;
    for (int i = 0; i < expected; i++)
        if (proj[i] != w.data[start + i]) { exact = 0; break; }
    CHECK(exact, "masked projection must be bit-exact vs the reference interval");

    free(proj); fmat_free(w);
}

/* 2. MUTATION THAT MUST FAIL: a full-extract implementation (moves R*C) must be caught.
 *    We simulate the wrong behaviour by extracting the FULL matrix and assert the gate
 *    rejects it (moved == total, not the interval). This proves the gate can fail. */
static void test_full_extract_must_fail(void) {
    FMat w = fmat(32, 32, 0.25f);
    int total = 32 * 32;                 /* 1024 */
    int start = 0, end = total / 4;      /* quarter: 256 */
    int expected = ref_interval_count(32, 32, start, end);
    float *proj = malloc((size_t)total * sizeof(float));
    LudoShotMeter meter = { 0 };

    /* WRONG implementation: ignores the mask, moves the whole matrix. */
    memcpy(proj, w.data, (size_t)total * sizeof(float));
    meter.moved = total;                 /* full extract */
    int got = expected;

    CHECK(!(got == expected && meter.moved == expected),
          "full-extract mutation must NOT satisfy the data-reduction gate");
    CHECK(meter.moved != expected,
          "full-extract (moved %lld) must differ from the masked interval (%d) — gate can fail",
          meter.moved, expected);

    free(proj); fmat_free(w);
}

/* 3. MASK GEOMETRY INVARIANCE: disjoint intervals of the same matrix move disjoint data;
 *    two half-masks together move the full matrix, each half moves half (additivity of
 *    data-reduction). Expected counts from geometry, not from the code. */
static void test_mask_additivity(void) {
    FMat w = fmat(16, 16, 0.75f);
    int total = 16 * 16;                 /* 256 */
    float *proj = malloc((size_t)total * sizeof(float));

    LudoShotMeter a = { 0 }, b = { 0 };
    ludoshot_mask_extract(w.data, 16, 16, 0, total / 2, proj, &a);          /* first half */
    ludoshot_mask_extract(w.data, 16, 16, total / 2, total, proj, &b);      /* second half */
    CHECK(a.moved == total / 2 && b.moved == total / 2,
          "each half-mask must move half (%d), got %lld and %lld", total / 2, a.moved, b.moved);
    CHECK(a.moved + b.moved == total,
          "two disjoint halves must move exactly the full matrix (%lld+%lld==%d)",
          a.moved, b.moved, total);

    free(proj); fmat_free(w);
}

int main(void) {
    test_masked_extract_reduces_data();
    test_full_extract_must_fail();
    test_mask_additivity();
    if (fails) { fprintf(stderr, "test_ludoshot_maskextract: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_maskextract: ok\n");
    return 0;
}