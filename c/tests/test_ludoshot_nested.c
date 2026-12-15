/* LudoShot NESTED recursion gate — RED-first (the geometric fractal equation in code, rule 13).
 *
 * The owner's fractal geometry, expressed NESTEDLY in the fractal function (rule 13: «фрактальная
 * функция должна выражать геометрию абстракции вложенно к корректному результату»):
 *   свёртывание (fold)  : depth-d Kronecker partition of the OUTPUT rows — each level's sub-blocks
 *                         become the next level's parents (a fractal queue, recursive-fmm.md §2).
 *   разметка (mark)     : which sub-blocks the current computation needs (the mask M).
 *   развёртка (unfold)  : compute the marked sub-blocks via the engine-kernel leaf, compact in
 *                         fixed ascending order — bit-exact (output-row partition, row-wise
 *                         S-invariant, q38_weight_matmul:1165).
 *
 * This is the nested recursion the current LudoShot stub lacks (it runs one flat SwiGLU and
 * ignores depth). ludoshot_fold_nested recurses depth-d over the output-row axis, computes only
 * the marked sub-blocks, and is bit-identical to the full engine-kernel matmul on the marked rows.
 *
 * RED because ludoshot_fold_nested does not exist yet. Anti-tautology: golden is q38_weight_matmul
 * on the full weight; marked rows must match it bit-for-bit; unmarked rows are NOT computed (the
 * data-reduction is measurable — meter.rows_computed < full rows when the mask is a subset).
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* Contract (impl in qwen38_core.h via ../qwen38.c): recursively unfold down·h over the output-row
 * axis [row_lo,row_hi) at nesting depth `depth`, computing ONLY the marked sub-blocks (mark[] is a
 * bitmask over the 2^depth leaves, ascending) with the engine-kernel leaf, compacting ascending.
 * Bit-exact on the marked rows. Reports rows computed + bytes moved. */
int ludoshot_fold_nested(const Q38Weight *down, const float *h, float *y,
                         int row_lo, int row_hi, int depth, unsigned mark,
                         LudoShotNvmeMeter *meter);

static void fill_f32(Q38Weight *w,int rows,int cols,float base){
    memset(w,0,sizeof(*w)); w->kind=Q38_WEIGHT_F32; w->rows=rows; w->cols=cols;
    w->elements=(int64_t)rows*cols; w->data=malloc((size_t)rows*cols*sizeof(float));
    for(int i=0;i<rows*cols;i++)((float*)w->data)[i]=base+0.001f*(float)i; w->owns_data=1;
}

/* depth-d nested fold over a subset of output rows must be bit-exact vs the full engine kernel,
 * and compute only the marked leaves (data-reduction). */
static void test_nested_fold_bitexact_and_marks(void) {
    const int O = 64, K = 32, depth = 3;            /* 2^3 = 8 leaves of 8 rows each */
    Q38Weight w; fill_f32(&w, O, K, 0.4f);
    float h[K], y_fold[O], y_gold[O];
    for (int i = 0; i < K; i++) h[i] = 0.05f * (float)(i % 7);
    q38_weight_matmul(y_gold, h, &w, 1, K, O);       /* golden: full engine kernel */

    /* mark leaves {0, 3, 5} of 8 (bits 0,3,5) -> 3/8 of output rows */
    unsigned mark = (1u<<0) | (1u<<3) | (1u<<5);
    memset(y_fold, 0, sizeof y_fold);
    LudoShotNvmeMeter meter = {0};
    int rows = ludoshot_fold_nested(&w, h, y_fold, 0, O, depth, mark, &meter);

    /* marked rows = 3 leaves x 8 rows = 24 */
    CHECK(rows == 24, "nested fold must compute the 3 marked leaves (24 rows), got %d", rows);
    CHECK(meter.rows_computed == 24, "meter must report 24 computed rows, got %d", meter.rows_computed);

    /* bit-exact: each marked leaf's rows equal the golden's rows */
    int leaf_rows = O / (1<<depth);                  /* 8 */
    int exact = 1, checked = 0;
    for (int leaf = 0; leaf < (1<<depth); leaf++) {
        if (!((mark>>leaf)&1u)) continue;            /* unmarked leaf: not computed */
        int r0 = leaf*leaf_rows;
        for (int r = r0; r < r0+leaf_rows; r++) {
            checked++;
            if (memcmp(&y_fold[r], &y_gold[r], sizeof(float))) { exact = 0; break; }
        }
    }
    CHECK(exact && checked==24, "marked-leaf rows must be bit-identical to the golden (%d checked)", checked);

    /* data-reduction: only marked rows computed (24 < 64 full) */
    CHECK(meter.nvme_bytes_pulled < (long long)O*K*sizeof(float),
          "nested fold must move LESS than the full weight (marked subset)");

    free(w.data);
}

int main(void) {
    test_nested_fold_bitexact_and_marks();
    if (fails) { fprintf(stderr, "test_ludoshot_nested: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_nested: ok\n");
    return 0;
}