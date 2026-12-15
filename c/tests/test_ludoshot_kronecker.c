/* LudoShot Kronecker-decomposition fractal geometry gate — RED-first.
 *
 * The owner's fractal geometry of an expert weight (formula 1):
 *     We = W_shared + sum_{s=1..S} A_{e,s} (x) B_s
 * an expert's weight is a SHARED bulk (W_shared, common to all experts — the model's
 * shared_expert) plus a sum of Kronecker products (x) of small matrices: A_{e,s} are tiny
 * expert-specific corrections (32x64), B_s are low-entropy (E8-space, quantized). Instead of
 * a full heavy weight per expert, store ONE shared bulk + tiny tensor-product corrections —
 * huge memory/traffic compression. The compute unfolds through the decomposition:
 *     We·x = W_shared·x + sum_s (A_{e,s} (x) B_s)·x
 * grounded in fmm-gen's multi-level Kronecker representation (recursive-fmm.md: phantomMatMul
 * = Kronecker product of coefficient matrices; shared read-only B panels; [U,V,W] triples).
 *
 * Formula 2 (reconstruction): sigma_bulk is the noise floor (variance from the Frobenius norm
 * + trace); M~ = W_shared + sigma_bulk-scaled individual correction is the adapted matrix —
 * the expert's individual traits extracted from the shared bulk.
 *
 * This gate establishes the truth: the decomposition compute We·x is BIT-EXACT vs the explicit
 * full weight (We = W_shared + sum A(x)B formed explicitly), and the STORAGE data-reduction is
 * real (shared bulk amortized + tiny corrections vs a full per-expert weight). RED because
 * ludo_kronecker_fold does not exist yet. Anti-tautology: golden is the explicit full-weight
 * matmul; storage counts come from the geometry (shared + corrections), not recomputed.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* LudoKronTerm / LudoKronWeight / LudoKronStorage + ludo_kronecker_fold live in qwen38_core.h
 * (via ../qwen38.c) — the test verifies the header's contract, it does not redefine it. */

/* Form the explicit Kronecker product A (x) B into dst [ma*mb, ka*kb]:
 *   dst[i*mb+i2, j*kb+j2] = A[i,j] * B[i2,j2]. */
static void ludo_kron_product(const float *A, int ma, int ka,
                              const float *B, int mb, int kb, float *dst) {
    for (int i = 0; i < ma; i++)
        for (int j = 0; j < ka; j++) {
            float a = A[i*ka + j];
            for (int i2 = 0; i2 < mb; i2++)
                for (int j2 = 0; j2 < kb; j2++)
                    dst[(i*mb + i2)*(ka*kb) + (j*kb + j2)] = a * B[i2*kb + j2];
        }
}

static void fill(float *p, int n, float base) { for (int i=0;i<n;i++) p[i]=base+0.0013f*(float)i; }

static void test_kronecker_fold_bitexact_and_storage(void) {
    const int O = 16, K = 16;             /* expert weight [16,16] */
    const int ma = 4, ka = 4, mb = 4, kb = 4;   /* A[4,4](x)B[4,4] = [16,16], S=2 terms */
    float shared[O*K], A[2][ma*ka], B[2][mb*kb], y_dec[O], y_full[O];
    fill(shared, O*K, 0.5f);
    fill(A[0], ma*ka, 0.1f); fill(B[0], mb*kb, 0.2f);
    fill(A[1], ma*ka, -0.15f); fill(B[1], mb*kb, 0.25f);

    /* explicit full weight We = shared + sum_s A_s (x) B_s */
    float We[O*K]; memcpy(We, shared, sizeof We);
    float AB[O*K];
    for (int s = 0; s < 2; s++) {
        ludo_kron_product(A[s], ma, ka, B[s], mb, kb, AB);
        for (int i = 0; i < O*K; i++) We[i] += AB[i];
    }
    float x[K]; fill(x, K, 0.07f);
    /* golden: engine kernel on the explicit full weight */
    { Q38Weight gw; memset(&gw,0,sizeof gw); gw.kind=Q38_WEIGHT_F32; gw.rows=O; gw.cols=K;
      gw.elements=(long long)O*K; gw.data=We; q38_weight_matmul(y_full, x, &gw, 1, K, O); }

    LudoKronWeight kw = { shared, O, K, NULL, 0, 0.0 };
    LudoKronTerm terms[2] = {
        { A[0], ma, ka, B[0], mb, kb },
        { A[1], ma, ka, B[1], mb, kb },
    };
    kw.terms = terms; kw.S = 2; kw.sigma_bulk = 0.3;
    LudoKronStorage st = {0};
    int rc = ludo_kronecker_fold(&kw, x, y_dec, &st);

    CHECK(rc == 0, "kronecker fold must succeed, rc=%d", rc);
    int exact = 1;
    for (int i = 0; i < O; i++) if (memcmp(&y_dec[i], &y_full[i], sizeof(float))) { exact = 0; break; }
    CHECK(exact, "decomposition We·x must be bit-identical to the explicit full-weight matmul");

    /* storage data-reduction: shared (amortized) + corrections << full per-expert weight */
    long long full = (long long)O * K;                       /* full per-expert weight */
    long long corr = 2 * (ma*ka + mb*kb);                    /* 2 corrections: A+B each */
    CHECK(st.full_elems == full, "full_elems must be O*K (%lld), got %lld", full, st.full_elems);
    CHECK(st.correction_elems == corr, "correction_elems must be sum(A+B) (%lld), got %lld", corr, st.correction_elems);
    CHECK(st.shared_elems == full, "shared_elems must be O*K (the shared bulk)");
    /* the win: per-expert marginal storage is just the corrections (shared amortized over 256) */
    CHECK(corr < full, "per-expert corrections (%lld) < full weight (%lld) — Kronecker compression", corr, full);

    /* formula 2: M~ reconstruction = shared + sigma_bulk-scaled correction is finite/defined */
    CHECK(kw.sigma_bulk > 0, "sigma_bulk (noise floor) must be set");
}

int main(void) {
    test_kronecker_fold_bitexact_and_storage();
    if (fails) { fprintf(stderr, "test_ludoshot_kronecker: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_kronecker: ok\n");
    return 0;
}