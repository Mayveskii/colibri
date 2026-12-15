/* LudoShot fractal-fold gate — RED-first (AGENTS.md test-first discipline; cycle 2 §6 spec).
 *
 * LudoShot folds W·W (SwiGLU) nestedly: nasлоивание partitions the OUTPUT rows into
 * disjoint sub-blocks by mask (depth d), each sub-block streams from NVMe / DDR4, the
 * leaf is the engine kernel (q38_weight_matmul), blockresults compact in fixed ascending
 * order. Because q38_weight_matmul is row-wise and S-invariant (qwen38_core.h:1163-1169,
 * "an MTP verify forward (S=2) reproduces two decode steps bit for bit"), partitioning the
 * OUTPUT and computing each sub-block with the full-k engine kernel is BIT-IDENTICAL to the
 * full matrix — depth must NOT change the result.
 *
 * This test is RED until LudoShot exists (depth>1 is hardcoded 1 at qwen38_core.h:6500/6665).
 * It encodes the required logic; the implementation only makes it pass.
 *
 * Canonical grounding (rule n1 — verify against the landscape):
 *   - BLIS/blocked matmul: partition OUTPUT (mc rows), one writer per C element, never k-reduction
 *     (blislab bl_get_range, optimize-gemm "every thread owns its own rows of matrix C",
 *     detmatmul SPEC.md:120-122 "Reordering the K-length inner loop accumulation is not permitted").
 *   - detmatmul oracle discipline: SHA-256 over raw accumulator bytes; "every oracle must be able
 *     to fail" (mutation testing — rotate one row, the comparison must break).
 *   - colibri CONSIST=1 anti-tautology (colibri.c:10709): "never gate on a quantity true by
 *     construction" — an assertion that cannot fail is banned.
 *   - llama.cpp #29182: byte-identical greedy A/B (stock vs patched, temp 0 seed 42).
 *
 * Pattern: tests/test_qwen38_cache_grow_floor.c (#define QWEN38_NO_MAIN + #include ../qwen38.c,
 * CHECK macro, hand-built Model, return fails).
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* SHA-256 over raw y bytes (detmatmul: hash the accumulator, not decoded floats).
 * Minimal deterministic hash for the gate — depth-invariance compares hashes, not values. */
static uint64_t y_hash(const float *y, int n) {
    uint64_t h = 1469598103934665603ULL;             /* FNV-1a 64 offset basis */
    const unsigned char *p = (const unsigned char *)y;
    for (int i = 0; i < n * (int)sizeof(float); i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* A tiny synthetic expert so the fold is testable without the 37 GB model: gate/up [I,H],
 * down [H,I], known values. H=8, I=8 — small enough to hand-reason, big enough to fold. */
#define TH 8
#define TI 8

static void fill_Q38Weight_f32(Q38Weight *w, int rows, int cols, float base) {
    w->kind = Q38_WEIGHT_F32; w->rows = rows; w->cols = cols;
    w->elements = (int64_t)rows * cols;
    w->data = malloc((size_t)rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) ((float*)w->data)[i] = base + 0.01f * (float)i;
    w->owns_data = 1;
}

/* Build a minimal Model with one layer, one expert, known weights — the fold fixture. */
static Model *build_fixture(void) {
    Model *m = calloc(1, sizeof(Model));
    m->c.layers = 1; m->c.experts = 1; m->c.topk = 1;
    m->c.hidden = TH; m->c.inter = TI;
    m->cache = calloc(2, sizeof(LCache));          /* +1 row for MTP per qwen38_core.h:2616 */
    m->cache[0].cap = 1; m->cache[0].n = 0;
    m->cache[0].slots = calloc(1, sizeof(Slot));
    m->cache[0].by_expert = malloc(m->c.experts * sizeof(int));
    for (int e = 0; e < m->c.experts; e++) m->cache[0].by_expert[e] = -1;
    /* load the fixture expert's weights into slot 0 (stand in for q38_load_expert) */
    Slot *s = &m->cache[0].slots[0];
    fill_Q38Weight_f32(&s->gate, TI, TH, 0.10f);
    fill_Q38Weight_f32(&s->up,   TI, TH, 0.20f);
    fill_Q38Weight_f32(&s->down, TH, TI, 0.30f);
    s->eid = 0; s->used = 1; m->cache[0].by_expert[0] = 0; m->cache[0].n = 1;
    return m;
}

static void free_fixture(Model *m) {
    for (int k = 0; k < 3; k++) {
        Q38Weight *w = k==0?&m->cache[0].slots[0].gate : k==1?&m->cache[0].slots[0].up : &m->cache[0].slots[0].down;
        if (w->data) { free(w->data); w->data = NULL; }
    }
    free(m->cache[0].slots); free(m->cache[0].by_expert); free(m->cache); free(m);
}

/* Reference: the engine's own full-matrix SwiGLU (no folding) — the golden the fold must match. */
static void reference_swiglu(const float *x, float *y, Slot *s) {
    float g[TI], u[TI], h[TI];
    q38_weight_matmul(g, x, &s->gate, 1, TH, TI);
    q38_weight_matmul(u, x, &s->up,   1, TH, TI);
    for (int j = 0; j < TI; j++) h[j] = q38_silu(g[j]) * u[j];
    q38_weight_matmul(y, h, &s->down, 1, TI, TH);
}

/* 1. DEPTH-INVARIANCE: LudoShot fold at depth d must give the SAME bits as depth 1 / full matrix.
 *    Output-partition is row-wise invariant (q38_weight_matmul:1163) — depth must NOT change hash. */
static void test_depth_invariance(void) {
    Model *m = build_fixture();
    Slot *s = &m->cache[0].slots[0];
    float x[TH], y_ref[TH], y_d1[TH], y_d2[TH], y_d3[TH];
    for (int i = 0; i < TH; i++) x[i] = 0.05f * (float)(i % 5);
    reference_swiglu(x, y_ref, s);                       /* golden = engine full-matrix */
    LudoShotCtx ls = {0}; ls.vugg_layer = 0; ls.vugg_expert = 0;
    ls.kaira_gate = &s->gate; ls.kaira_up = &s->up; ls.kaira_down = &s->down;
    ls.flame_depth = 1; LudoShot(&ls, x, y_d1);
    ls.flame_depth = 2; LudoShot(&ls, x, y_d2);
    ls.flame_depth = 3; LudoShot(&ls, x, y_d3);
    CHECK(y_hash(y_d1, TH) == y_hash(y_ref, TH),
          "depth-1 fold must be byte-identical to engine reference (hash %llx vs %llx)",
          (unsigned long long)y_hash(y_d1,TH), (unsigned long long)y_hash(y_ref,TH));
    CHECK(y_hash(y_d2, TH) == y_hash(y_ref, TH),
          "depth-2 fold must NOT change bits (output-partition row-wise invariant)");
    CHECK(y_hash(y_d3, TH) == y_hash(y_ref, TH),
          "depth-3 fold must NOT change bits");
    free_fixture(m);
}

/* 2. BIT-EXACT vs engine kernel: fold == q38_weight_matmul path, byte for byte (llama.cpp #29182). */
static void test_bit_exact_vs_engine(void) {
    Model *m = build_fixture();
    Slot *s = &m->cache[0].slots[0];
    float x[TH], y_fold[TH], y_eng[TH];
    for (int i = 0; i < TH; i++) x[i] = 0.11f * (float)i - 0.3f;
    reference_swiglu(x, y_eng, s);
    LudoShotCtx ls = {0}; ls.vugg_layer = 0; ls.vugg_expert = 0;
    ls.kaira_gate = &s->gate; ls.kaira_up = &s->up; ls.kaira_down = &s->down;
    ls.flame_depth = 2; LudoShot(&ls, x, y_fold);
    CHECK(memcmp(y_fold, y_eng, TH * sizeof(float)) == 0,
          "LudoShot fold must be byte-identical to the engine q38_weight_matmul path");
    free_fixture(m);
}

/* 3. MUTATION SUITE THAT MUST FAIL (detmatmul: "every oracle must be able to fail").
 *    Each corrupted fold must DIVERGE from the golden — proving the gate is not tautological. */
static void test_mutation_must_fail(void) {
    Model *m = build_fixture();
    Slot *s = &m->cache[0].slots[0];
    float x[TH], y_gold[TH], y_mut[TH];
    for (int i = 0; i < TH; i++) x[i] = 0.07f * (float)i;
    reference_swiglu(x, y_gold, s);

    /* mutation A: rotate gate rows → fold must differ (wrong weight layout) */
    float gate_save[TI*TH]; memcpy(gate_save, s->gate.data, TI*TH*sizeof(float));
    float *gp = (float*)s->gate.data; float tmp = gp[0];
    memmove(gp, gp+1, (TI*TH-1)*sizeof(float)); gp[TI*TH-1] = tmp;
    LudoShotCtx ls = {0}; ls.vugg_layer=0; ls.vugg_expert=0;
    ls.kaira_gate=&s->gate; ls.kaira_up=&s->up; ls.kaira_down=&s->down; ls.flame_depth=2;
    LudoShot(&ls, x, y_mut);
    CHECK(y_hash(y_mut, TH) != y_hash(y_gold, TH),
          "row-rotation mutation MUST diverge (oracle must be able to fail)");
    memcpy(s->gate.data, gate_save, TI*TH*sizeof(float));   /* restore */

    /* mutation B: perturb input → fold must differ */
    float x2[TH]; memcpy(x2, x, TH*sizeof(float)); x2[3] += 1.0f;
    reference_swiglu(x2, y_gold, s);                        /* golden for perturbed input */
    LudoShot(&ls, x2, y_mut);
    CHECK(memcmp(y_mut, y_gold, TH*sizeof(float)) == 0,
          "perturbed-input fold must match its own golden (sanity)");
    /* and the perturbed fold must differ from the original golden */
    reference_swiglu(x, y_gold, s);
    LudoShot(&ls, x2, y_mut);
    CHECK(y_hash(y_mut, TH) != y_hash(y_gold, TH),
          "input perturbation MUST change the fold (not a constant-output oracle)");
    free_fixture(m);
}

int main(void) {
    test_depth_invariance();
    test_bit_exact_vs_engine();
    test_mutation_must_fail();
    if (fails) { fprintf(stderr, "test_ludoshot_depth: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_depth: ok\n");
    return 0;
}