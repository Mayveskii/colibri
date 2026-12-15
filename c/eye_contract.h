/* ============================================================================
 * eye_contract.h — eye.c → colibri contract
 *
 * The disagreement this resolves:
 *   - colibri's LRU cache evicts experts by recency (used timestamp)
 *   - colibri streams cold experts from NVMe on miss
 *   - but the fractal co-activation graph knows which experts will fire
 *     NEXT, regardless of recency
 *
 *   An expert can be "cold" by LRU (not recently used) yet "soon-needed"
 *   by co-activation (it fires with the currently-active experts). LRU
 *   evicts it; the fractal would keep it. Result: miss → NVMe read.
 *
 * The contract bridges them:
 *   eye.c PREDICTS (via fractal graph) which experts come next
 *   colibri PREFETCHES them (q38_prefetch_experts) before they are routed,
 *   and PROTECTS the fractal working set from LRU eviction.
 *
 * Integration point in colibri (qwen38_core.h):
 *   after rt_route() selects top-K (line ~5470 prefill, ~5657 decode):
 *     int predicted[16];
 *     int pn = eye_predict_next(g_eye_pred, idx, K, layer, predicted, 16);
 *     if (pn > 0) q38_prefetch_experts(m, layer, predicted, pn);
 *
 *   and in q38_victim(), skip slots whose expert is in the working set:
 *     eye_is_protected(g_eye_pred, layer, expert_id)
 * ============================================================================ */

#ifndef EYE_CONTRACT_H
#define EYE_CONTRACT_H

#include "eye.h"   /* EyeLendingSystem / EyeLendCache + lending API (lookup/store/use_cached) */

#ifdef __cplusplus
extern "C" {
#endif

/* Global lending system — the precomputed-result reuse cache. The colibri
 * fractal matmul reads/writes this through eye_lending_lookup/store/use_cached
 * so a repeated (input,weight) pattern skips computation. NULL until
 * eye_lending_global_init() runs → matmul falls back to plain compute. */
extern EyeLendingSystem *g_eye_lending_system;

/* Opaque fractal predictor, built from the co-activation graph */
typedef struct EyePredictor EyePredictor;

/* Global predictor instance — colibri initializes this once at model load
 * (eye_predictor_create) and the expert-path hooks (q38_victim, post-rt_route)
 * read it. NULL until initialized → all eye hooks no-op safely.
 *
 * Weak: the eye predictor is an OPTIONAL layer (g_eye_pred NULL = no graph = hooks
 * no-op). Weak linkage lets a translation unit that compiles the victim/prefetch hooks
 * but does NOT link eye.o (e.g. a unit test) resolve these to NULL instead of failing
 * to link — the runtime `if (g_eye_pred)` guards already make a NULL predictor safe.
 * The engine binary links eye.o, whose strong definitions win. */
extern EyePredictor *g_eye_pred __attribute__((weak));

/* ---------------------------------------------------------------------------
 * Lifecycle
 * ----------------------------------------------------------------------- */

/* Create a predictor from a fractal co-activation graph.
 *
 * graph_path : path to the graph file on NVMe (eye_load_graph format)
 * layers     : number of MoE layers (40 for Qwen4)
 * experts    : routed experts per layer (256 for Qwen4)
 *
 * Returns predictor, or NULL if the graph cannot be loaded.
 * colibri calls this once at model init and stores the result.
 */
EyePredictor* eye_predictor_create(const char *graph_path,
                                   int layers, int experts) __attribute__((weak));

/* Destroy the predictor and free its graph. */
void eye_predictor_destroy(EyePredictor *pred);

/* ---------------------------------------------------------------------------
 * Prediction — feeds q38_prefetch_experts()
 * ----------------------------------------------------------------------- */

/* Predict which experts will co-activate next, given the currently-routed set.
 *
 * active      : expert IDs the router just selected for this token/chunk
 * active_count: size of active[] (top-K, e.g. 8)
 * layer       : layer ID
 * out         : output buffer, filled with predicted expert IDs
 *               (excludes those already in active[])
 * max_out     : capacity of out[]
 *
 * Returns number of predictions written to out[] (0 if none / not enough
 * confidence). colibri passes out[] straight to q38_prefetch_experts().
 *
 * Prediction is a bounded BFS over the fractal graph from the active set,
 * depth-limited so we never predict the whole layer — only the near co-activation
 * neighbourhood that is about to be demanded.
 */
int eye_predict_next(EyePredictor *pred,
                     const int *active, int active_count,
                     int layer,
                     int *out, int max_out) __attribute__((weak));

/* Internal/test API: same as eye_predict_next but ALSO writes the lift of each
 * prediction into out_lift[i] (parallel array). Tests use this to verify that
 * out[] is sorted by descending lift (monotonicity) without hardcoding indices.
 * out_lift may be NULL. Not part of the colibri integration surface. */
int eye_predict_next_lift(EyePredictor *pred,
                          const int *active, int active_count,
                          int layer,
                          int *out, float *out_lift, int max_out);

/* ---------------------------------------------------------------------------
 * Eviction protection — feeds q38_victim()
 * ----------------------------------------------------------------------- */

/* Is this expert part of the fractal working set that should NOT be evicted?
 *
 * colibri's q38_victim() calls this before choosing an LRU victim. If it
 * returns 1, the slot is skipped (protected), so co-activation-hot experts
 * survive even when their recency is low.
 *
 * layer, expert_id : the candidate victim
 *
 * Returns 1 to protect, 0 to allow eviction.
 */
int eye_is_protected(EyePredictor *pred, int layer, int expert_id) __attribute__((weak));

/* Fill the working set for a layer (experts to protect this step).
 * out[] receives expert IDs; returns count. Used to build the protect[]
 * mask that q38_victim() already accepts.
 */
int eye_working_set(EyePredictor *pred, int layer, int *out, int max_out);

/* ---------------------------------------------------------------------------
 * Benchmark statistics — compare eviction-miss against baseline
 * ----------------------------------------------------------------------- */

/* Read predictor counters. Any output pointer may be NULL.
 *
 * predict_calls  : eye_predict_next() invocations
 * predict_total  : sum of predictions returned (prefetch candidates)
 * protect_checks : eye_is_protected() invocations
 * protect_hits   : returned 1 (expert protected from eviction)
 * protect_misses : returned 0 (eviction allowed)
 *
 * protect_hits / protect_checks = protection rate. Compare colibri's
 * m->miss (eviction misses) with eye enabled vs disabled to measure gain.
 */
void eye_predictor_stats(EyePredictor *pred,
                         unsigned long long *predict_calls,
                         unsigned long long *predict_total,
                         unsigned long long *protect_checks,
                         unsigned long long *protect_hits,
                         unsigned long long *protect_misses);

/* Reset all counters to zero (start a fresh measurement window). */
void eye_predictor_reset_stats(EyePredictor *pred);

#ifdef __cplusplus
}
#endif

#endif /* EYE_CONTRACT_H */