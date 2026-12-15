/* ============================================================================
 * eye.h — Fractal Co-activation Graph + Attention Integration
 * 
 * Owner directive 2026-12-11: "когда этот фрактал будет обрабатывать данные, 
 * ему это довольно легко будет сделать когда он является eye.c"
 * 
 * Eye = vision = ability to see patterns
 * - Fractal sees co-activation patterns (which experts fire together)
 * - Attention sees token dependencies (which tokens matter)
 * - Logit mask sees which tokens are available
 * 
 * Eye.c integrates all three: fractal graph → attention optimization → 
 * parallel compute schedule
 * 
 * Storage: fractal graph on NVMe (metadata: expert connections)
 * Integration: extend existing colibri functions without replacing them
 * Metrics: prefill speedup, NVMe reads reduction, tok/s increase
 * ============================================================================ */

#ifndef EYE_H
#define EYE_H

#include <stdint.h>
#include <stddef.h>
#include <pthread.h>

/* Forward declarations */
typedef struct FractalNode FractalNode;
typedef struct FractalGraph FractalGraph;
typedef struct EyeContext EyeContext;

/* ============================================================================
 * Fractal Graph Structures
 * ============================================================================ */

/* One node in the fractal graph = one expert */
struct FractalNode {
    int expert_id;              /* Expert ID (0..255 for Qwen4) */
    int layer;                  /* Layer ID (0..39 for Qwen4) */
    
    /* Co-activated neighbors (sorted by lift descending) */
    int *neighbors;             /* Array of expert IDs */
    float *lifts;               /* Lift scores: P(i,j) / (P(i) * P(j)) */
    int neighbor_count;         /* Number of neighbors */
    
    /* Metadata */
    float heat;                 /* Selection frequency (from .coli_usage) */
    float specialization;       /* Topic affinity entropy (from expert atlas) */
};

/* Fractal graph = all nodes + connections */
struct FractalGraph {
    FractalNode *nodes;         /* Array of nodes [layers * experts] */
    int num_layers;             /* Number of layers (40 for Qwen4) */
    int experts_per_layer;      /* Experts per layer (256 for Qwen4) */
    int total_nodes;            /* num_layers * experts_per_layer */
    
    /* Graph metadata */
    float lift_threshold;       /* Minimum lift to consider an edge */
    int max_neighbors;          /* Maximum neighbors per node */
    
    /* NVMe storage path */
    char *nvme_path;            /* Path to fractal graph file on NVMe */
};

/* ============================================================================
 * Eye Context
 * ============================================================================ */

struct EyeContext {
    FractalGraph *graph;        /* Loaded fractal graph */
    
    /* Current state */
    int *active_experts;        /* Currently active experts (per layer) */
    int *active_counts;         /* Count of active experts per layer */
    int current_layer;          /* Current layer being processed */
    
    /* Predicted set (from generator) */
    int *predicted_experts;     /* Predicted experts to compute next */
    int predicted_count;        /* Count of predicted experts */
    
    /* Configuration */
    int fractal_depth;          /* Depth of fractal pass (1, 2, 3...) */
    int prefetch_batch_size;    /* Batch size for prefetch */
    
    /* Statistics */
    uint64_t fractal_passes;    /* Number of fractal passes executed */
    uint64_t predictions_made;  /* Number of predictions made */
    uint64_t nvme_reads_saved;  /* Estimated NVMe reads saved */
};

/* ============================================================================
 * API Functions
 * ============================================================================ */

/* -----------------------------------------------------------------------
 * Initialization
 * ----------------------------------------------------------------------- */

/* Initialize eye context from fractal graph file on NVMe
 * 
 * Parameters:
 *   fractal_graph_path: Path to fractal graph file (e.g., "/models/fractal.json")
 *   fractal_depth: Depth of fractal pass (default: 2)
 *   prefetch_batch_size: Batch size for prefetch (default: 8)
 * 
 * Returns: EyeContext pointer, or NULL on error
 */
EyeContext* eye_init(const char *fractal_graph_path, int fractal_depth, int prefetch_batch_size);

/* Free eye context and all associated resources */
void eye_free(EyeContext *ctx);

/* -----------------------------------------------------------------------
 * Fractal Graph Loading
 * ----------------------------------------------------------------------- */

/* Load fractal graph from NVMe file
 * 
 * Parameters:
 *   path: Path to fractal graph file (JSON or binary format)
 * 
 * Returns: FractalGraph pointer, or NULL on error
 */
FractalGraph* eye_load_graph(const char *path);

/* Save fractal graph to NVMe file
 * 
 * Parameters:
 *   graph: FractalGraph to save
 *   path: Output path
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_save_graph(FractalGraph *graph, const char *path);

/* Build fractal graph from routing trace
 * 
 * Parameters:
 *   trace_path: Path to routing trace file (from ROUTE_TRACE)
 *   num_layers: Number of layers
 *   experts_per_layer: Experts per layer
 *   lift_threshold: Minimum lift to consider an edge
 * 
 * Returns: FractalGraph pointer, or NULL on error
 */
FractalGraph* eye_build_from_trace(const char *trace_path, int num_layers, 
                                   int experts_per_layer, float lift_threshold);

/* -----------------------------------------------------------------------
 * Generator Functions
 * ----------------------------------------------------------------------- */

/* Generate neighborhood for an active expert
 * 
 * Parameters:
 *   ctx: EyeContext
 *   expert_id: Active expert ID
 *   layer: Layer ID
 *   depth: Fractal depth (how many levels to predict)
 *   output: Output array (must be allocated by caller)
 *   max_count: Maximum number of experts to return
 * 
 * Returns: Actual count of experts generated, or -1 on error
 */
int eye_generate_neighborhood(EyeContext *ctx, int expert_id, int layer,
                              int depth, int *output, int max_count);

/* Generate predicted set from all active experts
 * 
 * Parameters:
 *   ctx: EyeContext
 *   output: Output array (must be allocated by caller)
 *   max_count: Maximum number of experts to return
 * 
 * Returns: Actual count of experts generated, or -1 on error
 */
int eye_generate_predicted_set(EyeContext *ctx, int *output, int max_count);

/* -----------------------------------------------------------------------
 * Attention Integration
 * ----------------------------------------------------------------------- */

/* Preprocess attention using fractal graph
 * 
 * Called BEFORE q38_attention to optimize sparse attention pattern
 * Uses fractal graph to predict which attention heads are important
 * 
 * Parameters:
 *   ctx: EyeContext
 *   model: Model pointer (for access to layer weights)
 *   layer: Layer ID
 *   query: Query vector
 *   keys: Key matrix
 *   values: Value matrix
 */
void eye_attention_preprocess(EyeContext *ctx, void *model, int layer,
                              float *query, float *keys, float *values);

/* Postprocess attention using fractal graph
 * 
 * Called AFTER q38_attention to apply co-activation bias
 * Boosts attention weights for co-activated experts
 * 
 * Parameters:
 *   ctx: EyeContext
 *   model: Model pointer
 *   layer: Layer ID
 *   attention_weights: Attention weights to adjust
 *   seq_len: Sequence length
 */
void eye_attention_postprocess(EyeContext *ctx, void *model, int layer,
                               float *attention_weights, int seq_len);

/* -----------------------------------------------------------------------
 * MoE Integration
 * ----------------------------------------------------------------------- */

/* Predict expert candidates using fractal graph
 * 
 * Called BEFORE router selection to add co-activated experts to candidate set
 * 
 * Parameters:
 *   ctx: EyeContext
 *   layer: Layer ID
 *   candidates: Output array of expert candidates
 *   max_candidates: Maximum number of candidates
 * 
 * Returns: Actual count of candidates, or -1 on error
 */
int eye_moe_predict(EyeContext *ctx, int layer, int *candidates, int max_candidates);

/* Group experts by co-activation for efficient matmul
 * 
 * Reorders experts so co-activated experts are adjacent
 * This improves cache locality and reduces NVMe reads
 * 
 * Parameters:
 *   ctx: EyeContext
 *   layer: Layer ID
 *   expert_order: Input array of expert IDs (order to be reordered)
 *   expert_count: Number of experts
 *   output_order: Output array (reordered expert IDs)
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_group_experts(EyeContext *ctx, int layer, const int *expert_order,
                      int expert_count, int *output_order);

/* -----------------------------------------------------------------------
 * Logit Bias Integration
 * ----------------------------------------------------------------------- */

/* Apply fractal-based logit bias
 * 
 * Boosts logits for tokens associated with co-activated experts
 * 
 * Parameters:
 *   ctx: EyeContext
 *   logits: Logit array to adjust (in-place)
 *   vocab_size: Vocabulary size
 *   bias_strength: Strength of bias (0.0 to 1.0)
 */
void eye_logit_bias(EyeContext *ctx, float *logits, int vocab_size, float bias_strength);

/* -----------------------------------------------------------------------
 * Fractal Pass (Main Function)
 * ----------------------------------------------------------------------- */

/* Execute fractal pass at all levels
 * 
 * Main entry point for fractal optimization
 * Executes fractal pass at layer, expert, and block levels
 * 
 * Parameters:
 *   ctx: EyeContext
 *   model: Model pointer
 *   depth: Fractal depth (override ctx->fractal_depth if > 0)
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_fractal_pass(EyeContext *ctx, void *model, int depth);

/* Execute fractal pass at specific level
 * 
 * Parameters:
 *   ctx: EyeContext
 *   level: Level to process ("layer", "expert", "block")
 *   depth: Fractal depth
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_fractal_pass_level(EyeContext *ctx, const char *level, int depth);

/* -----------------------------------------------------------------------
 * Statistics
 * ----------------------------------------------------------------------- */

/* Print fractal statistics
 * 
 * Prints:
 *   - Number of fractal passes executed
 *   - Number of predictions made
 *   - Estimated NVMe reads saved
 *   - Average neighborhood size
 */
void eye_print_stats(EyeContext *ctx);

/* Reset statistics
 */
void eye_reset_stats(EyeContext *ctx);

/* ============================================================================
 * Matmul Integration (Fractal-aware batched matmul)
 * ----------------------------------------------------------------------- */

/* Batch structure for parallel matmul execution */
typedef struct {
    int *expert_ids;           /* Experts in this batch */
    int batch_size;            /* Batch size */
    float *route_gates;        /* Route gates for weighted sum */
} EyeMatmulBatch;

/* ============================================================================
 * Expert Lending System (Safe cross-expert computation reuse)
 * ----------------------------------------------------------------------- */

/* Lending cache entry — stores precomputed results for reuse */
typedef struct {
    int pattern_id;            /* Fractal pattern ID */
    int expert_id;             /* Expert ID that computed this */
    
    /* Precomputed intermediate results */
    float *precomputed_gate;   /* Gate output [I] */
    float *precomputed_up;     /* Up output [I] */
    float *precomputed_hidden; /* Hidden output after SwiGLU [I] */
    float *precomputed_down;   /* Down output [H] */
    
    /* Validation metadata */
    int valid;                 /* 1 if cache entry is valid */
    uint64_t last_used;        /* Timestamp of last use (microseconds) */
    uint64_t computed_at;      /* Timestamp when computed */
    
    /* Input fingerprint for validation */
    float input_fingerprint[16];  /* First 16 elements of input vector */
    float weight_fingerprint[16]; /* First 16 elements of weight matrix */
    
    /* Computation cost tracking */
    uint64_t computation_time_us;  /* Time spent computing this (microseconds) */
    int reuse_count;           /* How many times this was reused */
} EyeLendCache;

/* Lending system statistics and state */
typedef struct {
    EyeLendCache *cache;       /* Cache array [pattern_count][expert_count] */
    int cache_size;            /* Total cache entries */
    int max_entries;           /* Maximum allowed entries */

    /* Serialises store (frees+mallocs precomputed_*) against lookup/use_cached
     * (memcpy's from them) — closes the use-after-free window so a producer-consumer
     * fold can run in parallel without racing the cache. Uncontended today (fold is
     * serial), cheap; required before any parallel fold. */
    pthread_mutex_t lock;

    /* LRU eviction support */
    int *lru_order;            /* Order of usage (0 = least recently used) */
    
    /* Statistics */
    uint64_t lend_hits;        /* Successful cache hits */
    uint64_t lend_misses;      /* Cache misses */
    uint64_t lend_invalidated; /* Entries invalidated due to mismatch */
    uint64_t total_savings_us; /* Estimated time savings (microseconds) */
    uint64_t total_compute_us; /* Total computation time saved */
    
    /* Validation thresholds */
    float input_similarity_threshold;   /* Minimum input similarity (0.0-1.0) */
    float weight_similarity_threshold;  /* Minimum weight similarity (0.0-1.0) */
} EyeLendingSystem;

/* Create matmul batch from fractal graph
 * 
 * Groups active experts with their co-activated neighbors for parallel execution.
 * This is the "raise compute" mechanism — parallel matmul for related experts.
 * 
 * Parameters:
 *   ctx: EyeContext
 *   layer: Layer ID
 *   active_experts: Currently active experts (from router)
 *   active_count: Number of active experts
 * 
 * Returns: EyeMatmulBatch pointer, or NULL on error
 */
EyeMatmulBatch* eye_create_matmul_batch(EyeContext *ctx, int layer,
                                       const int *active_experts, int active_count);

/* Execute batched matmul with OpenMP parallelism
 * 
 * Performs gate/up/down matmuls for all experts in batch simultaneously.
 * Uses fractal grouping for cache-friendly memory access.
 * Integrates with lending system for computation reuse.
 * 
 * Parameters:
 *   ctx: EyeContext
 *   batch: Matmul batch to execute
 *   model: Model pointer (for expert weights)
 *   layer: Layer ID
 *   input: Input vector [H]
 *   output: Output vector [H] (accumulated)
 *   H: Hidden dimension
 *   I: Intermediate dimension
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_matmul_batch_execute(EyeContext *ctx, EyeMatmulBatch *batch,
                            void *model, int layer,
                            const float *input, float *output,
                            int H, int I);

/* Free matmul batch resources
 */
void eye_matmul_batch_free(EyeMatmulBatch *batch);

/* Check if eye matmul should be used for this step
 * 
 * Determines whether fractal-aware batching is beneficial based on:
 *   - Current expert cache state
 *   - Batch size vs sequential overhead
 *   - Memory pressure
 * 
 * Parameters:
 *   ctx: EyeContext
 *   layer: Layer ID
 *   expert_count: Number of experts to process
 * 
 * Returns: 1 if should use eye matmul, 0 otherwise
 */
int eye_should_use_matmul(EyeContext *ctx, int layer, int expert_count);

/* Update statistics after matmul execution
 * 
 * Tracks:
 *   - Parallel efficiency
 *   - Cache hit rate improvement
 *   - NVMe reads avoided
 * 
 * Parameters:
 *   ctx: EyeContext
 *   batch: Executed batch
 *   sequential_time_us: Time if executed sequentially (microseconds)
 *   parallel_time_us: Actual parallel time (microseconds)
 */
void eye_update_matmul_stats(EyeContext *ctx, EyeMatmulBatch *batch,
                            uint64_t sequential_time_us, uint64_t parallel_time_us);

/* ============================================================================
 * Lending System API
 * ----------------------------------------------------------------------- */

/* Initialize lending system
 * 
 * Parameters:
 *   pattern_count: Number of fractal patterns
 *   expert_count: Number of experts per pattern
 *   max_entries: Maximum cache entries (default: 1024)
 * 
 * Returns: EyeLendingSystem pointer, or NULL on error
 */
EyeLendingSystem* eye_lending_init(int pattern_count, int expert_count, int max_entries);

/* Lookup cached computation result
 * 
 * Validates that cached result can be reused for current input/weights.
 * Multi-level validation:
 *   1. Input fingerprint similarity
 *   2. Weight fingerprint similarity
 *   3. Temporal validity (not too old)
 * 
 * Parameters:
 *   system: Lending system
 *   pattern_id: Fractal pattern ID
 *   expert_id: Expert ID
 *   input: Current input vector
 *   weights: Current weight matrix (first 16 elements used for fingerprint)
 *   H: Hidden dimension
 * 
 * Returns: EyeLendCache pointer if valid, NULL otherwise
 */
EyeLendCache* eye_lending_lookup(EyeLendingSystem *system,
                                 int pattern_id,
                                 int expert_id,
                                 const float *input,
                                 const float *weights,
                                 int H);

/* Store computation result in cache
 * 
 * Parameters:
 *   system: Lending system
 *   pattern_id: Fractal pattern ID
 *   expert_id: Expert ID
 *   input: Input vector used for computation
 *   weights: Weight matrix used
 *   gate_result: Gate output [I]
 *   up_result: Up output [I]
 *   hidden_result: Hidden output after SwiGLU [I]
 *   down_result: Down output [H]
 *   computation_time_us: Time spent computing
 *   H: Hidden dimension
 *   I: Intermediate dimension
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_lending_store(EyeLendingSystem *system,
                      int pattern_id,
                      int expert_id,
                      const float *input,
                      const float *weights,
                      const float *gate_result,
                      const float *up_result,
                      const float *hidden_result,
                      const float *down_result,
                      uint64_t computation_time_us,
                      int H, int I);

/* Use cached result instead of recomputing
 * 
 * Parameters:
 *   system: Lending system
 *   cached: Cache entry from lookup
 *   output: Output vector [H]
 *   H: Hidden dimension
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_lending_use_cached(EyeLendingSystem *system,
                           EyeLendCache *cached,
                           float *output,
                           int H);

/* Validate if two vectors are similar enough for lending
 * 
 * Computes similarity ratio: number of matching elements / total elements
 * where "matching" means |a[i] - b[i]| < epsilon
 * 
 * Parameters:
 *   a: First vector
 *   b: Second vector
 *   length: Vector length
 *   epsilon: Tolerance for equality (default: 1e-6)
 * 
 * Returns: Similarity ratio (0.0 to 1.0)
 */
float eye_vector_similarity(const float *a, const float *b, int length, float epsilon);

/* Free lending system resources
 */
void eye_lending_free(EyeLendingSystem *system);

/* Print lending system statistics
 */
void eye_lending_print_stats(EyeLendingSystem *system);

/* ============================================================================
 * Fast Matmul with Lending — Real acceleration during inference
 * ----------------------------------------------------------------------- */

/* Initialize global lending system (call once at startup)
 */
void eye_lending_global_init(int pattern_count, int expert_count, int max_entries);

/* Get global lending system instance
 */
EyeLendingSystem* eye_lending_get_system(void);

/* Cleanup global lending system
 */
void eye_lending_global_cleanup(void);

/* Perform matmul for single expert with lending acceleration
 * 
 * CORE FUNCTION: Shows how experts "lend" from fractal.
 * - Cache hit: use precomputed result (FAST, no computation)
 * - Cache miss: compute and store for future (SLOW, but cached for next time)
 * 
 * Returns: 0 if cache hit, 1 if computed, -1 on error
 */
int eye_matmul_with_lending(EyeContext *ctx, int layer, int expert_id,
                            int pattern_id,
                            const float *input, float *output,
                            const float *weights,
                            int H, int I,
                            uint64_t *computation_time_us);

/* Batch matmul with lending — process multiple experts in parallel
 * 
 * Shows collective benefit: first expert computes, others reuse.
 * 
 * Returns: total computation time (microseconds), or -1 on error
 */
uint64_t eye_batch_matmul_with_lending(EyeContext *ctx, EyeMatmulBatch *batch,
                                       int layer,
                                       const float *input, float *output,
                                       const float *weights,
                                       int H, int I);

/* ============================================================================
 * Fractal Masks — Parallel coverage of entire matrix
 * ----------------------------------------------------------------------- */

/* Maximum arena size: configurable based on available RAM
 * Default cap at 20GB, but will be limited by actual available memory at runtime
 */
#define EYE_MAX_ARENA_BYTES (20ULL * 1024 * 1024 * 1024)
#define EYE_MAX_ARENA_FLOATS (EYE_MAX_ARENA_BYTES / sizeof(float))

/* Check available system memory before allocating large arenas
 * Returns available memory in bytes, or -1 on error
 */
uint64_t eye_get_available_memory(void);

/* Mask type for parallel fractal processing */
typedef enum {
    EYE_MASK_FULL = 0,        /* Full matrix coverage */
    EYE_MASK_QUARTER = 1,     /* Quarter matrix (parallelizable) */
    EYE_MASK_HALF = 2,        /* Half matrix */
    EYE_MASK_ROW_CHUNK = 3,   /* Row-based chunking */
    EYE_MASK_COL_CHUNK = 4,   /* Column-based chunking */
    EYE_MASK_BLOCK = 5        /* Block-based (tiled) */
} EyeMaskType;

/* Fractal mask configuration */
typedef struct {
    EyeMaskType type;         /* Mask type */
    int num_masks;            /* Number of parallel masks */
    int mask_size;            /* Size of each mask (elements) */
    int overlap;              /* Overlap between masks (for boundary handling) */
    
    /* Projection buffers for hot path — single arena allocation */
    float *projection_arena;  /* Contiguous arena for all projections */
    float **projections;      /* Array of pointers into arena [num_masks] */
    int *projection_sizes;    /* Actual size of each projection */
    int *projection_offsets;  /* Offset of each projection in arena */
    
    /* Metadata */
    int total_matrix_elements; /* Total elements in full matrix */
    int covered_elements;      /* Elements covered by all masks (honest calculation) */
    int arena_size;            /* Total arena size in floats */
} EyeFractalMasks;

/* Create fractal masks for parallel processing
 * 
 * Parameters:
 *   mask_type: Type of masking strategy
 *   num_masks: Number of parallel masks
 *   matrix_rows: Number of rows in matrix
 *   matrix_cols: Number of columns in matrix
 * 
 * Returns: EyeFractalMasks pointer, or NULL on error
 */
EyeFractalMasks* eye_create_masks(EyeMaskType mask_type, int num_masks,
                                 int matrix_rows, int matrix_cols);

/* Apply mask to matrix and extract projection
 * 
 * Parameters:
 *   masks: Fractal masks configuration
 *   mask_idx: Which mask to apply (0 to num_masks-1)
 *   matrix: Input matrix [rows][cols]
 *   projection: Output projection buffer
 *   rows: Number of rows
 *   cols: Number of columns
 * 
 * Returns: Number of elements extracted, or -1 on error
 */
int eye_apply_mask(EyeFractalMasks *masks, int mask_idx,
                   const float *matrix, float *projection,
                   int rows, int cols);

/* Combine projections from all masks into final result
 * 
 * Parameters:
 *   masks: Fractal masks configuration
 *   projections: Array of projection buffers
 *   result: Output result buffer
 *   result_size: Size of result buffer
 * 
 * Returns: 0 on success, -1 on error
 */
int eye_combine_projections(EyeFractalMasks *masks,
                            float **projections,
                            float *result,
                            int result_size);

/* Free masks resources
 */
void eye_masks_free(EyeFractalMasks *masks);

/* Get optimal number of masks for given matrix size
 * 
 * Heuristic based on:
 *   - Matrix dimensions
 *   - Available memory
 *   - Cache line size
 * 
 * Parameters:
 *   matrix_rows: Number of rows
 *   matrix_cols: Number of columns
 * 
 * Returns: Optimal number of masks
 */
int eye_optimal_mask_count(int matrix_rows, int matrix_cols);

#endif /* EYE_H */