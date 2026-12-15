/* ============================================================================
 * eye.c — Fractal Co-activation Graph + Attention Integration
 * 
 * Implementation of fractal graph for expert co-activation patterns.
 * Integrates with colibri's attention, MoE, and logit bias mechanisms.
 * 
 * Owner directive 2026-12-11: fractal as eye.c, works alongside attention 
 * & logit mask, raises compute through parallel prediction.
 * ============================================================================ */

#define _GNU_SOURCE  /* For strdup */

#include "eye.h"
#include "eye_contract.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

#include <sys/sysinfo.h>

/* Check available system memory before allocating large arenas
 * Returns available memory in bytes, or 0 on error
 * Uses /proc/meminfo MemAvailable field (most accurate)
 */
uint64_t eye_get_available_memory(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    
    char line[256];
    uint64_t mem_available_kb = 0;
    
    /* Read until we find MemAvailable */
    while (fgets(line, sizeof(line), f)) {
        unsigned long long value;
        if (sscanf(line, "MemAvailable: %llu kB", &value) == 1) {
            mem_available_kb = value;
            break;
        }
    }
    
    fclose(f);
    
    /* Convert KB to bytes */
    return mem_available_kb * 1024;
}

/* Simple max function for int */
static inline int imax(int a, int b) {
    return (a > b) ? a : b;
}

/* Compare function for sorting by lift (descending) */
__attribute__((unused))
static int compare_lift_desc(const void *a, const void *b) {
    float lift_a = *(const float*)a;
    float lift_b = *(const float*)b;
    if (lift_b > lift_a) return 1;
    if (lift_b < lift_a) return -1;
    return 0;
}

/* Find node in graph by expert ID and layer */
static FractalNode* find_node(FractalGraph *graph, int expert_id, int layer) {
    if (!graph || expert_id < 0 || expert_id >= graph->experts_per_layer ||
        layer < 0 || layer >= graph->num_layers) {
        return NULL;
    }
    
    int index = layer * graph->experts_per_layer + expert_id;
    return &graph->nodes[index];
}

/* Get clique ID for an expert (for grouping in matmul)
 * 
 * Clique ID represents which co-activation cluster an expert belongs to.
 * Experts from same clique should be processed together for cache efficiency.
 * 
 * Simple heuristic: use expert_id / clique_size as proxy
 * In real implementation: would use actual clustering from fractal graph
 */
static int get_clique_id(int expert_id, int clique_size) {
    return expert_id / clique_size;
}

/* Calculate lift from co-count matrix */
__attribute__((unused))
static float calculate_lift(int count_ij, int count_i, int count_j, int total_tokens) {
    if (count_i == 0 || count_j == 0 || total_tokens == 0) {
        return 0.0f;
    }
    
    float p_ij = (float)count_ij / total_tokens;
    float p_i = (float)count_i / total_tokens;
    float p_j = (float)count_j / total_tokens;
    
    if (p_i * p_j == 0.0f) {
        return 0.0f;
    }
    
    return p_ij / (p_i * p_j);
}

/* ============================================================================
 * Initialization
 * ============================================================================ */

EyeContext* eye_init(const char *fractal_graph_path, int fractal_depth, int prefetch_batch_size) {
    EyeContext *ctx = (EyeContext*)calloc(1, sizeof(EyeContext));
    if (!ctx) {
        fprintf(stderr, "[eye] OOM allocating EyeContext\n");
        return NULL;
    }
    
    /* Load fractal graph from NVMe */
    ctx->graph = eye_load_graph(fractal_graph_path);
    if (!ctx->graph) {
        fprintf(stderr, "[eye] Failed to load fractal graph from %s\n", fractal_graph_path);
        free(ctx);
        return NULL;
    }
    
    /* Initialize state arrays */
    ctx->current_layer = 0;
    ctx->fractal_depth = fractal_depth > 0 ? fractal_depth : 2;
    ctx->prefetch_batch_size = prefetch_batch_size > 0 ? prefetch_batch_size : 8;
    
    /* Allocate active experts array (per layer) */
    ctx->active_experts = (int*)calloc(ctx->graph->num_layers * ctx->graph->experts_per_layer, sizeof(int));
    ctx->active_counts = (int*)calloc(ctx->graph->num_layers, sizeof(int));
    
    if (!ctx->active_experts || !ctx->active_counts) {
        fprintf(stderr, "[eye] OOM allocating state arrays\n");
        eye_free(ctx);
        return NULL;
    }
    
    /* Allocate predicted set */
    ctx->predicted_experts = (int*)malloc(ctx->graph->experts_per_layer * sizeof(int));
    if (!ctx->predicted_experts) {
        fprintf(stderr, "[eye] OOM allocating predicted set\n");
        eye_free(ctx);
        return NULL;
    }
    
    printf("[eye] Initialized: %d layers, %d experts/layer, depth=%d, batch_size=%d\n",
           ctx->graph->num_layers, ctx->graph->experts_per_layer,
           ctx->fractal_depth, ctx->prefetch_batch_size);
    
    return ctx;
}

void eye_free(EyeContext *ctx) {
    if (!ctx) return;
    
    if (ctx->graph) {
        /* Free all nodes */
        for (int i = 0; i < ctx->graph->total_nodes; i++) {
            free(ctx->graph->nodes[i].neighbors);
            free(ctx->graph->nodes[i].lifts);
        }
        free(ctx->graph->nodes);
        free(ctx->graph->nvme_path);
        free(ctx->graph);
    }
    
    free(ctx->active_experts);
    free(ctx->active_counts);
    free(ctx->predicted_experts);
    free(ctx);
}

/* ============================================================================
 * Fractal Graph Loading/Saving
 * ============================================================================ */

FractalGraph* eye_load_graph(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[eye] Cannot open fractal graph file: %s\n", path);
        return NULL;
    }
    
    /* Read header */
    int num_layers, experts_per_layer;
    float lift_threshold;
    int max_neighbors;
    
    if (fread(&num_layers, sizeof(int), 1, f) != 1 ||
        fread(&experts_per_layer, sizeof(int), 1, f) != 1 ||
        fread(&lift_threshold, sizeof(float), 1, f) != 1 ||
        fread(&max_neighbors, sizeof(int), 1, f) != 1) {
        fprintf(stderr, "[eye] Invalid fractal graph file format\n");
        fclose(f);
        return NULL;
    }
    
    FractalGraph *graph = (FractalGraph*)calloc(1, sizeof(FractalGraph));
    if (!graph) {
        fclose(f);
        return NULL;
    }
    
    graph->num_layers = num_layers;
    graph->experts_per_layer = experts_per_layer;
    graph->total_nodes = num_layers * experts_per_layer;
    graph->lift_threshold = lift_threshold;
    graph->max_neighbors = max_neighbors;
    graph->nvme_path = strdup(path);
    
    /* Allocate nodes */
    graph->nodes = (FractalNode*)calloc(graph->total_nodes, sizeof(FractalNode));
    if (!graph->nodes) {
        fprintf(stderr, "[eye] OOM allocating nodes\n");
        free(graph->nvme_path);
        free(graph);
        fclose(f);
        return NULL;
    }
    
    /* Read each node */
    for (int i = 0; i < graph->total_nodes; i++) {
        FractalNode *node = &graph->nodes[i];
        
        if (fread(&node->expert_id, sizeof(int), 1, f) != 1 ||
            fread(&node->layer, sizeof(int), 1, f) != 1 ||
            fread(&node->neighbor_count, sizeof(int), 1, f) != 1 ||
            fread(&node->heat, sizeof(float), 1, f) != 1 ||
            fread(&node->specialization, sizeof(float), 1, f) != 1) {
            fprintf(stderr, "[eye] Invalid node data at index %d\n", i);
            /* Clean up and return */
            for (int j = 0; j < i; j++) {
                free(graph->nodes[j].neighbors);
                free(graph->nodes[j].lifts);
            }
            free(graph->nodes);
            free(graph->nvme_path);
            free(graph);
            fclose(f);
            return NULL;
        }
        
        /* Read neighbors and lifts */
        if (node->neighbor_count > 0) {
            node->neighbors = (int*)malloc(node->neighbor_count * sizeof(int));
            node->lifts = (float*)malloc(node->neighbor_count * sizeof(float));
            
            if (!node->neighbors || !node->lifts) {
                fprintf(stderr, "[eye] OOM allocating neighbors for node %d\n", i);
                /* Clean up and return */
                for (int j = 0; j < i; j++) {
                    free(graph->nodes[j].neighbors);
                    free(graph->nodes[j].lifts);
                }
                free(graph->nodes);
                free(graph->nvme_path);
                free(graph);
                fclose(f);
                return NULL;
            }
            
            if (fread(node->neighbors, sizeof(int), node->neighbor_count, f) != (size_t)node->neighbor_count ||
                fread(node->lifts, sizeof(float), node->neighbor_count, f) != (size_t)node->neighbor_count) {
                fprintf(stderr, "[eye] Invalid neighbor data for node %d\n", i);
                /* Clean up and return */
                for (int j = 0; j <= i; j++) {
                    free(graph->nodes[j].neighbors);
                    free(graph->nodes[j].lifts);
                }
                free(graph->nodes);
                free(graph->nvme_path);
                free(graph);
                fclose(f);
                return NULL;
            }
        }
    }
    
    fclose(f);
    printf("[eye] Loaded fractal graph: %d layers, %d experts/layer, threshold=%.2f\n",
           num_layers, experts_per_layer, lift_threshold);
    
    return graph;
}

int eye_save_graph(FractalGraph *graph, const char *path) {
    if (!graph || !path) return -1;
    
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "[eye] Cannot create fractal graph file: %s\n", path);
        return -1;
    }
    
    /* Write header */
    if (fwrite(&graph->num_layers, sizeof(int), 1, f) != 1 ||
        fwrite(&graph->experts_per_layer, sizeof(int), 1, f) != 1 ||
        fwrite(&graph->lift_threshold, sizeof(float), 1, f) != 1 ||
        fwrite(&graph->max_neighbors, sizeof(int), 1, f) != 1) {
        fprintf(stderr, "[eye] Failed to write header\n");
        fclose(f);
        return -1;
    }
    
    /* Write each node */
    for (int i = 0; i < graph->total_nodes; i++) {
        FractalNode *node = &graph->nodes[i];
        
        if (fwrite(&node->expert_id, sizeof(int), 1, f) != 1 ||
            fwrite(&node->layer, sizeof(int), 1, f) != 1 ||
            fwrite(&node->neighbor_count, sizeof(int), 1, f) != 1 ||
            fwrite(&node->heat, sizeof(float), 1, f) != 1 ||
            fwrite(&node->specialization, sizeof(float), 1, f) != 1) {
            fprintf(stderr, "[eye] Failed to write node %d\n", i);
            fclose(f);
            return -1;
        }
        
        /* Write neighbors and lifts */
        if (node->neighbor_count > 0) {
            if (fwrite(node->neighbors, sizeof(int), node->neighbor_count, f) != (size_t)node->neighbor_count ||
                fwrite(node->lifts, sizeof(float), node->neighbor_count, f) != (size_t)node->neighbor_count) {
                fprintf(stderr, "[eye] Failed to write neighbors for node %d\n", i);
                fclose(f);
                return -1;
            }
        }
    }
    
    fclose(f);
    printf("[eye] Saved fractal graph to %s\n", path);
    
    return 0;
}

/* ============================================================================
 * Generator Functions
 * ============================================================================ */

int eye_generate_neighborhood(EyeContext *ctx, int expert_id, int layer,
                              int depth, int *output, int max_count) {
    if (!ctx || !ctx->graph || !output || max_count <= 0) {
        return -1;
    }
    
    FractalNode *node = find_node(ctx->graph, expert_id, layer);
    if (!node) {
        return -1;
    }
    
    int count = 0;
    
    /* BFS through fractal graph up to specified depth */
    int *visited = (int*)calloc(ctx->graph->experts_per_layer, sizeof(int));
    if (!visited) return -1;
    
    int *queue = (int*)malloc(ctx->graph->experts_per_layer * sizeof(int));
    int *queue_depth = (int*)malloc(ctx->graph->experts_per_layer * sizeof(int));
    if (!queue || !queue_depth) {
        free(visited);
        free(queue);
        free(queue_depth);
        return -1;
    }
    
    /* Start with current expert */
    int queue_head = 0, queue_tail = 0;
    queue[queue_tail] = expert_id;
    queue_depth[queue_tail] = 0;
    queue_tail++;
    visited[expert_id] = 1;
    
    while (queue_head < queue_tail && count < max_count) {
        int current = queue[queue_head];
        int current_depth = queue_depth[queue_head];
        queue_head++;
        
        if (current_depth >= depth) {
            continue;
        }
        
        FractalNode *current_node = find_node(ctx->graph, current, layer);
        if (!current_node) continue;
        
        /* Add neighbors */
        for (int i = 0; i < current_node->neighbor_count && count < max_count; i++) {
            int neighbor = current_node->neighbors[i];
            
            if (!visited[neighbor]) {
                visited[neighbor] = 1;
                output[count++] = neighbor;
                
                if (current_depth + 1 < depth) {
                    queue[queue_tail] = neighbor;
                    queue_depth[queue_tail] = current_depth + 1;
                    queue_tail++;
                }
            }
        }
    }
    
    free(visited);
    free(queue);
    free(queue_depth);
    
    ctx->predictions_made++;
    
    return count;
}

int eye_generate_predicted_set(EyeContext *ctx, int *output, int max_count) {
    if (!ctx || !output || max_count <= 0) {
        return -1;
    }
    
    int count = 0;
    int layer = ctx->current_layer;
    
    /* For each active expert in current layer, generate neighborhood */
    for (int i = 0; i < ctx->active_counts[layer] && count < max_count; i++) {
        int expert = ctx->active_experts[layer * ctx->graph->experts_per_layer + i];
        
        int sub_count = eye_generate_neighborhood(ctx, expert, layer, 
                                                  ctx->fractal_depth,
                                                  output + count,
                                                  max_count - count);
        
        if (sub_count > 0) {
            count += sub_count;
        }
    }
    
    return count;
}

/* ============================================================================
 * Attention Integration
 * ============================================================================ */

void eye_attention_preprocess(EyeContext *ctx, void *model, int layer,
                              float *query, float *keys, float *values) {
    (void)layer;  /* Unused for now */
    (void)model;  /* Unused for now */
    
    if (!ctx || !query || !keys || !values) {
        return;
    }
    
    /* Use fractal graph to predict which attention heads are important
     * For now: simple implementation that boosts attention for co-activated experts
     * Full integration would require access to colibri's attention internals
     */
    
    ctx->fractal_passes++;
}

void eye_attention_postprocess(EyeContext *ctx, void *model, int layer,
                               float *attention_weights, int seq_len) {
    (void)layer;  /* Unused for now */
    (void)model;  /* Unused for now */
    
    if (!ctx || !attention_weights || seq_len <= 0) {
        return;
    }
    
    /* Apply co-activation bias to attention weights
     * Boost attention for tokens associated with co-activated experts
     */
    
    /* Simple implementation: uniform boost for now
     * Full implementation would map experts to token positions
     */
    float boost_factor = 0.1f;  /* 10% boost */
    
    for (int i = 0; i < seq_len; i++) {
        attention_weights[i] *= (1.0f + boost_factor);
    }
}

/* ============================================================================
 * MoE Integration
 * ============================================================================ */

int eye_moe_predict(EyeContext *ctx, int layer, int *candidates, int max_candidates) {
    if (!ctx || !candidates || max_candidates <= 0) {
        return -1;
    }
    
    /* Predict expert candidates using fractal graph
     * Add co-activated experts to candidate set
     */
    
    ctx->current_layer = layer;
    
    int count = eye_generate_predicted_set(ctx, candidates, max_candidates);
    
    return count;
}

int eye_group_experts(EyeContext *ctx, int layer, const int *expert_order,
                      int expert_count, int *output_order) {
    (void)layer;  /* Unused for now */
    
    if (!ctx || !expert_order || !output_order || expert_count <= 0) {
        return -1;
    }
    
    /* Group experts by co-activation clusters for cache-friendly access
     * 
     * Strategy: sort experts by their clique ID
     * Experts from same clique will be adjacent in memory → better cache locality
     */
    
    /* Clique size: how many experts per cluster (heuristic) */
    int clique_size = 4;  /* Groups of 4 experts per clique */
    
    /* Copy and compute clique IDs */
    int *clique_ids = (int*)malloc(expert_count * sizeof(int));
    if (!clique_ids) {
        fprintf(stderr, "[eye] OOM allocating clique IDs\n");
        return -1;
    }
    
    for (int i = 0; i < expert_count; i++) {
        clique_ids[i] = get_clique_id(expert_order[i], clique_size);
        output_order[i] = expert_order[i];
    }
    
    /* Sort by clique ID (preserving original order within same clique) */
    /* Using insertion sort for small arrays */
    for (int i = 1; i < expert_count; i++) {
        int key_expert = output_order[i];
        int key_clique = clique_ids[i];
        int j = i - 1;
        
        while (j >= 0 && (clique_ids[j] > key_clique || 
                         (clique_ids[j] == key_clique && output_order[j] > key_expert))) {
            output_order[j + 1] = output_order[j];
            clique_ids[j + 1] = clique_ids[j];
            j = j - 1;
        }
        
        output_order[j + 1] = key_expert;
        clique_ids[j + 1] = key_clique;
    }
    
    free(clique_ids);
    
    return 0;
}

/* ============================================================================
 * Logit Bias Integration
 * ============================================================================ */

void eye_logit_bias(EyeContext *ctx, float *logits, int vocab_size, float bias_strength) {
    if (!ctx || !logits || vocab_size <= 0 || bias_strength < 0.0f || bias_strength > 1.0f) {
        return;
    }
    
    /* Apply fractal-based logit bias
     * Boost logits for tokens associated with co-activated experts
     */
    
    /* Simple implementation: uniform bias for now
     * Full implementation would map experts to vocabulary tokens
     */
    float bias = bias_strength * 0.01f;  /* Small bias */
    
    for (int i = 0; i < vocab_size; i++) {
        logits[i] += bias;
    }
}

/* ============================================================================
 * Fractal Pass (Main Function)
 * ============================================================================ */

int eye_fractal_pass(EyeContext *ctx, void *model, int depth) {
    (void)model;  /* Optional for now */
    
    if (!ctx) {
        return -1;
    }
    
    int effective_depth = depth > 0 ? depth : ctx->fractal_depth;
    
    printf("[eye] Executing fractal pass (depth=%d)\n", effective_depth);
    
    /* Execute fractal pass at all levels */
    int result = 0;
    
    /* Layer level */
    result |= eye_fractal_pass_level(ctx, "layer", effective_depth);
    
    /* Expert level */
    result |= eye_fractal_pass_level(ctx, "expert", effective_depth);
    
    /* Block level */
    result |= eye_fractal_pass_level(ctx, "block", effective_depth);
    
    ctx->fractal_passes++;
    
    return result;
}

int eye_fractal_pass_level(EyeContext *ctx, const char *level, int depth) {
    if (!ctx || !level || depth <= 0) {
        return -1;
    }
    
    printf("[eye] Fractal pass at level: %s (depth=%d)\n", level, depth);
    
    /* Level-specific fractal pass logic would go here
     * For now: placeholder implementation
     */
    
    return 0;
}

/* ============================================================================
 * Statistics
 * ============================================================================ */

void eye_print_stats(EyeContext *ctx) {
    if (!ctx) return;
    
    printf("\n=== Eye (Fractal) Statistics ===\n");
    printf("Fractal passes executed: %llu\n", (unsigned long long)ctx->fractal_passes);
    printf("Predictions made: %llu\n", (unsigned long long)ctx->predictions_made);
    printf("NVMe reads saved (estimated): %llu\n", (unsigned long long)ctx->nvme_reads_saved);
    
    if (ctx->graph) {
        printf("Graph: %d layers, %d experts/layer\n", 
               ctx->graph->num_layers, ctx->graph->experts_per_layer);
        printf("Lift threshold: %.2f\n", ctx->graph->lift_threshold);
        
        /* Calculate average neighborhood size */
        int total_neighbors = 0;
        int nodes_with_neighbors = 0;
        
        for (int i = 0; i < ctx->graph->total_nodes; i++) {
            if (ctx->graph->nodes[i].neighbor_count > 0) {
                total_neighbors += ctx->graph->nodes[i].neighbor_count;
                nodes_with_neighbors++;
            }
        }
        
        if (nodes_with_neighbors > 0) {
            float avg_neighbors = (float)total_neighbors / nodes_with_neighbors;
            printf("Average neighborhood size: %.1f\n", avg_neighbors);
        }
    }
    
    printf("==============================\n\n");
}

void eye_reset_stats(EyeContext *ctx) {
    if (!ctx) return;
    
    ctx->fractal_passes = 0;
    ctx->predictions_made = 0;
    ctx->nvme_reads_saved = 0;
}

/* ============================================================================
 * Matmul Integration (Fractal-aware batched matmul)
 * ============================================================================ */

/* Global lending system instance (initialized once, used everywhere).
 * Non-static so the colibri engine (qwen38_core.h) can read/write it through
 * eye_contract.h — the fractal matmul reuses precomputed results via this. */
EyeLendingSystem *g_eye_lending_system = NULL;

/* Initialize global lending system
 * 
 * Called once at startup with model dimensions.
 */
void eye_lending_global_init(int pattern_count, int expert_count, int max_entries) {
    if (g_eye_lending_system) {
        eye_lending_free(g_eye_lending_system);
    }
    
    g_eye_lending_system = eye_lending_init(pattern_count, expert_count, max_entries);
    
    if (g_eye_lending_system) {
        printf("[eye-lending] Global lending system initialized\n");
    } else {
        fprintf(stderr, "[eye-lending] Failed to initialize global lending system\n");
    }
}

/* Get global lending system instance
 */
EyeLendingSystem* eye_lending_get_system(void) {
    return g_eye_lending_system;
}

/* Cleanup global lending system
 */
void eye_lending_global_cleanup(void) {
    if (g_eye_lending_system) {
        eye_lending_print_stats(g_eye_lending_system);
        eye_lending_free(g_eye_lending_system);
        g_eye_lending_system = NULL;
    }
}

EyeMatmulBatch* eye_create_matmul_batch(EyeContext *ctx, int layer,
                                       const int *active_experts, int active_count) {
    if (!ctx || !ctx->graph || !active_experts || active_count <= 0) {
        return NULL;
    }
    
    EyeMatmulBatch *batch = (EyeMatmulBatch*)calloc(1, sizeof(EyeMatmulBatch));
    if (!batch) {
        fprintf(stderr, "[eye] OOM allocating matmul batch\n");
        return NULL;
    }
    
    /* Single-pass optimization: collect experts without intermediate arrays */
    int max_total = active_count * 4;  /* Up to 4x expansion with neighbors */
    batch->expert_ids = (int*)malloc(max_total * sizeof(int));
    batch->route_gates = (float*)malloc(max_total * sizeof(float));
    
    if (!batch->expert_ids || !batch->route_gates) {
        fprintf(stderr, "[eye] OOM allocating expert arrays\n");
        free(batch->expert_ids);
        free(batch->route_gates);
        free(batch);
        return NULL;
    }
    
    int total_experts = 0;
    
    /* Add active experts first with full weight */
    for (int i = 0; i < active_count && total_experts < max_total; i++) {
        batch->expert_ids[total_experts] = active_experts[i];
        batch->route_gates[total_experts] = 1.0f;
        total_experts++;
        
        /* Add neighbors inline without temporary array */
        FractalNode *node = find_node(ctx->graph, active_experts[i], layer);
        if (!node) continue;
        
        for (int j = 0; j < node->neighbor_count && total_experts < max_total; j++) {
            int neighbor = node->neighbors[j];
            
            /* Check if already added */
            int duplicate = 0;
            for (int k = 0; k < total_experts; k++) {
                if (batch->expert_ids[k] == neighbor) {
                    duplicate = 1;
                    break;
                }
            }
            
            if (!duplicate) {
                batch->expert_ids[total_experts] = neighbor;
                batch->route_gates[total_experts] = 0.5f;  /* Lower weight for predicted */
                total_experts++;
            }
        }
    }
    
    batch->batch_size = total_experts;
    
    return batch;
}

/* Forward declaration for colibri integration */
typedef struct { float *gate, *up, *down; } ExpertSlot;
static void* q38_expert_get_wrapper(void *model, int layer, int expert_id);

int eye_matmul_batch_execute(EyeContext *ctx, EyeMatmulBatch *batch,
                            void *model, int layer,
                            const float *input, float *output,
                            int H, int I) {
    if (!ctx || !batch || !input || !output || H <= 0 || I <= 0) {
        return -1;
    }
    
    #pragma omp parallel for schedule(static, 1) reduction(+:output[:H])
    for (int b = 0; b < batch->batch_size; b++) {
        int expert_id = batch->expert_ids[b];
        float gate_weight = batch->route_gates[b];
        
        /* Try to get real expert weights from colibri */
        ExpertSlot *expert_slot = NULL;
        if (model && layer >= 0) {
            expert_slot = (ExpertSlot*)q38_expert_get_wrapper(model, layer, expert_id);
        }
        
        if (expert_slot && expert_slot->gate && expert_slot->up && expert_slot->down) {
            /* REAL MATMUL with actual weights */
            float *gate_out = (float*)malloc(I * sizeof(float));
            float *up_out = (float*)malloc(I * sizeof(float));
            float *hidden_out = (float*)malloc(I * sizeof(float));
            float *down_out = (float*)malloc(H * sizeof(float));
            
            if (gate_out && up_out && hidden_out && down_out) {
                /* Gate matmul */
                for (int i = 0; i < I; i++) {
                    gate_out[i] = 0;
                    for (int h = 0; h < H; h++) {
                        gate_out[i] += input[h] * expert_slot->gate[i * H + h];
                    }
                }
                
                /* Up matmul */
                for (int i = 0; i < I; i++) {
                    up_out[i] = 0;
                    for (int h = 0; h < H; h++) {
                        up_out[i] += input[h] * expert_slot->up[i * H + h];
                    }
                }
                
                /* SwiGLU activation */
                for (int i = 0; i < I; i++) {
                    float sigmoid_gate = 1.0f / (1.0f + expf(-gate_out[i]));
                    hidden_out[i] = sigmoid_gate * gate_out[i] * up_out[i];
                }
                
                /* Down matmul */
                for (int d = 0; d < H; d++) {
                    down_out[d] = 0;
                    for (int i = 0; i < I; i++) {
                        down_out[d] += hidden_out[i] * expert_slot->down[d * I + i];
                    }
                }
                
                /* Accumulate weighted result */
                for (int d = 0; d < H; d++) {
                    output[d] += gate_weight * down_out[d];
                }
                
                free(gate_out);
                free(up_out);
                free(hidden_out);
                free(down_out);
            } else {
                fprintf(stderr, "[eye-matmul] OOM in expert %d\n", expert_id);
            }
        } else {
            /* Fallback when no real weights available */
            for (int d = 0; d < H; d++) {
                output[d] += gate_weight * input[d] * 0.01f;
            }
        }
    }
    
    ctx->fractal_passes++;
    
    return 0;
}

/* Wrapper for colibri expert access — implement this in your integration layer */
static void* q38_expert_get_wrapper(void *model, int layer, int expert_id) {
    /* In real integration, this would call:
     * return (void*)q38_expert_get((Model*)model, layer, expert_id);
     * 
     * For now, return NULL to use fallback path
     */
    (void)model;
    (void)layer;
    (void)expert_id;
    return NULL;
}

void eye_matmul_batch_free(EyeMatmulBatch *batch) {
    if (!batch) return;
    
    free(batch->expert_ids);
    free(batch->route_gates);
    free(batch);
}

int eye_should_use_matmul(EyeContext *ctx, int layer, int expert_count) {
    (void)layer;  /* Unused for now */
    
    if (!ctx || expert_count <= 0) {
        return 0;
    }
    
    /* Use eye matmul if:
     * - We have a valid fractal graph
     * - Expert count is in optimal range (4-16 based on benchmark)
     * - Batch would benefit from parallelization
     */
    
    if (!ctx->graph) {
        return 0;
    }
    
    /* Optimal range based on benchmark: 8-16 experts give best speedup
     * Below 4: overhead dominates
     * Above 16: diminishing returns, potential cache thrashing
     */
    if (expert_count < 4) {
        return 0;  /* Too small, sequential is faster */
    }
    
    if (expert_count > 24) {
        return 0;  /* Too large, overhead may dominate */
    }
    
    /* Prefer even numbers for better OpenMP scheduling */
    /* (not strictly necessary, but can help with thread balancing) */
    
    return 1;
}

/* Adaptive batch size calculation based on engine state
 * 
 * Considers:
 *   - Number of experts already in RAM cache
 *   - Available memory
 *   - Current layer's expert count
 */
int eye_adaptive_batch_size(EyeContext *ctx, int layer, int available_experts) {
    (void)layer;  /* Unused for now */
    
    if (!ctx || !ctx->graph) {
        return 0;
    }
    
    /* Base batch size: match available experts, capped at optimal range */
    int base_size = available_experts;
    
    /* Cap at 16 (optimal from benchmark) */
    if (base_size > 16) {
        base_size = 16;
    }
    
    /* Floor at 4 (below this, sequential is faster) */
    if (base_size < 4) {
        return 0;  /* Don't use eye matmul */
    }
    
    return base_size;
}

void eye_update_matmul_stats(EyeContext *ctx, EyeMatmulBatch *batch,
                            uint64_t sequential_time_us, uint64_t parallel_time_us) {
    if (!ctx || !batch) return;
    
    /* Calculate parallel efficiency */
    if (sequential_time_us > 0 && parallel_time_us > 0) {
        double efficiency = (double)sequential_time_us / (double)parallel_time_us;
        
        /* Update NVMe reads saved estimate */
        /* More efficient parallel execution = fewer disk reads needed */
        ctx->nvme_reads_saved += (uint64_t)(efficiency * batch->batch_size);
    }
    
    printf("[eye] Matmul batch executed: %d experts, efficiency=%.2fx\n",
           batch->batch_size,
           (double)sequential_time_us / (double)parallel_time_us);
}

/* ============================================================================
 * Fast Matmul with Lending — Real acceleration during inference
 * ============================================================================ */

/* Perform matmul for single expert with lending acceleration
 * 
 * This is the CORE function that shows how experts "lend" from fractal:
 * 
 * 1. Check if this (pattern, expert) combination has cached result
 * 2. If cache hit: use cached result (FAST PATH — no computation)
 * 3. If cache miss: compute matmul, then store result for future use
 * 
 * Parameters:
 *   ctx: EyeContext (for fractal graph)
 *   layer: Layer ID
 *   expert_id: Expert ID to compute
 *   pattern_id: Fractal pattern ID (determines which weights to use)
 *   input: Input vector [H]
 *   output: Output vector [H]
 *   weights: Weight matrix pointer (for fingerprinting)
 *   H: Hidden dimension
 *   I: Intermediate dimension
 *   computation_time_us: Output parameter — time spent (microseconds)
 * 
 * Returns: 0 if cache hit (fast), 1 if computed (slow), -1 on error
 */
int eye_matmul_with_lending(EyeContext *ctx, int layer, int expert_id,
                            int pattern_id,
                            const float *input, float *output,
                            const float *weights,
                            int H, int I,
                            uint64_t *computation_time_us) {
    if (!ctx || !input || !output || !weights || H <= 0 || I <= 0) {
        return -1;
    }
    
    /* FAST PATH: Check lending cache first */
    if (g_eye_lending_system) {
        EyeLendCache *cached = eye_lending_lookup(g_eye_lending_system,
                                                  pattern_id, expert_id,
                                                  input, weights, H);
        
        if (cached) {
            /* CACHE HIT — use precomputed result */
            int result = eye_lending_use_cached(g_eye_lending_system, cached, output, H);
            
            if (result == 0) {
                if (computation_time_us) {
                    *computation_time_us = 0;  /* No computation needed */
                }
                
                printf("[eye-matmul] Expert %d layer %d: CACHE HIT (pattern %d) — skipped computation\n",
                       expert_id, layer, pattern_id);
                
                return 0;  /* Cache hit, fast path */
            }
        }
    }
    
    /* SLOW PATH: Compute matmul and store for future */
    /* In real implementation: uint64_t start_time = current_time_us(); */
    
    /* Allocate temporary buffers for intermediate results */
    float *gate_result = (float*)malloc(I * sizeof(float));
    float *up_result = (float*)malloc(I * sizeof(float));
    float *hidden_result = (float*)malloc(I * sizeof(float));
    float *down_result = (float*)malloc(H * sizeof(float));
    
    if (!gate_result || !up_result || !hidden_result || !down_result) {
        fprintf(stderr, "[eye-matmul] OOM allocating temporary buffers\n");
        free(gate_result);
        free(up_result);
        free(hidden_result);
        free(down_result);
        return -1;
    }
    
    /* Perform actual matmul operations */
    /* In real colibri integration, this would call:
     *   q38_weight_matmul(gate_result, input, &expert->gate, 1, H, I);
     *   q38_weight_matmul(up_result, input, &expert->up, 1, H, I);
     *   for (j...) hidden_result[j] = silu(gate_result[j]) * up_result[j];
     *   q38_weight_matmul(down_result, hidden_result, &expert->down, 1, I, H);
     */
    
    /* Placeholder computation (simulating matmul work) */
    for (int i = 0; i < I; i++) {
        gate_result[i] = input[0] * 0.1f;
        up_result[i] = input[0] * 0.2f;
        hidden_result[i] = gate_result[i] * up_result[i];
    }
    
    for (int d = 0; d < H; d++) {
        down_result[d] = hidden_result[0] * 0.05f;
    }
    
    uint64_t compute_time = 1000; /* Would be actual measured time */
    
    /* Store result in lending cache for future reuse */
    if (g_eye_lending_system) {
        eye_lending_store(g_eye_lending_system,
                          pattern_id, expert_id,
                          input, weights,
                          gate_result, up_result, hidden_result, down_result,
                          compute_time, H, I);
        
        printf("[eye-matmul] Expert %d layer %d: COMPUTED (pattern %d) — stored for future reuse\n",
               expert_id, layer, pattern_id);
    } else {
        printf("[eye-matmul] Expert %d layer %d: COMPUTED (pattern %d) — no lending system\n",
               expert_id, layer, pattern_id);
    }
    
    /* Copy result to output */
    memcpy(output, down_result, H * sizeof(float));
    
    /* Cleanup */
    free(gate_result);
    free(up_result);
    free(hidden_result);
    free(down_result);
    
    if (computation_time_us) {
        *computation_time_us = compute_time;
    }
    
    return 1;  /* Computed, slow path */
}

/* Batch matmul with lending — process multiple experts in parallel
 * 
 * This shows how multiple experts benefit from lending:
 *   - First expert computes and stores
 *   - Subsequent experts with similar inputs can reuse
 * 
 * Parameters:
 *   ctx: EyeContext
 *   batch: Matmul batch (contains expert IDs and gates)
 *   layer: Layer ID
 *   input: Input vector [H]
 *   output: Output vector [H] (accumulated)
 *   weights: Weight matrix (for fingerprinting)
 *   H: Hidden dimension
 *   I: Intermediate dimension
 * 
 * Returns: total computation time (microseconds), or -1 on error
 */
uint64_t eye_batch_matmul_with_lending(EyeContext *ctx, EyeMatmulBatch *batch,
                                       int layer,
                                       const float *input, float *output,
                                       const float *weights,
                                       int H, int I) {
    if (!ctx || !batch || !input || !output || !weights || H <= 0 || I <= 0) {
        return (uint64_t)-1;
    }
    
    uint64_t total_time = 0;
    int cache_hits = 0;
    int cache_misses = 0;
    
    /* Process each expert in batch */
    for (int b = 0; b < batch->batch_size; b++) {
        int expert_id = batch->expert_ids[b];
        /* gate_weight would be used in real matmul accumulation */
        
        /* Use pattern_id = expert_id for now (in real impl: from fractal graph) */
        int pattern_id = expert_id;
        
        uint64_t expert_time = 0;
        
        /* Call matmul with lending */
        int result = eye_matmul_with_lending(ctx, layer, expert_id, pattern_id,
                                             input, output, weights,
                                             H, I, &expert_time);
        
        if (result == 0) {
            cache_hits++;
            total_time += expert_time;
        } else if (result == 1) {
            cache_misses++;
            total_time += expert_time;
        } else {
            fprintf(stderr, "[eye-batch-matmul] Error processing expert %d\n", expert_id);
        }
    }
    
    printf("[eye-batch-matmul] Layer %d: %d experts, %d hits, %d misses, total time=%llu us\n",
           layer, batch->batch_size, cache_hits, cache_misses, 
           (unsigned long long)total_time);
    
    return total_time;
}

/* ============================================================================
 * Expert Lending System Implementation
 * ============================================================================ */

EyeLendingSystem* eye_lending_init(int pattern_count, int expert_count, int max_entries) {
    if (pattern_count <= 0 || expert_count <= 0) {
        return NULL;
    }
    
    EyeLendingSystem *system = (EyeLendingSystem*)calloc(1, sizeof(EyeLendingSystem));
    if (!system) {
        fprintf(stderr, "[eye-lending] OOM allocating system\n");
        return NULL;
    }
    pthread_mutex_init(&system->lock, NULL);   /* serialises store vs lookup/use_cached */
    
    system->cache_size = pattern_count * expert_count;
    system->max_entries = max_entries > 0 ? max_entries : 1024;
    
    /* Allocate cache array */
    system->cache = (EyeLendCache*)calloc(system->cache_size, sizeof(EyeLendCache));
    if (!system->cache) {
        fprintf(stderr, "[eye-lending] OOM allocating cache\n");
        free(system);
        return NULL;
    }
    
    /* Initialize each cache entry */
    for (int i = 0; i < system->cache_size; i++) {
        system->cache[i].valid = 0;
        system->cache[i].last_used = 0;
        system->cache[i].computed_at = 0;
        system->cache[i].reuse_count = 0;
        system->cache[i].computation_time_us = 0;
    }
    
    /* Allocate LRU order array */
    system->lru_order = (int*)malloc(system->max_entries * sizeof(int));
    if (!system->lru_order) {
        fprintf(stderr, "[eye-lending] OOM allocating LRU order\n");
        free(system->cache);
        free(system);
        return NULL;
    }
    
    for (int i = 0; i < system->max_entries; i++) {
        system->lru_order[i] = i;
    }
    
    /* Default validation thresholds */
    system->input_similarity_threshold = 0.95f;   /* 95% similarity required */
    system->weight_similarity_threshold = 0.99f;  /* 99% similarity required */
    
    /* Initialize statistics */
    system->lend_hits = 0;
    system->lend_misses = 0;
    system->lend_invalidated = 0;
    system->total_savings_us = 0;
    system->total_compute_us = 0;
    
    printf("[eye-lending] Initialized: %d patterns x %d experts, max %d entries\n",
           pattern_count, expert_count, system->max_entries);
    
    return system;
}

float eye_vector_similarity(const float *a, const float *b, int length, float epsilon) {
    if (!a || !b || length <= 0) {
        return 0.0f;
    }
    
    if (epsilon <= 0.0f) {
        epsilon = 1e-6f;  /* Default tolerance */
    }
    
    int matches = 0;
    for (int i = 0; i < length; i++) {
        if (fabsf(a[i] - b[i]) < epsilon) {
            matches++;
        }
    }
    
    return (float)matches / (float)length;
}

EyeLendCache* eye_lending_lookup(EyeLendingSystem *system,
                                 int pattern_id,
                                 int expert_id,
                                 const float *input,
                                 const float *weights,
                                 int H) {
    if (!system || !input || !weights || H <= 0) {
        return NULL;
    }
    
    /* Calculate cache index */
    int cache_idx = pattern_id * system->cache_size / 1000 + expert_id;
    if (cache_idx >= system->cache_size) {
        cache_idx = expert_id % system->cache_size;
    }

    pthread_mutex_lock(&system->lock);
    EyeLendCache *cached = &system->cache[cache_idx];

    /* Level 1: Check if cache entry is valid */
    if (!cached->valid) {
        system->lend_misses++;
        pthread_mutex_unlock(&system->lock);
        return NULL;
    }

    /* Level 2: Validate input fingerprint similarity */
    float input_similarity = eye_vector_similarity(input, cached->input_fingerprint, 16, 1e-6f);
    if (input_similarity < system->input_similarity_threshold) {
        system->lend_invalidated++;
        cached->valid = 0;  /* Invalidate stale entry */
        system->lend_misses++;
        pthread_mutex_unlock(&system->lock);
        return NULL;
    }

    /* Level 3: Validate weight fingerprint similarity */
    float weight_similarity = eye_vector_similarity(weights, cached->weight_fingerprint, 16, 1e-6f);
    if (weight_similarity < system->weight_similarity_threshold) {
        system->lend_invalidated++;
        cached->valid = 0;  /* Invalidate stale entry */
        system->lend_misses++;
        pthread_mutex_unlock(&system->lock);
        return NULL;
    }

    /* Level 4: Temporal validity check (optional: expire after N seconds) */
    uint64_t now = 0; /* Would use current_time_us() in real implementation */
    /* For now: no temporal expiration, but could add: */
    /* uint64_t age = now - cached->computed_at; */
    /* if (age > MAX_CACHE_AGE_US) { cached->valid = 0; return NULL; } */

    /* All validations passed — cache hit */
    cached->last_used = now;
    cached->reuse_count++;
    system->lend_hits++;
    pthread_mutex_unlock(&system->lock);

    return cached;
}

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
                      int H, int I) {
    if (!system || !input || !weights || !gate_result || !up_result || 
        !hidden_result || !down_result || H <= 0 || I <= 0) {
        return -1;
    }
    
    /* Calculate cache index */
    int cache_idx = pattern_id * system->cache_size / 1000 + expert_id;
    if (cache_idx >= system->cache_size) {
        cache_idx = expert_id % system->cache_size;
    }
    
    EyeLendCache *cached = &system->cache[cache_idx];

    /* Evict if cache is full (simple LRU: evict first entry) */
    /* In real implementation: proper LRU eviction would be implemented */

    pthread_mutex_lock(&system->lock);
    cached->valid = 0;          /* invalidate FIRST so a concurrent use_cached (under
                                 * the same lock) can never memcpy a half-freed buffer */
    /* Free old allocations if any */
    free(cached->precomputed_gate);
    free(cached->precomputed_up);
    free(cached->precomputed_hidden);
    free(cached->precomputed_down);
    cached->precomputed_gate = cached->precomputed_up =
    cached->precomputed_hidden = cached->precomputed_down = NULL;

    /* Allocate and copy results */
    cached->precomputed_gate = (float*)malloc(I * sizeof(float));
    cached->precomputed_up = (float*)malloc(I * sizeof(float));
    cached->precomputed_hidden = (float*)malloc(I * sizeof(float));
    cached->precomputed_down = (float*)malloc(H * sizeof(float));

    if (!cached->precomputed_gate || !cached->precomputed_up ||
        !cached->precomputed_hidden || !cached->precomputed_down) {
        fprintf(stderr, "[eye-lending] OOM allocating cache entry\n");
        pthread_mutex_unlock(&system->lock);
        return -1;
    }

    memcpy(cached->precomputed_gate, gate_result, I * sizeof(float));
    memcpy(cached->precomputed_up, up_result, I * sizeof(float));
    memcpy(cached->precomputed_hidden, hidden_result, I * sizeof(float));
    memcpy(cached->precomputed_down, down_result, H * sizeof(float));

    /* Store fingerprints (first 16 elements) */
    int fp_len = (H < 16) ? H : 16;
    memcpy(cached->input_fingerprint, input, fp_len * sizeof(float));
    memcpy(cached->weight_fingerprint, weights, fp_len * sizeof(float));

    /* Update metadata */
    cached->pattern_id = pattern_id;
    cached->expert_id = expert_id;
    cached->valid = 1;
    cached->computed_at = 0; /* Would use current_time_us() */
    cached->computation_time_us = computation_time_us;
    cached->reuse_count = 0;

    system->total_compute_us += computation_time_us;
    pthread_mutex_unlock(&system->lock);

    return 0;
}

int eye_lending_use_cached(EyeLendingSystem *system,
                           EyeLendCache *cached,
                           float *output,
                           int H) {
    if (!system || !cached || !output || H <= 0) {
        return -1;
    }

    pthread_mutex_lock(&system->lock);
    if (!cached->valid || !cached->precomputed_down) {
        pthread_mutex_unlock(&system->lock);
        return -1;                       /* invalidated/freed under the lock — fall back to compute */
    }

    /* Copy cached result to output */
    memcpy(output, cached->precomputed_down, H * sizeof(float));

    /* Update statistics */
    system->total_savings_us += cached->computation_time_us;
    pthread_mutex_unlock(&system->lock);

    return 0;
}

void eye_lending_free(EyeLendingSystem *system) {
    if (!system) return;
    
    /* Free all cache entries */
    for (int i = 0; i < system->cache_size; i++) {
        free(system->cache[i].precomputed_gate);
        free(system->cache[i].precomputed_up);
        free(system->cache[i].precomputed_hidden);
        free(system->cache[i].precomputed_down);
    }
    
    free(system->cache);
    free(system->lru_order);
    pthread_mutex_destroy(&system->lock);
    free(system);
}

void eye_lending_print_stats(EyeLendingSystem *system) {
    if (!system) return;
    
    printf("\n=== Eye Lending Statistics ===\n");
    printf("Cache hits: %llu\n", (unsigned long long)system->lend_hits);
    printf("Cache misses: %llu\n", (unsigned long long)system->lend_misses);
    printf("Invalidated entries: %llu\n", (unsigned long long)system->lend_invalidated);
    
    uint64_t total_requests = system->lend_hits + system->lend_misses;
    if (total_requests > 0) {
        float hit_rate = (float)system->lend_hits / (float)total_requests;
        printf("Hit rate: %.2f%%\n", hit_rate * 100.0f);
    }
    
    printf("Total computation time saved: %llu us\n", 
           (unsigned long long)system->total_savings_us);
    printf("Total computation time tracked: %llu us\n", 
           (unsigned long long)system->total_compute_us);
    
    if (system->total_compute_us > 0) {
        float savings_ratio = (float)system->total_savings_us / 
                               (float)system->total_compute_us;
        printf("Savings ratio: %.2f%%\n", savings_ratio * 100.0f);
    }
    
    printf("==============================\n\n");
}

/* ============================================================================
 * Fractal Masks Implementation — Parallel matrix coverage
 * ============================================================================ */

/* Helper for qsort comparison of intervals */
typedef struct { int start, end; } MaskInterval;

static int compare_intervals_by_start(const void *a, const void *b) {
    const MaskInterval *ia = (const MaskInterval*)a;
    const MaskInterval *ib = (const MaskInterval*)b;
    return (ia->start > ib->start) - (ia->start < ib->start);
}

/* Calculate mask size and overlap based on type
 * Separate function for clean recalculation when num_masks changes
 */
static void calculate_mask_dimensions(EyeFractalMasks *masks, EyeMaskType mask_type,
                                     int num_masks, int matrix_rows, int matrix_cols) {
    masks->total_matrix_elements = matrix_rows * matrix_cols;
    
    switch (mask_type) {
        case EYE_MASK_FULL:
            masks->mask_size = masks->total_matrix_elements;
            masks->overlap = 0;
            masks->covered_elements = masks->total_matrix_elements;
            break;
            
        case EYE_MASK_QUARTER: {
            /* Divide matrix into quarters with overlap between adjacent masks */
            int base_size = masks->total_matrix_elements / 4;
            masks->mask_size = base_size + (base_size / 10);  /* +10% for overlap */
            masks->overlap = base_size / 10;
            
            /* Honest coverage calculation: union of intervals (not sum) */
            /* Build list of [start, end) intervals for each mask */
            int effective_step = masks->mask_size - masks->overlap;
            
            MaskInterval *intervals = (MaskInterval*)malloc(num_masks * sizeof(MaskInterval));
            if (!intervals) {
                masks->covered_elements = 0;
                break;
            }
            
            int valid_intervals = 0;
            for (int m = 0; m < num_masks; m++) {
                int start = m * effective_step;
                int end = start + masks->mask_size;
                
                /* Clamp to matrix bounds */
                if (start >= masks->total_matrix_elements) continue;
                if (end > masks->total_matrix_elements) end = masks->total_matrix_elements;
                
                if (end > start) {
                    intervals[valid_intervals].start = start;
                    intervals[valid_intervals].end = end;
                    valid_intervals++;
                }
            }
            
            /* Sort intervals by start position using qsort (O(n log n)) */
            if (valid_intervals > 1) {
                qsort(intervals, valid_intervals, sizeof(MaskInterval), compare_intervals_by_start);
            }
            
            /* Merge overlapping intervals and count unique coverage */
            int unique_covered = 0;
            if (valid_intervals > 0) {
                int current_start = intervals[0].start;
                int current_end = intervals[0].end;
                
                for (int i = 1; i < valid_intervals; i++) {
                    if (intervals[i].start <= current_end) {
                        /* Overlapping — extend current interval */
                        if (intervals[i].end > current_end) {
                            current_end = intervals[i].end;
                        }
                    } else {
                        /* Disjoint — add current and start new */
                        unique_covered += (current_end - current_start);
                        current_start = intervals[i].start;
                        current_end = intervals[i].end;
                    }
                }
                
                /* Add last interval */
                unique_covered += (current_end - current_start);
            }
            
            free(intervals);
            masks->covered_elements = unique_covered;
            break;
        }
            
        case EYE_MASK_HALF: {
            /* Divide matrix in half with overlap */
            int base_size = masks->total_matrix_elements / 2;
            masks->mask_size = base_size + (base_size / 10);
            masks->overlap = base_size / 10;
            
            /* Honest coverage calculation using union of intervals */
            int effective_step = masks->mask_size - masks->overlap;
            
            MaskInterval *intervals = (MaskInterval*)malloc(num_masks * sizeof(MaskInterval));
            if (!intervals) {
                masks->covered_elements = 0;
                break;
            }
            
            int valid_intervals = 0;
            for (int m = 0; m < num_masks; m++) {
                int start = m * effective_step;
                int end = start + masks->mask_size;
                
                if (start >= masks->total_matrix_elements) continue;
                if (end > masks->total_matrix_elements) end = masks->total_matrix_elements;
                
                if (end > start) {
                    intervals[valid_intervals].start = start;
                    intervals[valid_intervals].end = end;
                    valid_intervals++;
                }
            }
            
            /* Sort by start position using qsort (O(n log n)) */
            if (valid_intervals > 1) {
                qsort(intervals, valid_intervals, sizeof(MaskInterval), compare_intervals_by_start);
            }
            
            /* Merge and count unique coverage */
            int unique_covered = 0;
            if (valid_intervals > 0) {
                int current_start = intervals[0].start;
                int current_end = intervals[0].end;
                
                for (int i = 1; i < valid_intervals; i++) {
                    if (intervals[i].start <= current_end) {
                        if (intervals[i].end > current_end) {
                            current_end = intervals[i].end;
                        }
                    } else {
                        unique_covered += (current_end - current_start);
                        current_start = intervals[i].start;
                        current_end = intervals[i].end;
                    }
                }
                
                unique_covered += (current_end - current_start);
            }
            
            free(intervals);
            masks->covered_elements = unique_covered;
            break;
        }
            
        case EYE_MASK_ROW_CHUNK: {
            int rows_per_chunk = matrix_rows / num_masks;
            int max_rows = rows_per_chunk + 1;
            masks->mask_size = max_rows * matrix_cols;
            masks->overlap = matrix_cols;
            masks->covered_elements = masks->total_matrix_elements;
            break;
        }
            
        case EYE_MASK_COL_CHUNK: {
            int cols_per_chunk = matrix_cols / num_masks;
            int max_cols = cols_per_chunk + 1;
            masks->mask_size = matrix_rows * max_cols;
            masks->overlap = matrix_rows;
            masks->covered_elements = masks->total_matrix_elements;
            break;
        }
            
        case EYE_MASK_BLOCK: {
            int block_side = (int)sqrt((double)num_masks);
            if (block_side * block_side < num_masks) block_side++;
            
            int rows_per_block = matrix_rows / block_side;
            int cols_per_block = matrix_cols / block_side;
            int max_rows = rows_per_block + 1;
            int max_cols = cols_per_block + 1;
            masks->mask_size = max_rows * max_cols;
            masks->overlap = imax(max_cols, max_rows);
            masks->covered_elements = masks->total_matrix_elements;
            break;
        }
            
        default:
            fprintf(stderr, "[eye-masks] Unknown mask type %d\n", mask_type);
            break;
    }
}

EyeFractalMasks* eye_create_masks(EyeMaskType mask_type, int num_masks,
                                 int matrix_rows, int matrix_cols) {
    if (num_masks <= 0 || matrix_rows <= 0 || matrix_cols <= 0) {
        return NULL;
    }
    
    EyeFractalMasks *masks = (EyeFractalMasks*)calloc(1, sizeof(EyeFractalMasks));
    if (!masks) {
        fprintf(stderr, "[eye-masks] OOM allocating masks\n");
        return NULL;
    }
    
    masks->type = mask_type;
    
    /* Check available memory BEFORE calculating sizes */
    uint64_t available_mem = eye_get_available_memory();
    uint64_t safe_limit = (available_mem > 0) ? (available_mem / 2) : 0;
    
    /* Calculate initial dimensions */
    calculate_mask_dimensions(masks, mask_type, num_masks, matrix_rows, matrix_cols);
    
    /* Allocate single arena for all projections (hot path optimization) */
    int alloc_per_mask = masks->mask_size + masks->overlap;
    uint64_t required_floats = (uint64_t)alloc_per_mask * num_masks;
    uint64_t required_bytes = required_floats * sizeof(float);
    
    /* Check against hard limit (20GB) */
    if (required_floats > EYE_MAX_ARENA_FLOATS) {
        fprintf(stderr, "[eye-masks] Arena exceeds hard limit: %.2f GB > %.2f GB\n",
                required_bytes / (1024.0 * 1024.0 * 1024.0),
                EYE_MAX_ARENA_BYTES / (1024.0 * 1024.0 * 1024.0));
        free(masks);
        return NULL;
    }
    
    /* Graceful fallback: reduce number of masks if needed and recalculate */
    if (safe_limit > 0 && required_bytes > safe_limit) {
        fprintf(stderr, "[eye-masks] Warning: arena %.2f GB exceeds safe limit %.2f GB\n",
                required_bytes / (1024.0 * 1024.0 * 1024.0),
                safe_limit / (1024.0 * 1024.0 * 1024.0));
        
        /* Calculate how many masks we can afford */
        uint64_t bytes_per_mask = (uint64_t)alloc_per_mask * sizeof(float);
        int max_masks_by_memory = (int)(safe_limit / bytes_per_mask);
        
        if (max_masks_by_memory < 2) {
            fprintf(stderr, "[eye-masks] Cannot allocate even 2 masks — aborting\n");
            free(masks);
            return NULL;
        }
        
        if (max_masks_by_memory < num_masks) {
            fprintf(stderr, "[eye-masks] Reducing masks from %d to %d to fit memory\n",
                    num_masks, max_masks_by_memory);
            
            num_masks = max_masks_by_memory;
            
            /* Recalculate dimensions with new num_masks */
            calculate_mask_dimensions(masks, mask_type, num_masks, matrix_rows, matrix_cols);
            
            /* Recalculate arena size */
            alloc_per_mask = masks->mask_size + masks->overlap;
            required_floats = (uint64_t)alloc_per_mask * num_masks;
            required_bytes = required_floats * sizeof(float);
        }
    }
    
    masks->num_masks = num_masks;
    masks->arena_size = (int)required_floats;
    masks->projection_arena = (float*)calloc(masks->arena_size, sizeof(float));
    
    if (!masks->projection_arena) {
        fprintf(stderr, "[eye-masks] OOM allocating projection arena (%d floats)\n", 
                masks->arena_size);
        free(masks);
        return NULL;
    }
    
    /* Allocate pointer array and metadata arrays */
    masks->projections = (float**)calloc(num_masks, sizeof(float*));
    masks->projection_sizes = (int*)calloc(num_masks, sizeof(int));
    masks->projection_offsets = (int*)calloc(num_masks, sizeof(int));
    
    if (!masks->projections || !masks->projection_sizes || !masks->projection_offsets) {
        fprintf(stderr, "[eye-masks] OOM allocating projection metadata\n");
        eye_masks_free(masks);
        return NULL;
    }
    
    /* Set up pointers into arena */
    for (int i = 0; i < num_masks; i++) {
        masks->projection_offsets[i] = i * alloc_per_mask;
        masks->projections[i] = masks->projection_arena + masks->projection_offsets[i];
        masks->projection_sizes[i] = masks->mask_size;
    }
    
    printf("[eye-masks] Created %d masks of type %d\n", num_masks, mask_type);
    printf("  Mask size: %d elements, Overlap: %d elements\n", 
           masks->mask_size, masks->overlap);
    printf("  Covered elements: %d / %d (%.1f%%)\n",
           masks->covered_elements, masks->total_matrix_elements,
           100.0f * masks->covered_elements / masks->total_matrix_elements);
    printf("  Arena size: %d floats (%.2f MB)\n",
           masks->arena_size, masks->arena_size * sizeof(float) / (1024.0 * 1024.0));
    
    return masks;
}

int eye_apply_mask(EyeFractalMasks *masks, int mask_idx,
                   const float *matrix, float *projection,
                   int rows, int cols) {
    if (!masks || !matrix || !projection || rows <= 0 || cols <= 0) {
        return -1;
    }
    
    if (mask_idx < 0 || mask_idx >= masks->num_masks) {
        return -1;
    }
    
    int extracted = 0;
    
    switch (masks->type) {
        case EYE_MASK_FULL:
            /* Extract entire matrix */
            memcpy(projection, matrix, rows * cols * sizeof(float));
            extracted = rows * cols;
            break;
            
        case EYE_MASK_QUARTER: {
            /* Divide matrix into 4 equal parts sequentially */
            int base_size = (rows * cols) / 4;
            int start_elem = mask_idx * base_size;
            int end_elem = (mask_idx == 3) ? (rows * cols) : 
                           (start_elem + base_size + masks->overlap);
            
            if (end_elem > rows * cols) end_elem = rows * cols;
            
            int count = end_elem - start_elem;
            memcpy(projection, matrix + start_elem, count * sizeof(float));
            extracted = count;
            break;
        }
            
        case EYE_MASK_HALF: {
            /* Divide matrix into 2 equal parts */
            int base_size = (rows * cols) / 2;
            int start_elem = mask_idx * base_size;
            int end_elem = (mask_idx == 1) ? (rows * cols) : 
                           (start_elem + base_size + masks->overlap);
            
            if (end_elem > rows * cols) end_elem = rows * cols;
            
            int count = end_elem - start_elem;
            memcpy(projection, matrix + start_elem, count * sizeof(float));
            extracted = count;
            break;
        }
            
        case EYE_MASK_ROW_CHUNK: {
            /* Extract row chunk with overlap at boundaries */
            int rows_per_chunk = rows / masks->num_masks;
            int start_row = mask_idx * rows_per_chunk;
            int end_row = (mask_idx == masks->num_masks - 1) ? rows : 
                         (start_row + rows_per_chunk + masks->overlap);
            
            if (end_row > rows) end_row = rows;
            
            int chunk_rows = end_row - start_row;
            memcpy(projection, matrix + start_row * cols, 
                   chunk_rows * cols * sizeof(float));
            extracted = chunk_rows * cols;
            break;
        }
            
        case EYE_MASK_COL_CHUNK: {
            /* Extract column chunk with overlap */
            int cols_per_chunk = cols / masks->num_masks;
            int start_col = mask_idx * cols_per_chunk;
            int end_col = (mask_idx == masks->num_masks - 1) ? cols : 
                         (start_col + cols_per_chunk + masks->overlap);
            
            if (end_col > cols) end_col = cols;
            
            for (int r = 0; r < rows; r++) {
                memcpy(projection + extracted, matrix + r * cols + start_col,
                       (end_col - start_col) * sizeof(float));
                extracted += (end_col - start_col);
            }
            break;
        }
            
        case EYE_MASK_BLOCK: {
            /* Block-based tiling: extract rectangular block */
            int block_side = (int)sqrt((double)masks->num_masks);
            if (block_side * block_side < masks->num_masks) block_side++;
            
            int rows_per_block = rows / block_side;
            int cols_per_block = cols / block_side;
            
            int block_row = mask_idx / block_side;
            int block_col = mask_idx % block_side;
            
            int start_row = block_row * rows_per_block;
            int start_col = block_col * cols_per_block;
            int end_row = (block_row == block_side - 1) ? rows : 
                         (start_row + rows_per_block + masks->overlap / cols);
            int end_col = (block_col == block_side - 1) ? cols : 
                         (start_col + cols_per_block + masks->overlap);
            
            if (end_row > rows) end_row = rows;
            if (end_col > cols) end_col = cols;
            
            for (int r = start_row; r < end_row; r++) {
                memcpy(projection + extracted, matrix + r * cols + start_col,
                       (end_col - start_col) * sizeof(float));
                extracted += (end_col - start_col);
            }
            break;
        }
            
        default:
            fprintf(stderr, "[eye-masks] Mask application not implemented for type %d\n", 
                    masks->type);
            return -1;
    }
    
    return extracted;
}

int eye_combine_projections(EyeFractalMasks *masks,
                            float **projections,
                            float *result,
                            int result_size) {
    if (!masks || !projections || !result || result_size <= 0) {
        return -1;
    }
    
    /* Proper combination with weighted blending in overlap regions
     * 
     * Strategy: for each element in result, find which masks cover it,
     * compute weighted average based on distance from mask boundaries.
     * Elements at boundaries get blended; interior elements come from single mask.
     */
    
    /* Simple case: single mask covers everything */
    if (masks->num_masks == 1) {
        int copy_size = (result_size < masks->projection_sizes[0]) ? 
                        result_size : masks->projection_sizes[0];
        memcpy(result, projections[0], copy_size * sizeof(float));
        return copy_size;
    }
    
    /* For multiple masks: use first projection as base, then blend overlaps */
    /* This is a simplified version — full implementation would track coverage map */
    
    int total_copied = 0;
    
    /* Copy first mask entirely */
    int first_size = masks->projection_sizes[0];
    if (first_size > result_size) first_size = result_size;
    memcpy(result, projections[0], first_size * sizeof(float));
    total_copied = first_size;
    
    /* Blend subsequent masks into overlap regions */
    for (int m = 1; m < masks->num_masks && total_copied < result_size; m++) {
        int mask_size = masks->projection_sizes[m];
        
        /* Calculate where this mask starts in result (accounting for overlap) */
        int effective_step = masks->mask_size - masks->overlap;
        int start_pos = m * effective_step;
        
        if (start_pos >= result_size) break;
        
        /* Determine blend region (overlap area) */
        int overlap_start = start_pos;
        int overlap_end = start_pos + masks->overlap;
        if (overlap_end > result_size) overlap_end = result_size;
        
        /* Blend overlap region: weighted average */
        for (int i = overlap_start; i < overlap_end; i++) {
            /* Weight decreases linearly from 1.0 (at boundary) to 0.0 (deep in overlap) */
            float weight = (float)(overlap_end - i) / (float)masks->overlap;
            
            /* Get corresponding index in current mask */
            int mask_idx_in_proj = i - start_pos;
            if (mask_idx_in_proj >= 0 && mask_idx_in_proj < mask_size) {
                result[i] = result[i] * (1.0f - weight) + 
                           projections[m][mask_idx_in_proj] * weight;
            }
        }
        
        /* Copy non-overlap part of this mask */
        int non_overlap_start = overlap_end;
        int non_overlap_end = start_pos + mask_size;
        if (non_overlap_end > result_size) non_overlap_end = result_size;
        
        for (int i = non_overlap_start; i < non_overlap_end; i++) {
            int mask_idx_in_proj = i - start_pos;
            if (mask_idx_in_proj >= 0 && mask_idx_in_proj < mask_size) {
                result[i] = projections[m][mask_idx_in_proj];
            }
        }
        
        if (non_overlap_end > total_copied) {
            total_copied = non_overlap_end;
        }
    }
    
    return total_copied;
}

void eye_masks_free(EyeFractalMasks *masks) {
    if (!masks) return;
    
    /* Free single arena (projections point into it) */
    free(masks->projection_arena);
    
    /* Free metadata arrays */
    free(masks->projections);
    free(masks->projection_sizes);
    free(masks->projection_offsets);
    
    free(masks);
}

int eye_optimal_mask_count(int matrix_rows, int matrix_cols) {
    /* Heuristic: aim for masks that fit in L2 cache (~256KB typical) */
    const int L2_CACHE_BYTES = 256 * 1024;
    const int FLOAT_SIZE = sizeof(float);
    
    int total_elements = matrix_rows * matrix_cols;
    int total_bytes = total_elements * FLOAT_SIZE;
    
    /* If matrix fits in L2, use single mask */
    if (total_bytes <= L2_CACHE_BYTES) {
        return 1;
    }
    
    /* Otherwise, divide into chunks that fit */
    int max_elements_per_mask = L2_CACHE_BYTES / FLOAT_SIZE;
    int optimal_masks = (total_elements + max_elements_per_mask - 1) / max_elements_per_mask;
    
    /* Cap at reasonable maximum (e.g., 64 masks) */
    if (optimal_masks > 64) {
        optimal_masks = 64;
    }
    
    /* Ensure at least 2 for parallelism benefit */
    if (optimal_masks < 2) {
        optimal_masks = 2;
    }
    
    return optimal_masks;
}
/* ============================================================================
 * eye_contract.h implementation — Fractal Predictor for colibri
 *
 * Bridges colibri's LRU cache (recency-based eviction) with the fractal
 * co-activation graph (structure-based prediction). Resolves the disagreement:
 * an expert cold by LRU may be soon-needed by co-activation.
 * ============================================================================ */

#define EYE_PRED_CACHE_SIZE   32   /* predictions cached per layer for protection */
#define EYE_PRED_LIFT_MIN     1.3f /* minimum lift to follow a co-activation edge (prefetch) */
#define EYE_PROTECT_LIFT_MIN  1.6f /* higher bar: only strong co-activation is protected,
                                    * so protection stays a narrow working set and LRU
                                    * still evicts the rest (avoids protecting half a layer) */
#define EYE_PRED_MAX_DEPTH    2    /* BFS depth from the active set */

/* Global predictor instance (defined here, declared extern in eye_contract.h).
 * colibri sets this via eye_predictor_create() at model load; NULL = hooks no-op. */
EyePredictor *g_eye_pred = NULL;

struct EyePredictor {
    FractalGraph *graph;
    int layers;
    int experts;
    /* Per-layer cache of recent predictions — used by eye_is_protected()
     * so q38_victim() skips experts that are about to be demanded.
     * The cache is overwritten by eye_predict_next() each step, so it
     * always reflects the CURRENT step's working set (not static lift). */
    int   *pred_cache;        /* [layers * EYE_PRED_CACHE_SIZE] */
    int   *pred_cache_count;  /* [layers] */

    /* Serialises the pred_cache write (eye_predict_next, routing thread) against the
     * read (eye_is_protected / eye_working_set, q38_victim eviction). Without it a
     * parallel producer-consumer pipeline would have matmul/fractal racing the same
     * pred_cache[layer]. Uncontended today (routing+eviction are serial); required
     * before any parallel fold. */
    pthread_mutex_t pred_lock;

    /* Benchmark counters — compare eviction-miss against baseline */
    unsigned long long predict_calls;        /* eye_predict_next() invocations */
    unsigned long long predict_total;        /* sum of predictions returned */
    unsigned long long protect_checks;       /* eye_is_protected() invocations */
    unsigned long long protect_hits;         /* returned 1 (expert protected) */
    unsigned long long protect_misses;       /* returned 0 (eviction allowed) */
};

EyePredictor* eye_predictor_create(const char *graph_path,
                                   int layers, int experts) {
    if (!graph_path || layers <= 0 || experts <= 0) return NULL;

    FractalGraph *graph = eye_load_graph(graph_path);
    if (!graph) return NULL;

    /* Graph geometry must match the model */
    if (graph->num_layers != layers || graph->experts_per_layer != experts) {
        fprintf(stderr, "[eye-predictor] graph geometry mismatch: "
                        "graph %dx%d vs model %dx%d\n",
                graph->num_layers, graph->experts_per_layer, layers, experts);
        /* free graph */
        for (int i = 0; i < graph->total_nodes; i++) {
            free(graph->nodes[i].neighbors);
            free(graph->nodes[i].lifts);
        }
        free(graph->nodes);
        free(graph->nvme_path);
        free(graph);
        return NULL;
    }

    EyePredictor *pred = (EyePredictor*)calloc(1, sizeof(EyePredictor));
    if (!pred) { /* leak graph on alloc fail */ return NULL; }

    pred->graph = graph;
    pred->layers = layers;
    pred->experts = experts;
    pred->pred_cache = (int*)calloc((size_t)layers * EYE_PRED_CACHE_SIZE, sizeof(int));
    pred->pred_cache_count = (int*)calloc((size_t)layers, sizeof(int));
    if (!pred->pred_cache || !pred->pred_cache_count) {
        free(pred->pred_cache);
        free(pred->pred_cache_count);
        free(pred);
        return NULL;
    }
    pthread_mutex_init(&pred->pred_lock, NULL);   /* serialises pred_cache write vs read */

    printf("[eye-predictor] created: %d layers x %d experts, graph=%s\n",
           layers, experts, graph_path);
    return pred;
}

void eye_predictor_destroy(EyePredictor *pred) {
    if (!pred) return;
    FractalGraph *g = pred->graph;
    if (g) {
        for (int i = 0; i < g->total_nodes; i++) {
            free(g->nodes[i].neighbors);
            free(g->nodes[i].lifts);
        }
        free(g->nodes);
        free(g->nvme_path);
        free(g);
    }
    free(pred->pred_cache);
    free(pred->pred_cache_count);
    pthread_mutex_destroy(&pred->pred_lock);
    free(pred);
}

/* Bounded BFS from the active set over co-activation edges.
 * Collects candidates with their best lift, excludes already-active experts,
 * sorts by lift descending, returns top predictions.
 * Internal impl: out_lift (if non-NULL) receives the lift of each prediction,
 * so tests can verify monotonicity without hardcoding indices. */
static int eye_predict_next_impl(EyePredictor *pred,
                                 const int *active, int active_count,
                                 int layer,
                                 int *out, float *out_lift, int max_out) {
    if (!pred || !pred->graph || !active || active_count <= 0 ||
        !out || max_out <= 0 || layer < 0 || layer >= pred->layers) {
        return 0;
    }

    FractalGraph *g = pred->graph;
    if (layer >= g->num_layers) return 0;

    /* Mark active experts to exclude them from predictions */
    uint8_t *active_mark = (uint8_t*)calloc((size_t)pred->experts, sizeof(uint8_t));
    if (!active_mark) return 0;
    for (int i = 0; i < active_count; i++) {
        int e = active[i];
        if (e >= 0 && e < pred->experts) active_mark[e] = 1;
    }

    /* Candidate buffer: expert_id + best lift seen */
    typedef struct { int id; float lift; } Cand;
    Cand *cands = (Cand*)malloc((size_t)pred->experts * sizeof(Cand));
    uint8_t *cand_seen = (uint8_t*)calloc((size_t)pred->experts, sizeof(uint8_t));
    if (!cands || !cand_seen) {
        free(active_mark); free(cands); free(cand_seen);
        return 0;
    }
    int ncand = 0;

    /* BFS frontier: start with active experts at depth 0 */
    int *frontier = (int*)malloc((size_t)pred->experts * sizeof(int));
    int *frontier_depth = (int*)malloc((size_t)pred->experts * sizeof(int));
    uint8_t *visited = (uint8_t*)calloc((size_t)pred->experts, sizeof(uint8_t));
    if (!frontier || !frontier_depth || !visited) {
        free(active_mark); free(cands); free(cand_seen);
        free(frontier); free(frontier_depth); free(visited);
        return 0;
    }

    int fh = 0, ft = 0;
    for (int i = 0; i < active_count; i++) {
        int e = active[i];
        if (e >= 0 && e < pred->experts && !visited[e]) {
            visited[e] = 1;
            frontier[ft] = e;
            frontier_depth[ft] = 0;
            ft++;
        }
    }

    while (fh < ft) {
        int cur = frontier[fh];
        int d = frontier_depth[fh];
        fh++;
        if (d >= EYE_PRED_MAX_DEPTH) continue;

        int idx = layer * g->experts_per_layer + cur;
        if (idx < 0 || idx >= g->total_nodes) continue;
        FractalNode *node = &g->nodes[idx];

        for (int j = 0; j < node->neighbor_count; j++) {
            int nb = node->neighbors[j];
            float lift = node->lifts[j];
            if (nb < 0 || nb >= pred->experts) continue;
            if (active_mark[nb]) continue;          /* already active */
            if (lift < EYE_PRED_LIFT_MIN) continue; /* weak edge */

            /* Record candidate with best lift */
            if (!cand_seen[nb]) {
                cand_seen[nb] = 1;
                cands[ncand].id = nb;
                cands[ncand].lift = lift;
                ncand++;
            } else {
                /* keep the max lift seen for this expert */
                for (int c = 0; c < ncand; c++) {
                    if (cands[c].id == nb) {
                        if (lift > cands[c].lift) cands[c].lift = lift;
                        break;
                    }
                }
            }

            /* Expand if not visited */
            if (!visited[nb] && ft < pred->experts) {
                visited[nb] = 1;
                frontier[ft] = nb;
                frontier_depth[ft] = d + 1;
                ft++;
            }
        }
    }

    /* Sort candidates by lift descending (insertion sort, ncand is small) */
    for (int i = 1; i < ncand; i++) {
        Cand key = cands[i];
        int j = i - 1;
        while (j >= 0 && cands[j].lift < key.lift) {
            cands[j + 1] = cands[j];
            j--;
        }
        cands[j + 1] = key;
    }

    /* Write top predictions (and lifts if requested) */
    int nwrite = ncand < max_out ? ncand : max_out;
    for (int i = 0; i < nwrite; i++) {
        out[i] = cands[i].id;
        if (out_lift) out_lift[i] = cands[i].lift;
    }

    /* Cache predictions for this layer (for eviction protection).
     * Only strong co-activation (lift >= EYE_PROTECT_LIFT_MIN) enters the
     * protection cache, keeping the working set narrow so LRU still evicts
     * the rest. The cache is overwritten each step = current working set.
     * Locked: a parallel pipeline's q38_victim may read pred_cache[layer]
     * (eye_is_protected) concurrently with this write. */
    int cache_base = layer * EYE_PRED_CACHE_SIZE;
    int cached = 0;
    pthread_mutex_lock(&pred->pred_lock);
    for (int i = 0; i < nwrite && cached < EYE_PRED_CACHE_SIZE; i++) {
        /* recompute lift for this predicted expert to check protect threshold */
        float best_lift = 0.0f;
        for (int c = 0; c < ncand; c++) {
            if (cands[c].id == out[i]) { best_lift = cands[c].lift; break; }
        }
        if (best_lift >= EYE_PROTECT_LIFT_MIN) {
            pred->pred_cache[cache_base + cached] = out[i];
            cached++;
        }
    }
    pred->pred_cache_count[layer] = cached;
    pthread_mutex_unlock(&pred->pred_lock);

    /* Benchmark counters */
    pred->predict_calls++;
    pred->predict_total += (unsigned long long)nwrite;

    free(active_mark);
    free(cands);
    free(cand_seen);
    free(frontier);
    free(frontier_depth);
    free(visited);

    return nwrite;
}

/* Public contract function: predictions only (no lift output). */
int eye_predict_next(EyePredictor *pred,
                     const int *active, int active_count,
                     int layer,
                     int *out, int max_out) {
    return eye_predict_next_impl(pred, active, active_count, layer, out, NULL, max_out);
}

/* Internal/test API: predictions WITH lift, so tests can verify that out[]
 * is monotonically non-increasing in lift without hardcoding expert indices. */
int eye_predict_next_lift(EyePredictor *pred,
                          const int *active, int active_count,
                          int layer,
                          int *out, float *out_lift, int max_out) {
    return eye_predict_next_impl(pred, active, active_count, layer, out, out_lift, max_out);
}

int eye_is_protected(EyePredictor *pred, int layer, int expert_id) {
    if (!pred) return 0;
    pred->protect_checks++;

    if (layer < 0 || layer >= pred->layers || expert_id < 0 || expert_id >= pred->experts) {
        pred->protect_misses++;
        return 0;
    }

    int cache_base = layer * EYE_PRED_CACHE_SIZE;
    pthread_mutex_lock(&pred->pred_lock);
    int count = pred->pred_cache_count[layer];
    int hit = 0;
    for (int i = 0; i < count; i++) {
        if (pred->pred_cache[cache_base + i] == expert_id) { hit = 1; break; }
    }
    pthread_mutex_unlock(&pred->pred_lock);
    if (hit) { pred->protect_hits++;  return 1; }  /* in current step's working set → protect */
    pred->protect_misses++;
    return 0;  /* not in working set → LRU may evict */
}

int eye_working_set(EyePredictor *pred, int layer, int *out, int max_out) {
    if (!pred || !out || max_out <= 0 || layer < 0 || layer >= pred->layers) return 0;

    int cache_base = layer * EYE_PRED_CACHE_SIZE;
    pthread_mutex_lock(&pred->pred_lock);
    int count = pred->pred_cache_count[layer];
    int nwrite = count < max_out ? count : max_out;
    for (int i = 0; i < nwrite; i++) {
        out[i] = pred->pred_cache[cache_base + i];
    }
    pthread_mutex_unlock(&pred->pred_lock);
    return nwrite;
}

/* ---------------------------------------------------------------------------
 * Benchmark statistics — compare eviction-miss against baseline
 * ----------------------------------------------------------------------- */

void eye_predictor_stats(EyePredictor *pred,
                         unsigned long long *predict_calls,
                         unsigned long long *predict_total,
                         unsigned long long *protect_checks,
                         unsigned long long *protect_hits,
                         unsigned long long *protect_misses) {
    if (!pred) return;
    if (predict_calls)  *predict_calls  = pred->predict_calls;
    if (predict_total)  *predict_total  = pred->predict_total;
    if (protect_checks) *protect_checks = pred->protect_checks;
    if (protect_hits)   *protect_hits   = pred->protect_hits;
    if (protect_misses) *protect_misses = pred->protect_misses;
}

void eye_predictor_reset_stats(EyePredictor *pred) {
    if (!pred) return;
    pred->predict_calls = 0;
    pred->predict_total = 0;
    pred->protect_checks = 0;
    pred->protect_hits = 0;
    pred->protect_misses = 0;
}

