#!/usr/bin/env python3
"""
build_fractal_graph.py — ROUTE_TRACE → eye fractal graph (within-layer co-activation)

Parses colibri ROUTE_TRACE dumps ("<call> <row> <layer> <id>:<gate> ...") and builds
a within-layer co-activation graph in eye_load_graph binary format.

Co-activation semantics: each trace line is one (token, layer) with its top-K experts.
Experts on the same line fired together for that token → they co-activate. We count
pair occurrences per layer, compute lift = P(i,j)/(P(i)*P(j)), and keep top neighbors
by lift above a threshold.

Output: eye binary format (header + per-node expert_id/layer/neighbor_count/heat/
specialization/neighbors[]/lifts[]), node index = layer*experts + expert_id.

Usage: python3 build_fractal_graph.py <trace.txt> <out.bin> [num_layers] [experts] [lift_min] [max_neighbors]
"""
import sys
import struct
from collections import defaultdict

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    trace_path = sys.argv[1]
    out_path = sys.argv[2]
    num_layers = int(sys.argv[3]) if len(sys.argv) > 3 else 41   # 0..40 (40 main + MTP)
    experts = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    lift_min = float(sys.argv[5]) if len(sys.argv) > 5 else 1.3
    max_neighbors = int(sys.argv[6]) if len(sys.argv) > 6 else 8

    # co_count[layer][i][j] = times experts i,j on the same (token,layer) line
    # count[layer][i] = times expert i appeared
    # rows[layer] = number of lines (tokens) observed for that layer
    co_count = [defaultdict(lambda: defaultdict(int)) for _ in range(num_layers)]
    count = [defaultdict(int) for _ in range(num_layers)]
    rows = [0] * num_layers

    n_lines = 0
    n_skip = 0
    with open(trace_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                n_skip += 1
                continue
            # parts: [call, row, layer, id:gate, id:gate, ...]
            try:
                layer = int(parts[2])
            except ValueError:
                n_skip += 1
                continue
            if layer < 0 or layer >= num_layers:
                n_skip += 1
                continue

            # extract expert ids (field id:gate → id)
            ids = []
            for tok in parts[3:]:
                if ':' in tok:
                    try:
                        eid = int(tok.split(':', 1)[0])
                        if 0 <= eid < experts:
                            ids.append(eid)
                    except ValueError:
                        continue
            if not ids:
                n_skip += 1
                continue

            rows[layer] += 1
            # count individual appearances
            for e in ids:
                count[layer][e] += 1
            # count pairwise co-activation (within same token+layer)
            n = len(ids)
            for a in range(n):
                for b in range(a + 1, n):
                    i, j = ids[a], ids[b]
                    co_count[layer][i][j] += 1
                    co_count[layer][j][i] += 1
            n_lines += 1

    print(f"parsed {n_lines} lines ({n_skip} skipped), layers={num_layers}, experts={experts}")

    # Build per-expert neighbor lists (top max_neighbors by lift >= lift_min)
    # lift(i,j) = co_count[i][j] * rows / (count[i] * count[j])
    nodes = []  # list of (expert_id, layer, neighbors[], lifts[], heat, specialization)
    for L in range(num_layers):
        N = rows[L]
        if N == 0:
            # no data for this layer — emit empty nodes
            for e in range(experts):
                nodes.append((e, L, [], [], 0.0, 0.0))
            continue
        for e in range(experts):
            ce = count[L].get(e, 0)
            if ce == 0:
                nodes.append((e, L, [], [], 0.0, 0.0))
                continue
            heat = ce / N  # selection frequency
            # gather candidate neighbors with lift >= lift_min
            cands = []
            co_l = co_count[L].get(e, {})
            for j, cij in co_l.items():
                cj = count[L].get(j, 0)
                if cj == 0:
                    continue
                lift = cij * N / (ce * cj)
                if lift >= lift_min:
                    cands.append((j, lift))
            # sort by lift descending, take top max_neighbors
            cands.sort(key=lambda x: -x[1])
            neigh = [c[0] for c in cands[:max_neighbors]]
            lifts = [c[1] for c in cands[:max_neighbors]]
            # specialization placeholder (entropy needs topic labels; 0 for now)
            nodes.append((e, L, neigh, lifts, heat, 0.0))

    # Write eye binary format (little-endian to match x86-64 C fread/fwrite)
    with open(out_path, 'wb') as f:
        # header: int num_layers, int experts, float lift_threshold, int max_neighbors
        f.write(struct.pack('<iifi', num_layers, experts, lift_min, max_neighbors))
        # nodes in index order: layer*experts + expert_id
        # (nodes list is already built layer-major, expert-minor)
        for (eid, L, neigh, lifts, heat, spec) in nodes:
            f.write(struct.pack('<iiiff', eid, L, len(neigh), heat, spec))
            # eye_save_graph writes ALL neighbor ids first, THEN all lifts (separate arrays)
            for j in neigh:
                f.write(struct.pack('<i', j))
            for lf in lifts:
                f.write(struct.pack('<f', lf))

    # stats
    total_neigh = sum(len(n[2]) for n in nodes)
    nodes_with_neigh = sum(1 for n in nodes if n[2])
    avg_neigh = total_neigh / nodes_with_neigh if nodes_with_neigh else 0
    print(f"wrote {out_path}: {len(nodes)} nodes, {nodes_with_neigh} with neighbors, "
          f"avg {avg_neigh:.1f} neighbors/node")
    print(f"graph size: {num_layers}x{experts}, lift_min={lift_min}, max_neighbors={max_neighbors}")

if __name__ == '__main__':
    main()