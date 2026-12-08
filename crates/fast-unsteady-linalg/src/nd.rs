//! Pure-Rust Multilevel Nested Dissection (ND) fill-reducing ordering for symmetric sparse graphs.
//!
//! Uses heavy-edge multilevel coarsening, pseudo-peripheral BFS level-set bisection,
//! Fiduccia–Mattheyses (FM) vertex-separator uncoarsening refinement, and exact 64-bit bitmask
//! Minimum Degree on leaf subgraphs (`|V| <= 64`). Achieves $O(N \log N)$ Cholesky fill-in and
//! $O(N^{1.5})$ flops on 2D planar hydraulic meshes, eliminating AMD's $O(N^{1.65})$ blowup.

use crate::CsrPattern;

/// Subgraphs at or below this size are ordered directly by exact bitmask Minimum Degree.
const LEAF_SIZE: usize = 64;
/// Subgraphs above this size use multilevel heavy-edge coarsening before bisection.
const MULTILEVEL_THRESHOLD: usize = 160;
/// Stop coarsening once the coarse graph reaches this vertex count.
const COARSE_TARGET: usize = 96;
/// Maximum allowed partition weight fraction during vertex-separator refinement.
const BALANCE_FACTOR: f64 = 0.54;
/// Maximum allowed partition weight fraction during coarse 2-way edge-cut refinement.
const EDGE_BALANCE_FACTOR: f64 = 0.55;
/// Maximum pseudo-peripheral BFS iterations on a base graph.
const MAX_PERIPHERAL_ITERS: usize = 4;
/// Maximum 2-way edge-cut FM passes on a coarse graph.
const MAX_EDGE_FM_PASSES: usize = 4;
/// Maximum consecutive non-improving moves in coarse edge-cut FM.
const MAX_EDGE_FM_NON_IMPROVING: usize = 24;
/// Maximum vertex-separator FM refinement passes per level.
const MAX_FM_PASSES: usize = 3;
/// Maximum consecutive non-improving moves allowed in a vertex-separator FM pass.
const MAX_FM_NON_IMPROVING: usize = 16;

const SIDE_A: u8 = 0;
const SIDE_B: u8 = 1;
const SIDE_S: u8 = 2;

/// Undirected adjacency graph in compact CSR form (no self-loops) with optional vertex weights.
struct AdjGraph {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
    /// Edge weights (only populated on coarsened graphs; empty implies unit edge weights).
    edge_weights: Vec<u32>,
    /// Vertex weights (empty implies unit vertex weights).
    vertex_weights: Vec<u32>,
}

impl AdjGraph {
    fn from_upper_csr(pattern: &CsrPattern) -> Self {
        let n = pattern.n;
        let mut deg = vec![0u32; n];
        for row in 0..n {
            for &col in &pattern.col_idx[pattern.row_ptr[row]..pattern.row_ptr[row + 1]] {
                if col > row {
                    deg[row] += 1;
                    deg[col] += 1;
                }
            }
        }
        let mut offsets = Vec::with_capacity(n + 1);
        let mut sum = 0u32;
        offsets.push(0);
        for &d in &deg {
            sum += d;
            offsets.push(sum);
        }
        let mut neighbors = vec![0u32; sum as usize];
        let mut cursor = offsets[..n].to_vec();
        for row in 0..n {
            for &col in &pattern.col_idx[pattern.row_ptr[row]..pattern.row_ptr[row + 1]] {
                if col > row {
                    let u = row as u32;
                    let v = col as u32;
                    neighbors[cursor[row] as usize] = v;
                    cursor[row] += 1;
                    neighbors[cursor[col] as usize] = u;
                    cursor[col] += 1;
                }
            }
        }
        Self {
            offsets,
            neighbors,
            edge_weights: Vec::new(),
            vertex_weights: Vec::new(),
        }
    }

    #[inline]
    fn num_vertices(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn adj(&self, u: usize) -> &[u32] {
        &self.neighbors[self.offsets[u] as usize..self.offsets[u + 1] as usize]
    }

    #[inline]
    fn adj_weights(&self, u: usize) -> &[u32] {
        &self.edge_weights[self.offsets[u] as usize..self.offsets[u + 1] as usize]
    }

    #[inline]
    fn weight(&self, u: usize) -> u32 {
        self.vertex_weights.get(u).copied().unwrap_or(1)
    }
}

/// Reusable scratch arrays shared across the top-level recursion tree.
struct Workspace {
    sub_stamp: Vec<u32>,
    sub_gen: u32,
    vis_stamp: Vec<u32>,
    vis_gen: u32,
    queue: Vec<u32>,
    local_id: Vec<u32>,
}

impl Workspace {
    fn new(n: usize) -> Self {
        Self {
            sub_stamp: vec![0; n],
            sub_gen: 0,
            vis_stamp: vec![0; n],
            vis_gen: 0,
            queue: Vec::with_capacity(n.min(4096)),
            local_id: vec![0; n],
        }
    }

    fn next_sub(&mut self) -> u32 {
        self.sub_gen = self.sub_gen.wrapping_add(1);
        if self.sub_gen == 0 {
            self.sub_stamp.fill(0);
            self.sub_gen = 1;
        }
        self.sub_gen
    }

    fn next_vis(&mut self) -> u32 {
        self.vis_gen = self.vis_gen.wrapping_add(1);
        if self.vis_gen == 0 {
            self.vis_stamp.fill(0);
            self.vis_gen = 1;
        }
        self.vis_gen
    }
}

/// Compute a Nested Dissection fill-reducing permutation `(perm_fwd, perm_inv)` for a symmetric
/// matrix stored as an upper-triangular [`CsrPattern`].
///
/// Follows `faer`'s permutation convention:
/// - `perm_fwd[new_rank] = old_vertex` (elimination order: leaves first, separators last),
/// - `perm_inv[old_vertex] = new_rank` (`perm_inv[perm_fwd[i]] == i`).
pub fn nested_dissection(pattern: &CsrPattern) -> (Vec<usize>, Vec<usize>) {
    let n = pattern.n;
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let graph = AdjGraph::from_upper_csr(pattern);
    let mut ws = Workspace::new(n);
    let mut perm_fwd = vec![0usize; n];
    let verts: Vec<u32> = (0..n as u32).collect();
    order_subgraph(&graph, &verts, &mut perm_fwd, &mut ws);

    let mut perm_inv = vec![0usize; n];
    for (new_idx, &old_idx) in perm_fwd.iter().enumerate() {
        perm_inv[old_idx] = new_idx;
    }
    (perm_fwd, perm_inv)
}

/// Same as [`nested_dissection`], narrowed to `u32` indices for `faer`'s direct `u32` path.
pub fn nested_dissection_u32(pattern: &CsrPattern) -> Option<(Vec<u32>, Vec<u32>)> {
    if pattern.n > i32::MAX as usize {
        return None;
    }
    let (fwd, inv) = nested_dissection(pattern);
    Some((
        fwd.into_iter().map(|v| v as u32).collect(),
        inv.into_iter().map(|v| v as u32).collect(),
    ))
}

fn order_subgraph(graph: &AdjGraph, verts: &[u32], out: &mut [usize], ws: &mut Workspace) {
    let m = verts.len();
    debug_assert_eq!(m, out.len());
    if m == 0 {
        return;
    }
    if m <= LEAF_SIZE {
        order_leaf_mmd(graph, verts, out, ws);
        return;
    }

    // Mark active subgraph vertices.
    let sub = ws.next_sub();
    for &v in verts {
        ws.sub_stamp[v as usize] = sub;
    }

    // Split disconnected components first (zero separator).
    let vis = ws.next_vis();
    let mut components: Vec<Vec<u32>> = Vec::new();
    for &start in verts {
        if ws.vis_stamp[start as usize] == vis {
            continue;
        }
        ws.queue.clear();
        ws.vis_stamp[start as usize] = vis;
        ws.queue.push(start);
        let mut head = 0;
        while head < ws.queue.len() {
            let u = ws.queue[head] as usize;
            head += 1;
            for &w in graph.adj(u) {
                let wi = w as usize;
                if ws.sub_stamp[wi] == sub && ws.vis_stamp[wi] != vis {
                    ws.vis_stamp[wi] = vis;
                    ws.queue.push(w);
                }
            }
        }
        if ws.queue.len() == m {
            break;
        }
        components.push(ws.queue.clone());
    }

    if !components.is_empty() {
        let mut offset = 0;
        for comp in components {
            let len = comp.len();
            order_subgraph(graph, &comp, &mut out[offset..offset + len], ws);
            offset += len;
        }
        debug_assert_eq!(offset, m);
        return;
    }

    // Build compact induced subgraph for clean cache-local multilevel bisection.
    for (local, &v) in verts.iter().enumerate() {
        ws.local_id[v as usize] = local as u32;
    }
    let induced = build_induced_subgraph(graph, verts, sub, &ws.local_id);
    let side = bisect_induced(&induced);

    let mut part_a = Vec::new();
    let mut part_b = Vec::new();
    let mut part_s = Vec::new();
    for (local, &v) in verts.iter().enumerate() {
        match side[local] {
            SIDE_A => part_a.push(v),
            SIDE_B => part_b.push(v),
            _ => part_s.push(v),
        }
    }

    if part_a.is_empty() || part_b.is_empty() {
        order_leaf_mmd_general(graph, verts, out, ws);
        return;
    }

    let na = part_a.len();
    let nb = part_b.len();
    debug_assert_eq!(na + nb + part_s.len(), m);

    order_subgraph(graph, &part_a, &mut out[..na], ws);
    order_subgraph(graph, &part_b, &mut out[na..na + nb], ws);
    // Order separator vertices in BFS order along the separator for supernode locality.
    order_separator_bfs(graph, &part_s, &mut out[na + nb..], ws);
}

/// Exact 64-bit bitmask Halo-Aware Minimum Degree (with fill-in clique updates and external
/// ancestor-separator degree penalties) for `m <= 64`.
fn order_leaf_mmd(graph: &AdjGraph, verts: &[u32], out: &mut [usize], ws: &mut Workspace) {
    let m = verts.len();
    debug_assert!(m <= 64);
    if m <= 2 {
        for (slot, &v) in out.iter_mut().zip(verts) {
            *slot = v as usize;
        }
        return;
    }
    let sub = ws.next_sub();
    for (i, &v) in verts.iter().enumerate() {
        ws.sub_stamp[v as usize] = sub;
        ws.local_id[v as usize] = i as u32;
    }
    let mut adj = [0u64; 64];
    let mut ext_deg = [0u32; 64];
    for (i, &v) in verts.iter().enumerate() {
        let mut mask = 0u64;
        let mut ext = 0u32;
        for &w in graph.adj(v as usize) {
            let wi = w as usize;
            if ws.sub_stamp[wi] == sub {
                let j = ws.local_id[wi] as usize;
                if j != i {
                    mask |= 1u64 << j;
                }
            } else {
                // External neighbor belongs to an ancestor separator eliminated later:
                // penalize early elimination of separator-adjacent boundary vertices.
                ext += 1;
            }
        }
        adj[i] = mask;
        ext_deg[i] = ext;
    }

    let mut remaining: u64 = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
    for slot in out.iter_mut() {
        let mut best = 0usize;
        let mut best_deg = u32::MAX;
        let mut scan = remaining;
        while scan != 0 {
            let i = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let deg = (adj[i] & remaining).count_ones() + ext_deg[i];
            if deg < best_deg {
                best_deg = deg;
                best = i;
                if deg == 0 {
                    break;
                }
            }
        }
        *slot = verts[best] as usize;
        remaining &= !(1u64 << best);
        // Connect all active neighbors of `best` into a clique (exact Cholesky fill-in).
        let nbrs = adj[best] & remaining;
        let mut it = nbrs;
        while it != 0 {
            let u = it.trailing_zeros() as usize;
            it &= it - 1;
            adj[u] = (adj[u] | nbrs) & !(1u64 << u);
        }
    }
}

/// Fallback greedy ordering if a subgraph larger than `LEAF_SIZE` cannot be split (e.g. clique).
fn order_leaf_mmd_general(graph: &AdjGraph, verts: &[u32], out: &mut [usize], ws: &mut Workspace) {
    order_separator_bfs(graph, verts, out, ws);
}

/// Order separator vertices along connected BFS chains so adjacent separator columns group into
/// dense supernodes.
fn order_separator_bfs(graph: &AdjGraph, sep: &[u32], out: &mut [usize], ws: &mut Workspace) {
    if sep.len() <= 2 {
        for (slot, &v) in out.iter_mut().zip(sep) {
            *slot = v as usize;
        }
        return;
    }
    let sub = ws.next_sub();
    for &v in sep {
        ws.sub_stamp[v as usize] = sub;
    }
    let vis = ws.next_vis();
    let mut pos = 0usize;
    for &start in sep {
        if ws.vis_stamp[start as usize] == vis {
            continue;
        }
        // Start from a low-degree endpoint inside the separator component.
        ws.queue.clear();
        ws.vis_stamp[start as usize] = vis;
        ws.queue.push(start);
        let mut head = 0;
        while head < ws.queue.len() {
            let u = ws.queue[head] as usize;
            head += 1;
            out[pos] = u;
            pos += 1;
            for &w in graph.adj(u) {
                let wi = w as usize;
                if ws.sub_stamp[wi] == sub && ws.vis_stamp[wi] != vis {
                    ws.vis_stamp[wi] = vis;
                    ws.queue.push(w);
                }
            }
        }
    }
    debug_assert_eq!(pos, sep.len());
}

fn build_induced_subgraph(graph: &AdjGraph, verts: &[u32], sub: u32, local_id: &[u32]) -> AdjGraph {
    let m = verts.len();
    let mut offsets = Vec::with_capacity(m + 1);
    offsets.push(0u32);
    let mut neighbors = Vec::with_capacity(m * 4);
    for &v in verts {
        for &w in graph.adj(v as usize) {
            let wi = w as usize;
            if ws_in_sub(wi, sub, local_id, verts) {
                neighbors.push(local_id[wi]);
            }
        }
        offsets.push(neighbors.len() as u32);
    }
    AdjGraph {
        offsets,
        neighbors,
        edge_weights: Vec::new(),
        vertex_weights: Vec::new(),
    }
}

#[inline]
fn ws_in_sub(wi: usize, _sub: u32, local_id: &[u32], verts: &[u32]) -> bool {
    let lid = local_id[wi] as usize;
    lid < verts.len() && verts[lid] as usize == wi
}

/// Multilevel bisection of a compact induced graph `0..m`:
/// coarsen via heavy-edge matching -> multi-trial coarse vertex separator -> FM uncoarsening.
fn bisect_induced(graph: &AdjGraph) -> Vec<u8> {
    let m = graph.num_vertices();
    if m <= MULTILEVEL_THRESHOLD {
        return bisect_base(graph);
    }

    // Coarsening stack: `(coarser_graph, fine_to_coarse_map)`.
    let mut levels: Vec<(AdjGraph, Vec<u32>)> = Vec::new();
    let mut current: &AdjGraph = graph;
    while current.num_vertices() > COARSE_TARGET {
        let (coarse, map) = coarsen_heavy_edge(current);
        if coarse.num_vertices() * 10 >= current.num_vertices() * 9 {
            // Coarsening stalled (e.g. star graph).
            break;
        }
        levels.push((coarse, map));
        current = &levels.last().unwrap().0;
    }

    // Bisect the coarsest graph using multi-trial BFS + FM.
    let mut side = bisect_base(current);

    // Uncoarsen back up through each level, refining the vertex separator with weighted FM.
    for level_idx in (0..levels.len()).rev() {
        let fine: &AdjGraph = if level_idx == 0 {
            graph
        } else {
            &levels[level_idx - 1].0
        };
        let map = &levels[level_idx].1;
        let mut fine_side = vec![0u8; fine.num_vertices()];
        for (u, &coarse_u) in map.iter().enumerate() {
            fine_side[u] = side[coarse_u as usize];
        }
        fm_refine_weighted(fine, &mut fine_side);
        side = fine_side;
    }
    side
}

/// One level of Heavy-Edge Matching (HEM) coarsening.
fn coarsen_heavy_edge(graph: &AdjGraph) -> (AdjGraph, Vec<u32>) {
    let n = graph.num_vertices();
    let has_ew = !graph.edge_weights.is_empty();
    let mut map = vec![u32::MAX; n];
    let mut coarse_weights = Vec::with_capacity(n / 2 + 1);
    let mut coarse_members: Vec<(u32, u32)> = Vec::with_capacity(n / 2 + 1);

    // Deterministic pseudo-random stride order (coprime to n) avoids directional matching bias.
    let stride = coprime_stride(n);
    let mut u = 0usize;
    for _ in 0..n {
        if map[u] == u32::MAX {
            let nbrs = graph.adj(u);
            let mut best_v = u32::MAX;
            let mut best_score = 0u64;
            if has_ew {
                let wts = graph.adj_weights(u);
                for (&v, &ew) in nbrs.iter().zip(wts) {
                    if map[v as usize] == u32::MAX {
                        // Favor heavy edges and lighter partner weights for balanced coarsening.
                        let score =
                            (u64::from(ew) << 16) / u64::from(graph.weight(v as usize)).max(1);
                        if score >= best_score {
                            best_score = score;
                            best_v = v;
                        }
                    }
                }
            } else {
                for &v in nbrs {
                    if map[v as usize] == u32::MAX {
                        // Prefer lower-degree unmatched neighbor to keep planar structure regular.
                        let deg = graph.adj(v as usize).len() as u64;
                        let score = u64::MAX - deg;
                        if best_v == u32::MAX || score > best_score {
                            best_score = score;
                            best_v = v;
                        }
                    }
                }
            }
            let cid = coarse_weights.len() as u32;
            map[u] = cid;
            if best_v != u32::MAX {
                map[best_v as usize] = cid;
                coarse_weights.push(graph.weight(u) + graph.weight(best_v as usize));
                coarse_members.push((u as u32, best_v));
            } else {
                coarse_weights.push(graph.weight(u));
                coarse_members.push((u as u32, u32::MAX));
            }
        }
        u += stride;
        if u >= n {
            u -= n;
        }
    }

    let cn = coarse_weights.len();
    let mut offsets = Vec::with_capacity(cn + 1);
    offsets.push(0u32);
    let mut neighbors = Vec::with_capacity(graph.neighbors.len() / 2 + cn);
    let mut edge_weights = Vec::with_capacity(neighbors.capacity());
    // Marker array for O(deg) deduplication + edge weight summing per coarse vertex.
    let mut seen_stamp = vec![0u32; cn];
    let mut slot_pos = vec![0usize; cn];
    let mut stamp = 0u32;

    for (cid, &(a, b)) in coarse_members.iter().enumerate() {
        stamp += 1;
        let start = neighbors.len();
        for member in [a, b] {
            if member == u32::MAX {
                continue;
            }
            let mi = member as usize;
            let nbrs = graph.adj(mi);
            if has_ew {
                let wts = graph.adj_weights(mi);
                for (&v, &ew) in nbrs.iter().zip(wts) {
                    let target = map[v as usize] as usize;
                    if target == cid {
                        continue;
                    }
                    if seen_stamp[target] != stamp {
                        seen_stamp[target] = stamp;
                        slot_pos[target] = neighbors.len();
                        neighbors.push(target as u32);
                        edge_weights.push(ew);
                    } else {
                        edge_weights[slot_pos[target]] =
                            edge_weights[slot_pos[target]].saturating_add(ew);
                    }
                }
            } else {
                for &v in nbrs {
                    let target = map[v as usize] as usize;
                    if target == cid {
                        continue;
                    }
                    if seen_stamp[target] != stamp {
                        seen_stamp[target] = stamp;
                        slot_pos[target] = neighbors.len();
                        neighbors.push(target as u32);
                        edge_weights.push(1);
                    } else {
                        edge_weights[slot_pos[target]] =
                            edge_weights[slot_pos[target]].saturating_add(1);
                    }
                }
            }
        }
        debug_assert!(neighbors.len() >= start);
        offsets.push(neighbors.len() as u32);
    }

    (
        AdjGraph {
            offsets,
            neighbors,
            edge_weights,
            vertex_weights: coarse_weights,
        },
        map,
    )
}

fn coprime_stride(n: usize) -> usize {
    if n <= 2 {
        return 1;
    }
    let mut s = ((n as f64) * 0.618_033_988_75) as usize | 1;
    if s >= n {
        s = n - 1;
    }
    while gcd(s, n) != 1 {
        s = if s + 1 < n { s + 1 } else { 1 };
    }
    s
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Multi-trial base bisection on a small/coarse graph `0..m`:
/// grows balanced bipartitions via Greedy Graph Growing Partitioning (GGGP) from diverse seeds,
/// refines each edge cut with 2-way edge-cut FM, extracts a minimal vertex separator, polishes
/// with weighted vertex-separator FM, and keeps the minimum-weight balanced separator.
fn bisect_base(graph: &AdjGraph) -> Vec<u8> {
    let m = graph.num_vertices();
    let total_w: u64 = (0..m).map(|u| u64::from(graph.weight(u))).sum();

    // Find a pseudo-peripheral vertex and its BFS tree for diverse trial seeds.
    let mut min_v = 0u32;
    let mut min_deg = usize::MAX;
    for u in 0..m {
        let d = graph.adj(u).len();
        if d < min_deg {
            min_deg = d;
            min_v = u as u32;
            if d <= 2 {
                break;
            }
        }
    }

    let mut queue = Vec::with_capacity(m);
    let mut dist = vec![u32::MAX; m];
    let mut root = min_v;
    let mut best_depth = 0u32;
    for _ in 0..MAX_PERIPHERAL_ITERS {
        let depth = bfs_compact(graph, root, &mut dist, &mut queue);
        if depth <= best_depth && best_depth > 0 {
            break;
        }
        best_depth = depth;
        let mut next = root;
        let mut next_deg = usize::MAX;
        for &v in queue.iter().rev() {
            if dist[v as usize] < depth {
                break;
            }
            let d = graph.adj(v as usize).len();
            if d < next_deg {
                next_deg = d;
                next = v;
                if d <= 2 {
                    break;
                }
            }
        }
        if next == root {
            break;
        }
        root = next;
    }

    // Collect up to 5 diverse seeds: diameter endpoints, mid-layer endpoints, and a low-degree
    // quarter-layer boundary vertex (which seeds axis-aligned sweeps on rectangular grids).
    let mut trials = Vec::with_capacity(5);
    trials.push(root);
    if let Some(&far) = queue.last()
        && far != root
    {
        trials.push(far);
    }
    if queue.len() >= 4 {
        let mid_dist = dist[queue[queue.len() / 2] as usize];
        let mut mid_first = None;
        let mut mid_last = None;
        for &v in &queue {
            if dist[v as usize] == mid_dist {
                if mid_first.is_none() {
                    mid_first = Some(v);
                }
                mid_last = Some(v);
            }
        }
        for cand in [mid_first, mid_last].into_iter().flatten() {
            if !trials.contains(&cand) {
                trials.push(cand);
            }
        }
        // Quarter-distance low-degree vertex (typically a side midpoint rather than a corner).
        let q_dist = (best_depth / 4).max(1);
        let mut q_best = None;
        let mut q_deg = usize::MAX;
        for &v in &queue {
            if dist[v as usize] == q_dist {
                let d = graph.adj(v as usize).len();
                if d < q_deg {
                    q_deg = d;
                    q_best = Some(v);
                }
            }
        }
        if let Some(cand) = q_best
            && !trials.contains(&cand)
        {
            trials.push(cand);
        }
    }

    let mut best_side = vec![SIDE_A; m];
    let mut best_sep_w = u64::MAX;
    let mut best_imb = u64::MAX;

    for start in trials {
        // Step 1: Greedy Graph Growing Partitioning (GGGP) for an edge-cut bipartition (A, B).
        let mut side = gggp_bipartition(graph, start, total_w);

        // Step 2: 2-way edge-cut FM refinement to snap diagonal/crooked cuts into straight ones.
        fm_refine_edge_cut(graph, &mut side, total_w);

        // Step 3: Convert the refined edge cut into a minimal vertex separator by choosing the
        // lighter boundary (tie-breaking toward better balance between A and B).
        let mut w_a = 0u64;
        let mut w_b = 0u64;
        let mut part_a_w = 0u64;
        let mut part_b_w = 0u64;
        for (u, &s) in side.iter().enumerate() {
            let vw = u64::from(graph.weight(u));
            if s == SIDE_A {
                part_a_w += vw;
                if graph.adj(u).iter().any(|&w| side[w as usize] == SIDE_B) {
                    w_a += vw;
                }
            } else {
                part_b_w += vw;
                if graph.adj(u).iter().any(|&w| side[w as usize] == SIDE_A) {
                    w_b += vw;
                }
            }
        }
        let place_a_in_s = w_a < w_b || (w_a == w_b && part_a_w >= part_b_w);
        let mut sep_side = side.clone();
        if place_a_in_s {
            for (u, &s) in side.iter().enumerate() {
                if s == SIDE_A && graph.adj(u).iter().any(|&w| side[w as usize] == SIDE_B) {
                    sep_side[u] = SIDE_S;
                }
            }
        } else {
            for (u, &s) in side.iter().enumerate() {
                if s == SIDE_B && graph.adj(u).iter().any(|&w| side[w as usize] == SIDE_A) {
                    sep_side[u] = SIDE_S;
                }
            }
        }

        // Step 4: Polish the vertex separator with weighted 2-sided FM.
        fm_refine_weighted(graph, &mut sep_side);

        let (mut wa, mut wb, mut ws_w) = (0u64, 0u64, 0u64);
        for (u, &s) in sep_side.iter().enumerate() {
            let w = u64::from(graph.weight(u));
            match s {
                SIDE_A => wa += w,
                SIDE_B => wb += w,
                _ => ws_w += w,
            }
        }
        if wa == 0 || wb == 0 {
            continue;
        }
        let imb = wa.abs_diff(wb);
        if ws_w < best_sep_w || (ws_w == best_sep_w && imb < best_imb) {
            best_sep_w = ws_w;
            best_imb = imb;
            best_side = sep_side;
        }
    }
    best_side
}

/// Greedy Graph Growing Partitioning (GGGP): grows side A from `start` by repeatedly absorbing
/// the frontier vertex in B with the highest edge-cut gain until half the total weight is reached.
fn gggp_bipartition(graph: &AdjGraph, start: u32, total_w: u64) -> Vec<u8> {
    let m = graph.num_vertices();
    let has_ew = !graph.edge_weights.is_empty();
    let half_w = total_w / 2;

    let mut side = vec![SIDE_B; m];
    // gain[u] = sum_{v in N(u) cap A} w(u,v) - sum_{v in N(u) cap B} w(u,v)
    let mut gain = vec![0i64; m];
    for (u, g) in gain.iter_mut().enumerate() {
        let deg_w: i64 = if has_ew {
            graph.adj_weights(u).iter().map(|&w| i64::from(w)).sum()
        } else {
            graph.adj(u).len() as i64
        };
        *g = -deg_w;
    }

    let mut in_frontier = vec![false; m];
    let mut frontier = Vec::with_capacity(m);
    let mut weight_a = 0u64;
    let mut count_a = 0usize;

    let mut next_pick = start as usize;
    while count_a + 1 < m {
        let u = next_pick;
        side[u] = SIDE_A;
        in_frontier[u] = false;
        weight_a += u64::from(graph.weight(u));
        count_a += 1;

        let nbrs = graph.adj(u);
        if has_ew {
            let wts = graph.adj_weights(u);
            for (&v, &ew) in nbrs.iter().zip(wts) {
                let vi = v as usize;
                if side[vi] == SIDE_B {
                    gain[vi] += 2 * i64::from(ew);
                    if !in_frontier[vi] {
                        in_frontier[vi] = true;
                        frontier.push(v);
                    }
                }
            }
        } else {
            for &v in nbrs {
                let vi = v as usize;
                if side[vi] == SIDE_B {
                    gain[vi] += 2;
                    if !in_frontier[vi] {
                        in_frontier[vi] = true;
                        frontier.push(v);
                    }
                }
            }
        }

        if weight_a >= half_w {
            break;
        }

        // Pick the frontier vertex with maximum edge-cut gain (compact dead entries in place).
        let mut best_idx = None;
        let mut best_gain = i64::MIN;
        let mut write = 0usize;
        for read in 0..frontier.len() {
            let v = frontier[read];
            let vi = v as usize;
            if side[vi] != SIDE_B {
                continue;
            }
            frontier[write] = v;
            if gain[vi] > best_gain {
                best_gain = gain[vi];
                best_idx = Some(write);
            }
            write += 1;
        }
        frontier.truncate(write);

        if let Some(pos) = best_idx {
            let chosen = frontier.swap_remove(pos) as usize;
            next_pick = chosen;
        } else {
            // Graph had a disconnected piece; pick any remaining vertex in B.
            match (0..m).find(|&i| side[i] == SIDE_B) {
                Some(v) => next_pick = v,
                None => break,
            }
        }
    }
    side
}

/// 2-way edge-cut Fiduccia–Mattheyses refinement on a coarse graph (`m <= 160`).
fn fm_refine_edge_cut(graph: &AdjGraph, side: &mut [u8], total_w: u64) {
    let m = graph.num_vertices();
    let has_ew = !graph.edge_weights.is_empty();
    let max_part = ((total_w as f64) * EDGE_BALANCE_FACTOR).ceil() as u64;

    let mut weight_a = 0u64;
    let mut weight_b = 0u64;
    for (u, &s) in side.iter().enumerate() {
        let vw = u64::from(graph.weight(u));
        if s == SIDE_A {
            weight_a += vw;
        } else {
            weight_b += vw;
        }
    }

    let mut ext_w = vec![0i64; m];
    let mut int_w = vec![0i64; m];
    let mut cut_doubled = 0i64;
    for u in 0..m {
        let su = side[u];
        let nbrs = graph.adj(u);
        if has_ew {
            let wts = graph.adj_weights(u);
            for (&v, &ew) in nbrs.iter().zip(wts) {
                let w = i64::from(ew);
                if side[v as usize] == su {
                    int_w[u] += w;
                } else {
                    ext_w[u] += w;
                    cut_doubled += w;
                }
            }
        } else {
            for &v in nbrs {
                if side[v as usize] == su {
                    int_w[u] += 1;
                } else {
                    ext_w[u] += 1;
                    cut_doubled += 1;
                }
            }
        }
    }
    let mut cut_w = cut_doubled / 2;
    let mut locked = vec![0u32; m];
    let mut moves = Vec::with_capacity(m);

    for pass in 1..=(MAX_EDGE_FM_PASSES as u32) {
        let start_cut = cut_w;
        let start_imb = weight_a.abs_diff(weight_b);
        let mut best_cut = cut_w;
        let mut best_imb = start_imb;
        let mut best_move_idx = 0usize;
        moves.clear();
        let mut non_improving = 0usize;

        while non_improving < MAX_EDGE_FM_NON_IMPROVING {
            let mut best: Option<(usize, i64, u64)> = None;
            for u in 0..m {
                if locked[u] == pass || ext_w[u] == 0 {
                    continue;
                }
                let vw = u64::from(graph.weight(u));
                let (new_a, new_b) = if side[u] == SIDE_A {
                    (weight_a - vw, weight_b + vw)
                } else {
                    (weight_a + vw, weight_b - vw)
                };
                if new_a == 0 || new_b == 0 {
                    continue;
                }
                let new_imb = new_a.abs_diff(new_b);
                let cur_imb = weight_a.abs_diff(weight_b);
                let fits = new_a <= max_part && new_b <= max_part;
                if !fits && new_imb >= cur_imb {
                    continue;
                }
                let gain = ext_w[u] - int_w[u];
                if best.is_none_or(|(_, bg, bi)| gain > bg || (gain == bg && new_imb < bi)) {
                    best = Some((u, gain, new_imb));
                }
            }

            let Some((u, gain, _)) = best else {
                break;
            };
            let old_s = side[u];
            let new_s = if old_s == SIDE_A { SIDE_B } else { SIDE_A };
            let vw = u64::from(graph.weight(u));
            side[u] = new_s;
            locked[u] = pass;
            if old_s == SIDE_A {
                weight_a -= vw;
                weight_b += vw;
            } else {
                weight_a += vw;
                weight_b -= vw;
            }
            cut_w -= gain;
            std::mem::swap(&mut ext_w[u], &mut int_w[u]);

            let nbrs = graph.adj(u);
            if has_ew {
                let wts = graph.adj_weights(u);
                for (&v, &ew) in nbrs.iter().zip(wts) {
                    let vi = v as usize;
                    let w = i64::from(ew);
                    if side[vi] == new_s {
                        ext_w[vi] -= w;
                        int_w[vi] += w;
                    } else {
                        ext_w[vi] += w;
                        int_w[vi] -= w;
                    }
                }
            } else {
                for &v in nbrs {
                    let vi = v as usize;
                    if side[vi] == new_s {
                        ext_w[vi] -= 1;
                        int_w[vi] += 1;
                    } else {
                        ext_w[vi] += 1;
                        int_w[vi] -= 1;
                    }
                }
            }

            moves.push((u as u32, old_s));
            let imb = weight_a.abs_diff(weight_b);
            let balanced = weight_a <= max_part && weight_b <= max_part;
            if balanced && (cut_w < best_cut || (cut_w == best_cut && imb < best_imb)) {
                best_cut = cut_w;
                best_imb = imb;
                best_move_idx = moves.len();
                non_improving = 0;
            } else {
                non_improving += 1;
            }
        }

        // Roll back moves after best_move_idx.
        for &(u32_id, old_s) in moves[best_move_idx..].iter().rev() {
            let u = u32_id as usize;
            let vw = u64::from(graph.weight(u));
            let cur_s = side[u];
            side[u] = old_s;
            if cur_s == SIDE_A {
                weight_a -= vw;
                weight_b += vw;
            } else {
                weight_a += vw;
                weight_b -= vw;
            }
            cut_w -= ext_w[u] - int_w[u];
            std::mem::swap(&mut ext_w[u], &mut int_w[u]);
            let nbrs = graph.adj(u);
            if has_ew {
                let wts = graph.adj_weights(u);
                for (&v, &ew) in nbrs.iter().zip(wts) {
                    let vi = v as usize;
                    let w = i64::from(ew);
                    if side[vi] == old_s {
                        ext_w[vi] -= w;
                        int_w[vi] += w;
                    } else {
                        ext_w[vi] += w;
                        int_w[vi] -= w;
                    }
                }
            } else {
                for &v in nbrs {
                    let vi = v as usize;
                    if side[vi] == old_s {
                        ext_w[vi] -= 1;
                        int_w[vi] += 1;
                    } else {
                        ext_w[vi] += 1;
                        int_w[vi] -= 1;
                    }
                }
            }
        }

        if best_cut >= start_cut && best_imb >= start_imb {
            break;
        }
    }
}

fn bfs_compact(graph: &AdjGraph, root: u32, dist: &mut [u32], queue: &mut Vec<u32>) -> u32 {
    dist.fill(u32::MAX);
    queue.clear();
    dist[root as usize] = 0;
    queue.push(root);
    let mut head = 0;
    let mut max_depth = 0u32;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        let next_d = dist[u] + 1;
        for &w in graph.adj(u) {
            let wi = w as usize;
            if dist[wi] == u32::MAX {
                dist[wi] = next_d;
                if next_d > max_depth {
                    max_depth = next_d;
                }
                queue.push(w);
            }
        }
    }
    max_depth
}

/// Weighted Fiduccia–Mattheyses vertex-separator refinement minimizing total separator vertex
/// weight subject to partition balance.
fn fm_refine_weighted(graph: &AdjGraph, side: &mut [u8]) {
    let n = graph.num_vertices();
    let mut weight_a = 0u64;
    let mut weight_b = 0u64;
    let mut weight_s = 0u64;
    let mut sep = Vec::new();
    let mut in_sep = vec![false; n];

    for (u, &s) in side.iter().enumerate() {
        let w = u64::from(graph.weight(u));
        match s {
            SIDE_A => weight_a += w,
            SIDE_B => weight_b += w,
            _ => {
                weight_s += w;
                sep.push(u as u32);
                in_sep[u] = true;
            }
        }
    }
    let total_w = weight_a + weight_b + weight_s;
    let max_part = ((total_w as f64) * BALANCE_FACTOR).ceil() as u64;

    // Fast O(|S|) greedy thinning pass: immediately absorb any separator vertex with zero
    // neighbors on one side (turns a 2-wide projected coarse separator into a minimal 1-wide
    // separator in linear time before running FM).
    {
        let mut write = 0usize;
        for read in 0..sep.len() {
            let v = sep[read];
            let vi = v as usize;
            let vw = u64::from(graph.weight(vi));
            let mut has_a = false;
            let mut has_b = false;
            for &w in graph.adj(vi) {
                match side[w as usize] {
                    SIDE_A => has_a = true,
                    SIDE_B => has_b = true,
                    _ => {}
                }
            }
            let target = match (has_a, has_b) {
                (false, false) => {
                    if weight_a <= weight_b && weight_a + vw <= max_part {
                        Some(SIDE_A)
                    } else if weight_b + vw <= max_part {
                        Some(SIDE_B)
                    } else {
                        None
                    }
                }
                (true, false) if weight_a + vw <= max_part => Some(SIDE_A),
                (false, true) if weight_b + vw <= max_part => Some(SIDE_B),
                _ => None,
            };
            if let Some(t) = target {
                side[vi] = t;
                in_sep[vi] = false;
                weight_s -= vw;
                if t == SIDE_A {
                    weight_a += vw;
                } else {
                    weight_b += vw;
                }
            } else {
                sep[write] = v;
                write += 1;
            }
        }
        sep.truncate(write);
    }

    let mut locked = vec![0u32; n];
    let mut pull_a = vec![0u64; n];
    let mut pull_b = vec![0u64; n];

    let init_pulls = |sep: &[u32], side: &[u8], pull_a: &mut [u64], pull_b: &mut [u64]| {
        for &v in sep {
            let vi = v as usize;
            if side[vi] != SIDE_S {
                continue;
            }
            let mut pa = 0u64;
            let mut pb = 0u64;
            for &w in graph.adj(vi) {
                let wi = w as usize;
                match side[wi] {
                    SIDE_A => pa += u64::from(graph.weight(wi)),
                    SIDE_B => pb += u64::from(graph.weight(wi)),
                    _ => {}
                }
            }
            pull_a[vi] = pa;
            pull_b[vi] = pb;
        }
    };

    struct MoveRecord {
        vertex: u32,
        target: u8,
        pulled: Vec<u32>,
    }

    for pass in 1..=(MAX_FM_PASSES as u32) {
        init_pulls(&sep, side, &mut pull_a, &mut pull_b);
        let start_sep = weight_s;
        let start_imb = weight_a.abs_diff(weight_b);
        let mut best_sep = weight_s;
        let mut best_imb = start_imb;
        let mut best_move_idx = 0usize;
        let mut moves: Vec<MoveRecord> = Vec::new();
        let mut non_improving = 0usize;

        while non_improving < MAX_FM_NON_IMPROVING {
            let mut best: Option<(u32, u8, i64, u64)> = None;
            let mut write = 0usize;
            for read in 0..sep.len() {
                let v = sep[read];
                let vi = v as usize;
                if side[vi] != SIDE_S {
                    in_sep[vi] = false;
                    continue;
                }
                sep[write] = v;
                write += 1;
                if locked[vi] == pass {
                    continue;
                }
                let vw = u64::from(graph.weight(vi));
                let pa = pull_a[vi];
                let pb = pull_b[vi];
                // Try moving `v` -> SIDE_A (pulls B neighbors of weight `pb` into S).
                if weight_a + vw <= max_part && weight_b >= pb {
                    let gain = vw as i64 - pb as i64;
                    let new_imb = (weight_a + vw).abs_diff(weight_b - pb);
                    if gain >= -(vw as i64)
                        && best
                            .is_none_or(|(_, _, bg, bi)| gain > bg || (gain == bg && new_imb < bi))
                    {
                        best = Some((v, SIDE_A, gain, new_imb));
                    }
                }
                // Try moving `v` -> SIDE_B (pulls A neighbors of weight `pa` into S).
                if weight_b + vw <= max_part && weight_a >= pa {
                    let gain = vw as i64 - pa as i64;
                    let new_imb = (weight_a - pa).abs_diff(weight_b + vw);
                    if gain >= -(vw as i64)
                        && best
                            .is_none_or(|(_, _, bg, bi)| gain > bg || (gain == bg && new_imb < bi))
                    {
                        best = Some((v, SIDE_B, gain, new_imb));
                    }
                }
            }
            sep.truncate(write);

            let Some((v, target, _gain, _)) = best else {
                break;
            };
            let vi = v as usize;
            let vw = u64::from(graph.weight(vi));
            let other = if target == SIDE_A { SIDE_B } else { SIDE_A };
            side[vi] = target;
            locked[vi] = pass;
            if target == SIDE_A {
                weight_a += vw;
            } else {
                weight_b += vw;
            }
            weight_s -= vw;

            // Update separator neighbors of `vi` (which moved from S -> target) and pull any
            // `other`-side neighbors into S.
            let mut pulled = Vec::new();
            for &w in graph.adj(vi) {
                let wi = w as usize;
                match side[wi] {
                    SIDE_S => {
                        if target == SIDE_A {
                            pull_a[wi] += vw;
                        } else {
                            pull_b[wi] += vw;
                        }
                    }
                    s if s == other => {
                        let ww = u64::from(graph.weight(wi));
                        side[wi] = SIDE_S;
                        locked[wi] = pass;
                        if other == SIDE_A {
                            weight_a -= ww;
                        } else {
                            weight_b -= ww;
                        }
                        weight_s += ww;
                        if !in_sep[wi] {
                            in_sep[wi] = true;
                            sep.push(w);
                        }
                        pulled.push(w);
                    }
                    _ => {}
                }
            }
            // Update `pull_a`/`pull_b` for pulled vertices and their separator neighbors.
            for &w in &pulled {
                let wi = w as usize;
                let ww = u64::from(graph.weight(wi));
                let mut pa = 0u64;
                let mut pb = 0u64;
                for &u in graph.adj(wi) {
                    let ui = u as usize;
                    match side[ui] {
                        SIDE_A => pa += u64::from(graph.weight(ui)),
                        SIDE_B => pb += u64::from(graph.weight(ui)),
                        _ => {
                            if !pulled.contains(&u) {
                                if other == SIDE_A {
                                    pull_a[ui] -= ww;
                                } else {
                                    pull_b[ui] -= ww;
                                }
                            }
                        }
                    }
                }
                pull_a[wi] = pa;
                pull_b[wi] = pb;
            }
            moves.push(MoveRecord {
                vertex: v,
                target,
                pulled,
            });
            let imb = weight_a.abs_diff(weight_b);
            if weight_s < best_sep || (weight_s == best_sep && imb < best_imb) {
                best_sep = weight_s;
                best_imb = imb;
                best_move_idx = moves.len();
                non_improving = 0;
            } else {
                non_improving += 1;
            }
        }

        // Roll back moves after the best prefix point.
        for rec in moves[best_move_idx..].iter().rev() {
            let other = if rec.target == SIDE_A { SIDE_B } else { SIDE_A };
            for &w in &rec.pulled {
                let wi = w as usize;
                let ww = u64::from(graph.weight(wi));
                side[wi] = other;
                if other == SIDE_A {
                    weight_a += ww;
                } else {
                    weight_b += ww;
                }
                weight_s -= ww;
            }
            let vi = rec.vertex as usize;
            let vw = u64::from(graph.weight(vi));
            side[vi] = SIDE_S;
            if rec.target == SIDE_A {
                weight_a -= vw;
            } else {
                weight_b -= vw;
            }
            weight_s += vw;
            if !in_sep[vi] {
                in_sep[vi] = true;
                sep.push(rec.vertex);
            }
        }

        if best_sep >= start_sep && best_imb >= start_imb {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_pattern(rows: usize, cols: usize) -> CsrPattern {
        let n = rows * cols;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        row_ptr.push(0);
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                col_idx.push(u);
                if c + 1 < cols {
                    col_idx.push(u + 1);
                }
                if r + 1 < rows {
                    col_idx.push(u + cols);
                }
                row_ptr.push(col_idx.len());
            }
        }
        CsrPattern {
            n,
            row_ptr,
            col_idx,
        }
    }

    fn verify_permutation(n: usize, fwd: &[usize], inv: &[usize]) {
        assert_eq!(fwd.len(), n);
        assert_eq!(inv.len(), n);
        let mut seen = vec![false; n];
        for (new_idx, &old_idx) in fwd.iter().enumerate() {
            assert!(old_idx < n);
            assert!(!seen[old_idx], "duplicate vertex {old_idx}");
            seen[old_idx] = true;
            assert_eq!(inv[old_idx], new_idx);
        }
    }

    #[test]
    fn valid_permutation_on_edge_cases_and_disconnected_graphs() {
        let p1 = grid_pattern(1, 1);
        let (f, i) = nested_dissection(&p1);
        verify_permutation(1, &f, &i);

        let p_chain = grid_pattern(1, 200);
        let (f, i) = nested_dissection(&p_chain);
        verify_permutation(200, &f, &i);

        let g = grid_pattern(16, 16);
        let half = g.n;
        let mut row_ptr = g.row_ptr.clone();
        let mut col_idx = g.col_idx.clone();
        let base_nnz = col_idx.len();
        for &end in &g.row_ptr[1..] {
            row_ptr.push(base_nnz + end);
        }
        col_idx.extend(g.col_idx.iter().map(|&c| c + half));
        let disconnected = CsrPattern {
            n: 2 * half,
            row_ptr,
            col_idx,
        };
        let (f, i) = nested_dissection(&disconnected);
        verify_permutation(2 * half, &f, &i);
    }

    #[test]
    fn valid_permutation_on_large_grid() {
        let p = grid_pattern(100, 100);
        let (f, i) = nested_dissection(&p);
        verify_permutation(p.n, &f, &i);
    }

    #[test]
    fn top_separator_quality_on_grid() {
        let side_len = 160usize;
        let p = grid_pattern(side_len, side_len);
        let g = AdjGraph::from_upper_csr(&p);
        let side = bisect_induced(&g);
        let na = side.iter().filter(|&&s| s == SIDE_A).count();
        let nb = side.iter().filter(|&&s| s == SIDE_B).count();
        let ns = side.iter().filter(|&&s| s == SIDE_S).count();
        eprintln!("unscrambled 160x160: |A|={na}, |B|={nb}, |S|={ns} (ideal={side_len})");
        assert!(
            ns <= side_len + side_len / 2,
            "|S|={ns} too large for {side_len}x{side_len}"
        );

        // Now test a scrambled 160x160 grid (like real hydraulic meshes / spd_scaling).
        let n = side_len * side_len;
        let mut order: Vec<usize> = (0..n).collect();
        let mut s: u64 = 17u64.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        for i in (1..n).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let j = (s as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for r in 0..side_len {
            for c in 0..side_len {
                let a = order[r * side_len + c];
                for (rr, cc) in [(r + 1, c), (r, c + 1)] {
                    if rr < side_len && cc < side_len {
                        let b = order[rr * side_len + cc];
                        let (lo, hi) = (a.min(b), a.max(b));
                        rows[lo].push(hi);
                    }
                }
            }
        }
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        for (i, mut r) in rows.into_iter().enumerate() {
            r.sort_unstable();
            col_idx.push(i);
            col_idx.extend(r);
            row_ptr.push(col_idx.len());
        }
        let ps = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        let gs = AdjGraph::from_upper_csr(&ps);
        let side_s = bisect_induced(&gs);
        let nas = side_s.iter().filter(|&&x| x == SIDE_A).count();
        let nbs = side_s.iter().filter(|&&x| x == SIDE_B).count();
        let nss = side_s.iter().filter(|&&x| x == SIDE_S).count();
        eprintln!("scrambled   160x160: |A|={nas}, |B|={nbs}, |S|={nss} (ideal={side_len})");
        assert!(
            nss <= side_len + side_len / 2,
            "scrambled |S|={nss} too large"
        );
    }
}
