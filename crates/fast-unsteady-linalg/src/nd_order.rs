//! Pure-Rust Multilevel Nested Dissection (MLND) fill-reducing ordering for symmetric sparse graphs.
//!
//! Zero external C dependencies; deterministic; produces METIS-class vertex separators on 2D
//! planar and unstructured hydraulic meshes, followed by `faer`'s AMD on leaf subgraphs and
//! exact elimination-tree postordering for maximal supernode amalgamation.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::amd;
use std::collections::BinaryHeap;

/// Tuning parameters for Multilevel Nested Dissection.
///
/// The ordering depends only on these parameters and the pattern, never on `threads`: the
/// parallel recursion splits independent subgraphs, so 1- and N-thread runs factor the same
/// permuted matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NdParams {
    /// Subgraphs with `n <= leaf_size` are ordered with AMD.
    pub leaf_size: usize,
    /// Stop coarsening when `n <= coarse_limit`.
    pub coarse_limit: usize,
    /// Multi-start GGGP bisection trials on large coarsest graphs.
    pub initial_trials: usize,
    /// Maximum 2-sided vertex-separator FM refinement passes per uncoarsening level.
    pub fm_passes: usize,
    /// Maximum allowed weight fraction on either side during separator refinement.
    pub max_side_frac: f64,
    /// Worker threads for deterministic top-level parallel recursion (`1` = sequential).
    pub threads: usize,
    /// Independent multilevel separators per dissection step, the smallest kept (`1` = one).
    /// From the second, each coarsens with its own deterministic pseudo-random matching order
    /// below a shared intermediate graph of `max(n / 8, 5000)` vertices.
    pub seps: usize,
    /// Visit vertices in a deterministic pseudo-random order during heavy-edge matching
    /// instead of alternating index order.
    pub random_match: bool,
    /// Build the initial separator from an FM-refined edge bisection and the minimum vertex
    /// cover of its cut edges (Konig), instead of the lighter side of the cut boundary.
    pub edge_init: bool,
    /// Upper bound on the non-improving moves of one vertex-FM pass (lower bound 16).
    pub fm_limit: usize,
    /// Lock a vertex for the rest of an FM pass when a move pulls it into the separator. With
    /// `false` it stays movable (METIS `FM_2WayNodeRefine2Sided`), a wider search per pass.
    pub fm_pull_lock: bool,
    /// One-sided vertex FM: each pass moves separator vertices into one side only, alternating
    /// sides (METIS's default for nested dissection), instead of the 2-sided search.
    pub fm_one_sided: bool,
    /// Refine levels below 4096 vertices with all `fm_passes` (instead of half).
    pub fm_full_small: bool,
}

impl Default for NdParams {
    /// Five pseudo-random multilevel separators per dissection step, edge-cut initial
    /// separators with minimum-cover conversion, and ten 2-sided FM passes per level that leave
    /// vertices pulled into the separator movable. Against [`Self::legacy`] this cuts the
    /// supernodal factorization flops of the 2D diffusion-wave meshes measured by 30-55 %.
    fn default() -> Self {
        Self {
            seps: 5,
            random_match: true,
            edge_init: true,
            fm_passes: 10,
            fm_limit: 200,
            fm_pull_lock: false,
            fm_full_small: true,
            ..Self::legacy()
        }
    }
}

impl NdParams {
    /// The parameters of the first MLND (`FAST_UNSTEADY_FAER_ORDERING=nd1`): one separator per
    /// step from index-order matching, lighter-boundary initial separators, two FM passes.
    pub fn legacy() -> Self {
        Self {
            leaf_size: 512,
            coarse_limit: 120,
            initial_trials: 4,
            fm_passes: 2,
            max_side_frac: 0.58,
            threads: 1,
            seps: 1,
            random_match: false,
            edge_init: false,
            fm_limit: 48,
            fm_pull_lock: true,
            fm_one_sided: false,
            fm_full_small: false,
        }
    }

    /// Apply comma-separated `key=value` overrides (`leaf`, `coarse`, `trials`, `passes`, `frac`,
    /// `seps`, `match=seq|rand`, `init=node|edge`, `limit`, `lock=0|1`, `fm=1|2` sides,
    /// `small=0|1`); the words `v1` and `v2` reset the base to [`Self::legacy`] and to the
    /// default. `None` on any unknown key or bad value.
    pub fn with_overrides(self, text: &str) -> Option<Self> {
        let mut p = self;
        for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if item == "v1" || item == "v2" {
                let base = if item == "v1" {
                    Self::legacy()
                } else {
                    Self::default()
                };
                p = Self {
                    threads: p.threads,
                    ..base
                };
                continue;
            }
            let (key, value) = item.split_once('=')?;
            let num = || value.trim().parse::<usize>().ok();
            match key.trim() {
                "leaf" => p.leaf_size = num()?.max(2),
                "coarse" => p.coarse_limit = num()?.max(8),
                "trials" => p.initial_trials = num()?.max(1),
                "passes" => p.fm_passes = num()?.max(1),
                "seps" => p.seps = num()?.max(1),
                "limit" => p.fm_limit = num()?.max(16),
                "lock" => p.fm_pull_lock = num()? != 0,
                "small" => p.fm_full_small = num()? != 0,
                "fm" => {
                    p.fm_one_sided = match value.trim() {
                        "1" => true,
                        "2" => false,
                        _ => return None,
                    }
                }
                "frac" => {
                    let f = value.trim().parse::<f64>().ok()?;
                    if !(f > 0.5 && f < 1.0) {
                        return None;
                    }
                    p.max_side_frac = f;
                }
                "match" => {
                    p.random_match = match value.trim() {
                        "seq" => false,
                        "rand" => true,
                        _ => return None,
                    }
                }
                "init" => {
                    p.edge_init = match value.trim() {
                        "node" => false,
                        "edge" => true,
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        Some(p)
    }
}

/// SplitMix64 step: a deterministic, platform-independent pseudo-random stream.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Heavy-edge matching visit order.
#[derive(Clone, Copy)]
enum Visit {
    /// Index order, reversed on odd levels.
    Sequential { reverse: bool },
    /// Fisher-Yates shuffle from this seed.
    Shuffled(u64),
}

impl Visit {
    fn for_level(params: &NdParams, seed: u64, level: usize) -> Self {
        if params.random_match || seed != 0 {
            Visit::Shuffled(
                seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ (level as u64).wrapping_add(1),
            )
        } else {
            Visit::Sequential {
                reverse: level & 1 == 1,
            }
        }
    }
}

/// Compact undirected weighted graph in CSR form (no self-loops, both directions stored).
struct Graph {
    n: usize,
    xadj: Vec<u32>,
    adjncy: Vec<u32>,
    vwgt: Vec<u32>,
    ewgt: Vec<u32>,
}

/// Reusable scratch buffers for `refine_vertex_separator` across uncoarsening levels.
struct RefineWork {
    ed_a: Vec<u64>,
    ed_b: Vec<u64>,
    version: Vec<u32>,
    locked: Vec<u32>,
    pass_stamp: u32,
    heap_a: BinaryHeap<(i64, u32, u32)>,
    heap_b: BinaryHeap<(i64, u32, u32)>,
    undo: Vec<(u32, u8)>,
    sep_nodes: Vec<u32>,
}

impl RefineWork {
    fn new(max_n: usize) -> Self {
        Self {
            ed_a: vec![0u64; max_n],
            ed_b: vec![0u64; max_n],
            version: vec![0u32; max_n],
            locked: vec![0u32; max_n],
            pass_stamp: 0,
            heap_a: BinaryHeap::new(),
            heap_b: BinaryHeap::new(),
            undo: Vec::new(),
            sep_nodes: Vec::new(),
        }
    }
}

/// Compute a fill-reducing permutation `(perm_fwd, perm_inv)` for an upper-triangular CSR pattern.
///
/// `perm_fwd[new] = old`, `perm_inv[old] = new` (matches `faer::perm::PermRef`).
pub(crate) fn nested_dissection_order(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    params: NdParams,
) -> (Vec<u32>, Vec<u32>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let g = build_symmetric_graph(n, row_ptr, col_idx);
    let orig_ids: Vec<u32> = (0..n as u32).collect();
    let mut perm_fwd = vec![0u32; n];

    dissect(&g, &orig_ids, &mut perm_fwd, &params, params.threads.max(1));

    // Postorder the elimination tree of P A P^T so faer forms maximal supernodes.
    let mut perm_inv = vec![0u32; n];
    for (new_i, &old_i) in perm_fwd.iter().enumerate() {
        perm_inv[old_i as usize] = new_i as u32;
    }
    postorder_perm(&g, &mut perm_fwd, &mut perm_inv);
    (perm_fwd, perm_inv)
}

/// Postorder the elimination tree of a supplied permutation (`fwd[new] = old`) of the pattern.
pub(crate) fn postordered(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    fwd: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let g = build_symmetric_graph(n, row_ptr, col_idx);
    let mut perm_fwd = fwd.to_vec();
    let mut perm_inv = vec![0u32; n];
    for (new_i, &old_i) in perm_fwd.iter().enumerate() {
        perm_inv[old_i as usize] = new_i as u32;
    }
    postorder_perm(&g, &mut perm_fwd, &mut perm_inv);
    (perm_fwd, perm_inv)
}

/// Build symmetric adjacency CSR (no self-loops) from upper-triangle CSR.
fn build_symmetric_graph(n: usize, row_ptr: &[usize], col_idx: &[usize]) -> Graph {
    let mut deg = vec![0u32; n];
    for i in 0..n {
        for &j in &col_idx[row_ptr[i]..row_ptr[i + 1]] {
            if j != i {
                deg[i] += 1;
                deg[j] += 1;
            }
        }
    }
    let mut xadj = Vec::with_capacity(n + 1);
    xadj.push(0u32);
    let mut acc = 0u32;
    for &d in &deg {
        acc += d;
        xadj.push(acc);
    }
    let mut adjncy = vec![0u32; acc as usize];
    let mut cursor = xadj[..n].to_vec();
    for i in 0..n {
        for &j in &col_idx[row_ptr[i]..row_ptr[i + 1]] {
            if j != i {
                adjncy[cursor[i] as usize] = j as u32;
                cursor[i] += 1;
                adjncy[cursor[j] as usize] = i as u32;
                cursor[j] += 1;
            }
        }
    }
    Graph {
        n,
        xadj,
        adjncy,
        vwgt: vec![1u32; n],
        ewgt: vec![1u32; acc as usize],
    }
}

/// Recursive nested dissection: writes global vertex IDs into `out` (length == `g.n`).
fn dissect(g: &Graph, orig_ids: &[u32], out: &mut [u32], params: &NdParams, threads: usize) {
    let n = g.n;
    debug_assert_eq!(out.len(), n);
    if n <= params.leaf_size {
        order_leaf_amd(g, orig_ids, out);
        return;
    }

    // Separate connected components in O(V + E) so disconnected regions need no separator.
    let mut comp_id = vec![u32::MAX; n];
    let mut queue = Vec::with_capacity(n);
    let mut comp_sizes = Vec::new();
    for start in 0..n {
        if comp_id[start] != u32::MAX {
            continue;
        }
        let cid = comp_sizes.len() as u32;
        comp_id[start] = cid;
        let q0 = queue.len();
        queue.push(start as u32);
        let mut head = q0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
                if comp_id[v as usize] == u32::MAX {
                    comp_id[v as usize] = cid;
                    queue.push(v);
                }
            }
        }
        comp_sizes.push(queue.len() - q0);
    }

    if comp_sizes.len() > 1 {
        let mut offset = 0usize;
        let mut pos = 0usize;
        let mut local_map = vec![u32::MAX; n];
        for &sz in &comp_sizes {
            let nodes = &queue[pos..pos + sz];
            pos += sz;
            let (sub_g, sub_ids) = extract_subgraph(g, orig_ids, nodes, &mut local_map);
            dissect(
                &sub_g,
                &sub_ids,
                &mut out[offset..offset + sz],
                params,
                threads,
            );
            offset += sz;
        }
        return;
    }

    let part = node_bisection(g, params);
    let mut nodes_a = Vec::new();
    let mut nodes_b = Vec::new();
    let mut nodes_s = Vec::new();
    for (i, &p) in part.iter().enumerate() {
        match p {
            0 => nodes_a.push(i as u32),
            1 => nodes_b.push(i as u32),
            _ => nodes_s.push(i as u32),
        }
    }

    if nodes_a.is_empty() || nodes_b.is_empty() {
        order_leaf_amd(g, orig_ids, out);
        return;
    }

    let na = nodes_a.len();
    let nb = nodes_b.len();
    let mut local_map = vec![u32::MAX; n];
    let (ga, ids_a) = extract_subgraph(g, orig_ids, &nodes_a, &mut local_map);
    let (gb, ids_b) = extract_subgraph(g, orig_ids, &nodes_b, &mut local_map);

    order_separator(g, orig_ids, &nodes_s, &mut out[na + nb..], &mut local_map);

    let (out_a, rest) = out.split_at_mut(na);
    let (out_b, _) = rest.split_at_mut(nb);

    #[cfg(feature = "faer-parallel")]
    if threads > 1 && n >= 4096 {
        let ta = (threads / 2).max(1);
        let tb = (threads - ta).max(1);
        rayon::join(
            || dissect(&ga, &ids_a, out_a, params, ta),
            || dissect(&gb, &ids_b, out_b, params, tb),
        );
        return;
    }

    let _ = threads;
    dissect(&ga, &ids_a, out_a, params, 1);
    dissect(&gb, &ids_b, out_b, params, 1);
}

/// Order separator vertices via BFS along intra-separator edges so adjacent separator
/// nodes are numbered contiguously.
fn order_separator(
    g: &Graph,
    orig_ids: &[u32],
    sep: &[u32],
    out: &mut [u32],
    local_map: &mut [u32],
) {
    let ns = sep.len();
    if ns <= 2 {
        for (i, &u) in sep.iter().enumerate() {
            out[i] = orig_ids[u as usize];
        }
        return;
    }
    for (i, &u) in sep.iter().enumerate() {
        local_map[u as usize] = i as u32;
    }
    let mut visited = vec![false; ns];
    let mut q = Vec::with_capacity(ns);
    let mut k = 0usize;
    for start in 0..ns {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        q.clear();
        q.push(start);
        let mut head = 0;
        while head < q.len() {
            let li = q[head];
            head += 1;
            let u = sep[li] as usize;
            out[k] = orig_ids[u];
            k += 1;
            for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
                let lv = local_map[v as usize];
                if lv != u32::MAX && !visited[lv as usize] {
                    visited[lv as usize] = true;
                    q.push(lv as usize);
                }
            }
        }
    }
    for &u in sep {
        local_map[u as usize] = u32::MAX;
    }
}

/// Extract induced unweighted subgraph for `nodes`. `local_map` must be all `u32::MAX` on entry
/// and is restored to all `u32::MAX` on exit.
fn extract_subgraph(
    g: &Graph,
    orig_ids: &[u32],
    nodes: &[u32],
    local_map: &mut [u32],
) -> (Graph, Vec<u32>) {
    let sn = nodes.len();
    let mut sub_ids = Vec::with_capacity(sn);
    for (li, &u) in nodes.iter().enumerate() {
        local_map[u as usize] = li as u32;
        sub_ids.push(orig_ids[u as usize]);
    }
    let mut xadj = Vec::with_capacity(sn + 1);
    xadj.push(0u32);
    let mut adjncy = Vec::with_capacity(sn * 4);
    for &u in nodes {
        let u = u as usize;
        for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
            let lv = local_map[v as usize];
            if lv != u32::MAX {
                adjncy.push(lv);
            }
        }
        xadj.push(adjncy.len() as u32);
    }
    for &u in nodes {
        local_map[u as usize] = u32::MAX;
    }
    let m = adjncy.len();
    (
        Graph {
            n: sn,
            xadj,
            adjncy,
            vwgt: vec![1u32; sn],
            ewgt: vec![1u32; m],
        },
        sub_ids,
    )
}

/// Order a small leaf subgraph using `faer`'s built-in AMD.
fn order_leaf_amd(g: &Graph, orig_ids: &[u32], out: &mut [u32]) {
    let n = g.n;
    if n <= 2 {
        out[..n].copy_from_slice(&orig_ids[..n]);
        return;
    }
    let nnz = g.adjncy.len() + n;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(nnz);
    col_ptr.push(0u32);
    for i in 0..n {
        row_idx.push(i as u32);
        row_idx.extend_from_slice(&g.adjncy[g.xadj[i] as usize..g.xadj[i + 1] as usize]);
        col_ptr.push(row_idx.len() as u32);
    }
    let sym = SymbolicSparseColMatRef::new_unsorted_checked(n, n, &col_ptr, None, &row_idx);
    let req = amd::order_maybe_unsorted_scratch::<u32>(n, nnz);
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    let mut fwd = vec![0u32; n];
    let mut inv = vec![0u32; n];
    if amd::order_maybe_unsorted(&mut fwd, &mut inv, sym, Default::default(), stack).is_ok() {
        for (new_i, &local_old) in fwd.iter().enumerate() {
            out[new_i] = orig_ids[local_old as usize];
        }
    } else {
        out.copy_from_slice(orig_ids);
    }
}

/// Vertex separator of `g`: one multilevel separator, or with `params.seps > 1` the smallest of
/// several (METIS `MlevelNodeBisectionL2`): coarsen once to an intermediate graph, take the best
/// of `seps` independent multilevel separators there, then project and refine back up.
fn node_bisection(g: &Graph, params: &NdParams) -> Vec<u8> {
    if params.seps <= 1 {
        return multilevel_vertex_separator(g, params, 0);
    }
    let target = (g.n / 8).max(5000);
    let levels = coarsen_levels(g, target, params, 0);
    let cur: &Graph = levels.last().map_or(g, |l| &l.0);
    let mut best: Option<((u64, u64, u64), Vec<u8>)> = None;
    for s in 0..params.seps {
        let part = multilevel_vertex_separator(cur, params, s as u64 + 1);
        let score = separator_score(cur, &part, params);
        if best.as_ref().is_none_or(|(b, _)| score < *b) {
            best = Some((score, part));
        }
    }
    let part = best.map(|(_, p)| p).unwrap_or_else(|| vec![0u8; cur.n]);
    let mut work = RefineWork::new(g.n);
    uncoarsen(g, &levels, part, params, &mut work)
}

/// Lexicographic separator quality: (empty or over-heavy side, separator weight, imbalance).
fn separator_score(g: &Graph, part: &[u8], params: &NdParams) -> (u64, u64, u64) {
    let (mut wa, mut wb, mut ws) = (0u64, 0u64, 0u64);
    for (u, &p) in part.iter().enumerate() {
        let w = u64::from(g.vwgt[u]);
        match p {
            0 => wa += w,
            1 => wb += w,
            _ => ws += w,
        }
    }
    let total = wa + wb + ws;
    let max_side = ((total as f64) * params.max_side_frac).ceil() as u64;
    let bad = u64::from(wa == 0 || wb == 0) * 2 + u64::from(wa.max(wb) > max_side);
    (bad, ws, wa.abs_diff(wb))
}

/// Coarsen `g` until `n <= limit` or matching stalls; `seed` picks the matching order.
fn coarsen_levels(g: &Graph, limit: usize, params: &NdParams, seed: u64) -> Vec<(Graph, Vec<u32>)> {
    let mut levels: Vec<(Graph, Vec<u32>)> = Vec::new();
    let mut cur: &Graph = g;
    let mut level_idx = 0usize;
    while cur.n > limit {
        let (coarse, cmap) = coarsen_hem(cur, Visit::for_level(params, seed, level_idx));
        level_idx += 1;
        let ratio = coarse.n as f64 / cur.n as f64;
        levels.push((coarse, cmap));
        cur = &levels.last().unwrap().0;
        if ratio > 0.85 {
            break;
        }
    }
    levels
}

/// Project `part` of the coarsest level of `levels` back to `g`, refining at every level.
fn uncoarsen(
    g: &Graph,
    levels: &[(Graph, Vec<u32>)],
    mut part: Vec<u8>,
    params: &NdParams,
    work: &mut RefineWork,
) -> Vec<u8> {
    for idx in (0..levels.len()).rev() {
        let parent: &Graph = if idx == 0 { g } else { &levels[idx - 1].0 };
        let cmap = &levels[idx].1;
        let mut fine_part = vec![0u8; parent.n];
        for (u, &cu) in cmap.iter().enumerate() {
            fine_part[u] = part[cu as usize];
        }
        let passes = if parent.n >= 4096 || params.fm_full_small {
            params.fm_passes
        } else {
            params.fm_passes.div_ceil(2)
        };
        refine_vertex_separator(parent, &mut fine_part, params, work, passes);
        part = fine_part;
    }
    part
}

/// Multilevel vertex separator: coarsen -> multi-start GGGP -> uncoarsen + 2-sided vertex FM.
fn multilevel_vertex_separator(g: &Graph, params: &NdParams, seed: u64) -> Vec<u8> {
    let levels = coarsen_levels(g, params.coarse_limit, params, seed);
    let cur: &Graph = levels.last().map_or(g, |l| &l.0);

    let mut work = RefineWork::new(g.n);
    let local_trials = if g.n >= 8192 {
        params.initial_trials
    } else {
        params.initial_trials.min(2)
    };
    let mut part = initial_bisect(cur, params, &mut work, local_trials);
    refine_vertex_separator(cur, &mut part, params, &mut work, params.fm_passes.max(2));
    uncoarsen(g, &levels, part, params, &mut work)
}

/// Heavy-Edge Matching coarsening in the given visit order.
fn coarsen_hem(g: &Graph, visit: Visit) -> (Graph, Vec<u32>) {
    let n = g.n;
    let mut cmap = vec![u32::MAX; n];
    let order: Option<Vec<u32>> = match visit {
        Visit::Sequential { .. } => None,
        Visit::Shuffled(seed) => {
            let mut state = seed;
            let mut order: Vec<u32> = (0..n as u32).collect();
            for i in (1..n).rev() {
                let j = (splitmix(&mut state) % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }
            Some(order)
        }
    };
    let reverse = matches!(visit, Visit::Sequential { reverse: true });

    let mut cn = 0u32;
    for step_i in 0..n {
        let u = match &order {
            Some(o) => o[step_i] as usize,
            None if reverse => n - 1 - step_i,
            None => step_i,
        };
        if cmap[u] != u32::MAX {
            continue;
        }
        let mut best_v = u32::MAX;
        let mut best_ew = 0u32;
        let mut best_vw = u32::MAX;
        let start = g.xadj[u] as usize;
        let end = g.xadj[u + 1] as usize;
        for e in start..end {
            let v = g.adjncy[e] as usize;
            if cmap[v] == u32::MAX {
                let ew = g.ewgt[e];
                let vw = g.vwgt[v];
                if ew > best_ew || (ew == best_ew && vw < best_vw) {
                    best_ew = ew;
                    best_vw = vw;
                    best_v = v as u32;
                }
            }
        }
        cmap[u] = cn;
        if best_v != u32::MAX {
            cmap[best_v as usize] = cn;
        }
        cn += 1;
    }

    let cn = cn as usize;
    let mut rep_a = vec![u32::MAX; cn];
    let mut rep_b = vec![u32::MAX; cn];
    let mut coarse_vwgt = vec![0u32; cn];
    for (u, &cu) in cmap.iter().enumerate() {
        let cu = cu as usize;
        coarse_vwgt[cu] += g.vwgt[u];
        if rep_a[cu] == u32::MAX {
            rep_a[cu] = u as u32;
        } else {
            rep_b[cu] = u as u32;
        }
    }

    let mut xadj = Vec::with_capacity(cn + 1);
    xadj.push(0u32);
    let mut adjncy = Vec::with_capacity(g.adjncy.len());
    let mut ewgt = Vec::with_capacity(g.ewgt.len());
    let mut edge_pos = vec![u32::MAX; cn];

    for cu in 0..cn {
        let row_start = adjncy.len();
        for &u in &[rep_a[cu], rep_b[cu]] {
            if u == u32::MAX {
                continue;
            }
            let u = u as usize;
            for e in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                let cv = cmap[g.adjncy[e] as usize] as usize;
                if cv == cu {
                    continue;
                }
                let p = edge_pos[cv];
                if p == u32::MAX {
                    edge_pos[cv] = adjncy.len() as u32;
                    adjncy.push(cv as u32);
                    ewgt.push(g.ewgt[e]);
                } else {
                    ewgt[p as usize] += g.ewgt[e];
                }
            }
        }
        for &cv in &adjncy[row_start..] {
            edge_pos[cv as usize] = u32::MAX;
        }
        xadj.push(adjncy.len() as u32);
    }

    (
        Graph {
            n: cn,
            xadj,
            adjncy,
            vwgt: coarse_vwgt,
            ewgt,
        },
        cmap,
    )
}

/// Multi-start Greedy Graph Growing Partitioning (GGGP) + conversion to vertex separator.
#[allow(clippy::needless_range_loop)]
fn initial_bisect(
    g: &Graph,
    params: &NdParams,
    work: &mut RefineWork,
    num_trials: usize,
) -> Vec<u8> {
    let n = g.n;
    let total_w: u64 = g.vwgt.iter().map(|&w| u64::from(w)).sum();
    let target_w = total_w / 2;

    let mut best_part = vec![0u8; n];
    let mut best_sep_w = u64::MAX;
    let mut best_imbal = u64::MAX;

    let trials = num_trials.max(1).min(n);
    let mut dist = vec![u32::MAX; n];
    let mut bfs_q = Vec::with_capacity(n);

    for t in 0..trials {
        let mut seed = (t * n) / trials;
        for _ in 0..2 {
            dist.fill(u32::MAX);
            bfs_q.clear();
            dist[seed] = 0;
            bfs_q.push(seed as u32);
            let mut head = 0;
            while head < bfs_q.len() {
                let u = bfs_q[head] as usize;
                head += 1;
                let du = dist[u] + 1;
                for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
                    if dist[v as usize] == u32::MAX {
                        dist[v as usize] = du;
                        bfs_q.push(v);
                    }
                }
            }
            if let Some(&far) = bfs_q.last() {
                seed = far as usize;
            }
        }

        let mut part = vec![1u8; n];
        let mut gain = vec![0i64; n];
        for (u, g_u) in gain.iter_mut().enumerate() {
            let mut sum_e = 0i64;
            for e in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                sum_e += i64::from(g.ewgt[e]);
            }
            *g_u = -sum_e;
        }
        let mut heap: BinaryHeap<(i64, u32)> = BinaryHeap::with_capacity(n);
        let mut w_a = 0u64;

        let push_to_a = |u: usize,
                         part: &mut [u8],
                         gain: &mut [i64],
                         heap: &mut BinaryHeap<(i64, u32)>,
                         w_a: &mut u64| {
            part[u] = 0;
            *w_a += u64::from(g.vwgt[u]);
            for e in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                let v = g.adjncy[e] as usize;
                if part[v] == 1 {
                    gain[v] += 2 * i64::from(g.ewgt[e]);
                    heap.push((gain[v], v as u32));
                }
            }
        };

        push_to_a(seed, &mut part, &mut gain, &mut heap, &mut w_a);

        while w_a < target_w {
            let mut picked = None;
            while let Some((gv, v)) = heap.pop() {
                let v = v as usize;
                if part[v] == 1 && gain[v] == gv {
                    picked = Some(v);
                    break;
                }
            }
            let v = match picked {
                Some(v) => v,
                None => match part.iter().position(|&p| p == 1) {
                    Some(v) => v,
                    None => break,
                },
            };
            push_to_a(v, &mut part, &mut gain, &mut heap, &mut w_a);
        }

        if params.edge_init && n <= EDGE_FM_MAX_N {
            let edge_frac = 0.5 + 0.5 * (params.max_side_frac - 0.5);
            fm_edge_refine(g, &mut part, edge_frac, 4);
            min_cover_separator(g, &mut part);
        } else {
            boundary_separator(g, &mut part);
        }

        refine_vertex_separator(g, &mut part, params, work, 3);

        let mut wa = 0u64;
        let mut wb = 0u64;
        let mut ws = 0u64;
        for (u, &p) in part.iter().enumerate() {
            let w = u64::from(g.vwgt[u]);
            match p {
                0 => wa += w,
                1 => wb += w,
                _ => ws += w,
            }
        }
        let imbal = wa.abs_diff(wb);
        if wa > 0 && wb > 0 && (ws < best_sep_w || (ws == best_sep_w && imbal < best_imbal)) {
            best_sep_w = ws;
            best_imbal = imbal;
            best_part = part;
        }
    }

    best_part
}

/// Largest coarsest graph for the quadratic-scan edge FM of `edge_init` (coarsest graphs have
/// about `coarse_limit` vertices unless matching stalls).
const EDGE_FM_MAX_N: usize = 3000;

/// Turn a 2-way partition into a vertex separator: the lighter side of the cut boundary.
fn boundary_separator(g: &Graph, part: &mut [u8]) {
    let mut bnd_a_w = 0u64;
    let mut bnd_b_w = 0u64;
    let mut bnd_a = Vec::new();
    let mut bnd_b = Vec::new();
    for (u, &pu) in part.iter().enumerate() {
        let has_other = g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize]
            .iter()
            .any(|&v| part[v as usize] != pu);
        if has_other {
            if pu == 0 {
                bnd_a.push(u);
                bnd_a_w += u64::from(g.vwgt[u]);
            } else {
                bnd_b.push(u);
                bnd_b_w += u64::from(g.vwgt[u]);
            }
        }
    }
    if bnd_a_w <= bnd_b_w {
        for u in bnd_a {
            part[u] = 2;
        }
    } else {
        for u in bnd_b {
            part[u] = 2;
        }
    }
}

/// Edge-cut Fiduccia-Mattheyses refinement of a 2-way partition (`part` in {0, 1}) with sides of
/// at most `max_frac` of the weight (or the heavier initial side). Quadratic scan per move: for
/// the small coarsest graph only.
fn fm_edge_refine(g: &Graph, part: &mut [u8], max_frac: f64, passes: usize) {
    let n = g.n;
    let mut w = [0u64; 2];
    for (u, &p) in part.iter().enumerate() {
        w[p as usize] += u64::from(g.vwgt[u]);
    }
    let total = w[0] + w[1];
    let max_w = (((total as f64) * max_frac).ceil() as u64).max(w[0].max(w[1]));
    let mut gain = vec![0i64; n];
    let mut locked = vec![false; n];
    let mut moves: Vec<u32> = Vec::new();
    for _ in 0..passes {
        for u in 0..n {
            let mut ext = 0i64;
            for e in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                let ew = i64::from(g.ewgt[e]);
                if part[g.adjncy[e] as usize] == part[u] {
                    ext -= ew;
                } else {
                    ext += ew;
                }
            }
            gain[u] = ext;
        }
        locked.fill(false);
        moves.clear();
        let (mut delta, mut best_delta) = (0i64, 0i64);
        let mut best_imbal = w[0].abs_diff(w[1]);
        let mut best_len = 0usize;
        loop {
            let mut pick: Option<usize> = None;
            for u in 0..n {
                if locked[u] {
                    continue;
                }
                let (from, to) = (part[u] as usize, 1 - part[u] as usize);
                let wu = u64::from(g.vwgt[u]);
                if w[to] + wu > max_w || w[from] <= wu {
                    continue;
                }
                if pick.is_none_or(|p| gain[u] > gain[p]) {
                    pick = Some(u);
                }
            }
            let Some(u) = pick else { break };
            let (from, to) = (part[u] as usize, 1 - part[u] as usize);
            let wu = u64::from(g.vwgt[u]);
            part[u] = to as u8;
            w[from] -= wu;
            w[to] += wu;
            locked[u] = true;
            delta -= gain[u];
            moves.push(u as u32);
            for e in g.xadj[u] as usize..g.xadj[u + 1] as usize {
                let v = g.adjncy[e] as usize;
                let ew = 2 * i64::from(g.ewgt[e]);
                if part[v] as usize == to {
                    gain[v] -= ew;
                } else {
                    gain[v] += ew;
                }
            }
            gain[u] = -gain[u];
            let imbal = w[0].abs_diff(w[1]);
            if delta < best_delta || (delta == best_delta && imbal < best_imbal) {
                best_delta = delta;
                best_imbal = imbal;
                best_len = moves.len();
            } else if moves.len() - best_len > 64 {
                break;
            }
        }
        for &u in moves[best_len..].iter().rev() {
            let u = u as usize;
            let (from, to) = (part[u] as usize, 1 - part[u] as usize);
            let wu = u64::from(g.vwgt[u]);
            part[u] = to as u8;
            w[from] -= wu;
            w[to] += wu;
        }
        if best_len == 0 {
            break;
        }
    }
}

/// Turn a 2-way partition into a vertex separator: a minimum vertex cover of the cut edges
/// (maximum bipartite matching by augmenting paths, then Konig's construction).
fn min_cover_separator(g: &Graph, part: &mut [u8]) {
    const NONE: u32 = u32::MAX;
    let n = g.n;
    let nbrs = |u: usize| &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize];
    let mut side_idx = vec![NONE; n];
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for u in 0..n {
        if nbrs(u).iter().any(|&v| part[v as usize] != part[u]) {
            if part[u] == 0 {
                side_idx[u] = left.len() as u32;
                left.push(u as u32);
            } else {
                side_idx[u] = right.len() as u32;
                right.push(u as u32);
            }
        }
    }
    if left.is_empty() {
        return;
    }
    let mut match_l = vec![NONE; left.len()];
    let mut match_r = vec![NONE; right.len()];
    let mut seen_r = vec![0u32; right.len()];
    // (left index, next adjacency position, right index taken at this frame)
    let mut stack: Vec<(u32, u32, u32)> = Vec::new();
    for (root, stamp) in (0..left.len()).zip(1u32..) {
        stack.clear();
        stack.push((root as u32, g.xadj[left[root] as usize], NONE));
        while let Some(top) = stack.last_mut() {
            let u = left[top.0 as usize] as usize;
            let end = g.xadj[u + 1];
            let mut next = None;
            while top.1 < end {
                let v = g.adjncy[top.1 as usize] as usize;
                top.1 += 1;
                if part[v] == 1 {
                    let r = side_idx[v];
                    if seen_r[r as usize] != stamp {
                        seen_r[r as usize] = stamp;
                        next = Some(r);
                        break;
                    }
                }
            }
            let Some(r) = next else {
                stack.pop();
                continue;
            };
            top.2 = r;
            let owner = match_r[r as usize];
            if owner == NONE {
                for &(l, _, r) in &stack {
                    match_l[l as usize] = r;
                    match_r[r as usize] = l;
                }
                break;
            }
            stack.push((owner, g.xadj[left[owner as usize] as usize], NONE));
        }
    }
    // Konig: Z = vertices reachable from unmatched left vertices by alternating paths;
    // cover = (left \ Z) + (right & Z).
    let mut in_z_l = vec![false; left.len()];
    let mut in_z_r = vec![false; right.len()];
    let mut queue: Vec<u32> = (0..left.len() as u32)
        .filter(|&l| match_l[l as usize] == NONE)
        .collect();
    for &l in &queue {
        in_z_l[l as usize] = true;
    }
    let mut head = 0;
    while head < queue.len() {
        let l = queue[head] as usize;
        head += 1;
        for &v in nbrs(left[l] as usize) {
            if part[v as usize] != 1 {
                continue;
            }
            let r = side_idx[v as usize] as usize;
            if in_z_r[r] {
                continue;
            }
            in_z_r[r] = true;
            let l2 = match_r[r];
            if l2 != NONE && !in_z_l[l2 as usize] {
                in_z_l[l2 as usize] = true;
                queue.push(l2);
            }
        }
    }
    for (li, &u) in left.iter().enumerate() {
        if !in_z_l[li] {
            part[u as usize] = 2;
        }
    }
    for (ri, &u) in right.iter().enumerate() {
        if in_z_r[ri] {
            part[u as usize] = 2;
        }
    }
}

/// 2-sided Vertex-Separator Fiduccia-Mattheyses refinement (METIS `FM_2WayNodeRefine2Sided`).
///
/// Only touches separator vertices and their immediate neighbors: O(|S| * avg_deg) per pass.
fn refine_vertex_separator(
    g: &Graph,
    part: &mut [u8],
    params: &NdParams,
    work: &mut RefineWork,
    max_passes: usize,
) {
    let mut w_a = 0u64;
    let mut w_b = 0u64;
    let mut w_s = 0u64;
    work.sep_nodes.clear();
    for (u, &p) in part.iter().enumerate() {
        let w = u64::from(g.vwgt[u]);
        match p {
            0 => w_a += w,
            1 => w_b += w,
            _ => {
                w_s += w;
                work.sep_nodes.push(u as u32);
            }
        }
    }
    if work.sep_nodes.is_empty() {
        return;
    }
    let total_w = w_a + w_b + w_s;
    let max_side_w = ((total_w as f64) * params.max_side_frac).ceil() as u64;

    let ed_a = &mut work.ed_a;
    let ed_b = &mut work.ed_b;
    let version = &mut work.version;
    let locked = &mut work.locked;
    let sep_nodes = &mut work.sep_nodes;
    let heap_a = &mut work.heap_a;
    let heap_b = &mut work.heap_b;
    let undo = &mut work.undo;

    let compute_ed = |u: usize, part: &[u8], ed_a: &mut [u64], ed_b: &mut [u64]| {
        let mut ea = 0u64;
        let mut eb = 0u64;
        for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
            match part[v as usize] {
                0 => ea += u64::from(g.vwgt[v as usize]),
                1 => eb += u64::from(g.vwgt[v as usize]),
                _ => {}
            }
        }
        ed_a[u] = ea;
        ed_b[u] = eb;
    };

    for &u in sep_nodes.iter() {
        compute_ed(u as usize, part, ed_a, ed_b);
    }

    // One-sided FM (METIS `FM_2WayNodeRefine1Sided`): each pass moves separator vertices into one
    // side only, the lighter side first, alternating; twice the passes, stop after two idle ones.
    let total_passes = if params.fm_one_sided {
        2 * max_passes
    } else {
        max_passes
    };
    let mut toward = u8::from(w_a >= w_b);
    let mut idle_passes = 0usize;
    for _pass in 0..total_passes {
        let only = params.fm_one_sided.then(|| {
            let side = toward;
            toward = 1 - toward;
            side
        });
        work.pass_stamp = work.pass_stamp.wrapping_add(1);
        if work.pass_stamp == 0 {
            locked.fill(0);
            work.pass_stamp = 1;
        }
        let pass_stamp = work.pass_stamp;
        heap_a.clear();
        heap_b.clear();
        undo.clear();

        sep_nodes.retain(|&u| part[u as usize] == 2);
        if !params.fm_pull_lock {
            // A vertex may have left and re-entered the separator during the last pass.
            sep_nodes.sort_unstable();
            sep_nodes.dedup();
        }
        for &u in sep_nodes.iter() {
            let ui = u as usize;
            let vw = i64::from(g.vwgt[ui]);
            let ver = version[ui];
            heap_a.push((vw - ed_b[ui] as i64, u, ver));
            heap_b.push((vw - ed_a[ui] as i64, u, ver));
        }

        let start_ws = w_s;
        let start_imbal = w_a.abs_diff(w_b);
        let mut best_ws = w_s;
        let mut best_imbal = start_imbal;
        let mut best_undo_len = 0usize;
        let mut bad_moves = 0usize;
        let max_bad = (sep_nodes.len() / 2).clamp(16, params.fm_limit.max(16));

        loop {
            let cand_a = loop {
                if only == Some(1) {
                    break None;
                }
                match heap_a.peek() {
                    Some(&(gain, u, ver)) => {
                        let ui = u as usize;
                        if part[ui] != 2 || locked[ui] == pass_stamp || version[ui] != ver {
                            heap_a.pop();
                            continue;
                        }
                        break Some((gain, ui));
                    }
                    None => break None,
                }
            };
            let cand_b = loop {
                if only == Some(0) {
                    break None;
                }
                match heap_b.peek() {
                    Some(&(gain, u, ver)) => {
                        let ui = u as usize;
                        if part[ui] != 2 || locked[ui] == pass_stamp || version[ui] != ver {
                            heap_b.pop();
                            continue;
                        }
                        break Some((gain, ui));
                    }
                    None => break None,
                }
            };

            let allow_a = |ui: usize| -> bool {
                let w = u64::from(g.vwgt[ui]);
                let new_wa = w_a + w;
                let new_wb = w_b.saturating_sub(ed_b[ui]);
                new_wb > 0 && (new_wa <= max_side_w || new_wa < w_b)
            };
            let allow_b = |ui: usize| -> bool {
                let w = u64::from(g.vwgt[ui]);
                let new_wb = w_b + w;
                let new_wa = w_a.saturating_sub(ed_a[ui]);
                new_wa > 0 && (new_wb <= max_side_w || new_wb < w_a)
            };

            let choice = match (cand_a, cand_b) {
                (Some((ga, ua)), Some((gb, ub))) => match (allow_a(ua), allow_b(ub)) {
                    (true, true) => {
                        if ga > gb || (ga == gb && w_a <= w_b) {
                            heap_a.pop();
                            Some((ua, 0u8))
                        } else {
                            heap_b.pop();
                            Some((ub, 1u8))
                        }
                    }
                    (true, false) => {
                        heap_a.pop();
                        Some((ua, 0u8))
                    }
                    (false, true) => {
                        heap_b.pop();
                        Some((ub, 1u8))
                    }
                    (false, false) => {
                        if w_a >= w_b {
                            heap_a.pop();
                        } else {
                            heap_b.pop();
                        }
                        continue;
                    }
                },
                (Some((_, ua)), None) => {
                    heap_a.pop();
                    if allow_a(ua) {
                        Some((ua, 0u8))
                    } else {
                        continue;
                    }
                }
                (None, Some((_, ub))) => {
                    heap_b.pop();
                    if allow_b(ub) {
                        Some((ub, 1u8))
                    } else {
                        continue;
                    }
                }
                (None, None) => None,
            };

            let Some((u, to_side)) = choice else {
                break;
            };
            let other_side = 1 - to_side;
            let wu = u64::from(g.vwgt[u]);

            part[u] = to_side;
            locked[u] = pass_stamp;
            undo.push((u as u32, 2));
            w_s -= wu;
            if to_side == 0 {
                w_a += wu;
            } else {
                w_b += wu;
            }

            let u_start = g.xadj[u] as usize;
            let u_end = g.xadj[u + 1] as usize;
            for e in u_start..u_end {
                let v = g.adjncy[e] as usize;
                let pv = part[v];
                if pv == 2 {
                    if to_side == 0 {
                        ed_a[v] += wu;
                    } else {
                        ed_b[v] += wu;
                    }
                    if locked[v] != pass_stamp {
                        version[v] = version[v].wrapping_add(1);
                        let vw = i64::from(g.vwgt[v]);
                        let ver = version[v];
                        heap_a.push((vw - ed_b[v] as i64, v as u32, ver));
                        heap_b.push((vw - ed_a[v] as i64, v as u32, ver));
                    }
                } else if pv == other_side {
                    let wv = u64::from(g.vwgt[v]);
                    part[v] = 2;
                    if params.fm_pull_lock {
                        locked[v] = pass_stamp;
                    }
                    undo.push((v as u32, other_side));
                    sep_nodes.push(v as u32);
                    w_s += wv;
                    if other_side == 0 {
                        w_a -= wv;
                    } else {
                        w_b -= wv;
                    }
                    let mut ea_v = 0u64;
                    let mut eb_v = 0u64;
                    for &w_nb in &g.adjncy[g.xadj[v] as usize..g.xadj[v + 1] as usize] {
                        let wi = w_nb as usize;
                        match part[wi] {
                            0 => ea_v += u64::from(g.vwgt[wi]),
                            1 => eb_v += u64::from(g.vwgt[wi]),
                            _ => {
                                if other_side == 0 {
                                    ed_a[wi] -= wv;
                                } else {
                                    ed_b[wi] -= wv;
                                }
                                if locked[wi] != pass_stamp {
                                    version[wi] = version[wi].wrapping_add(1);
                                    let wwi = i64::from(g.vwgt[wi]);
                                    let ver = version[wi];
                                    heap_a.push((wwi - ed_b[wi] as i64, wi as u32, ver));
                                    heap_b.push((wwi - ed_a[wi] as i64, wi as u32, ver));
                                }
                            }
                        }
                    }
                    ed_a[v] = ea_v;
                    ed_b[v] = eb_v;
                    if !params.fm_pull_lock {
                        version[v] = version[v].wrapping_add(1);
                        let vw = i64::from(g.vwgt[v]);
                        let ver = version[v];
                        heap_a.push((vw - eb_v as i64, v as u32, ver));
                        heap_b.push((vw - ea_v as i64, v as u32, ver));
                    }
                }
            }

            let imbal = w_a.abs_diff(w_b);
            let balanced = w_a <= max_side_w && w_b <= max_side_w;
            if balanced && (w_s < best_ws || (w_s == best_ws && imbal < best_imbal)) {
                best_ws = w_s;
                best_imbal = imbal;
                best_undo_len = undo.len();
                bad_moves = 0;
            } else {
                bad_moves += 1;
                if bad_moves >= max_bad {
                    break;
                }
            }
        }

        if best_undo_len < undo.len() {
            for &(u, old_p) in undo[best_undo_len..].iter().rev() {
                let ui = u as usize;
                let cur_p = part[ui];
                let wu = u64::from(g.vwgt[ui]);
                match cur_p {
                    0 => w_a -= wu,
                    1 => w_b -= wu,
                    _ => w_s -= wu,
                }
                part[ui] = old_p;
                match old_p {
                    0 => w_a += wu,
                    1 => w_b += wu,
                    _ => w_s += wu,
                }
            }
            sep_nodes.retain(|&u| part[u as usize] == 2);
            for &(u, old_p) in &undo[best_undo_len..] {
                if old_p == 2 && part[u as usize] == 2 {
                    sep_nodes.push(u);
                }
            }
            sep_nodes.sort_unstable();
            sep_nodes.dedup();
            for &u in sep_nodes.iter() {
                compute_ed(u as usize, part, ed_a, ed_b);
            }
        }

        let idle = best_ws == start_ws && best_imbal >= start_imbal;
        if params.fm_one_sided {
            idle_passes = if idle { idle_passes + 1 } else { 0 };
            if idle_passes >= 2 {
                break;
            }
        } else if idle {
            break;
        }
    }
}

/// Compute the elimination tree of `P A P^T` in O(E * alpha(n)) using Liu's path-compressed
/// algorithm, then apply an iterative DFS postordering so `faer` merges maximal supernodes.
fn postorder_perm(g: &Graph, perm_fwd: &mut [u32], perm_inv: &mut [u32]) {
    let n = g.n;
    if n <= 2 {
        return;
    }
    let mut parent = vec![u32::MAX; n];
    let mut ancestor = vec![u32::MAX; n];

    for (k, &old_k) in perm_fwd.iter().enumerate() {
        let old_k = old_k as usize;
        for &old_nb in &g.adjncy[g.xadj[old_k] as usize..g.xadj[old_k + 1] as usize] {
            let mut i = perm_inv[old_nb as usize] as usize;
            if i >= k {
                continue;
            }
            while ancestor[i] != u32::MAX && ancestor[i] as usize != k {
                let next = ancestor[i] as usize;
                ancestor[i] = k as u32;
                i = next;
            }
            if ancestor[i] == u32::MAX {
                parent[i] = k as u32;
                ancestor[i] = k as u32;
            }
        }
    }

    let mut first_child = vec![u32::MAX; n];
    let mut next_sibling = vec![u32::MAX; n];
    let mut roots = Vec::new();
    for k in (0..n).rev() {
        let p = parent[k];
        if p == u32::MAX {
            roots.push(k as u32);
        } else {
            next_sibling[k] = first_child[p as usize];
            first_child[p as usize] = k as u32;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    for r in roots.into_iter().rev() {
        stack.push(r);
        while let Some(&top) = stack.last() {
            let c = first_child[top as usize];
            if c != u32::MAX {
                first_child[top as usize] = next_sibling[c as usize];
                stack.push(c);
            } else {
                stack.pop();
                post.push(top);
            }
        }
    }
    debug_assert_eq!(post.len(), n);

    let old_fwd = perm_fwd.to_vec();
    for (new_j, &old_new) in post.iter().enumerate() {
        let orig = old_fwd[old_new as usize];
        perm_fwd[new_j] = orig;
        perm_inv[orig as usize] = new_j as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upper-triangular CSR of a `side x side` 5-point grid, with every `gap`-th column of
    /// horizontal links cut (`gap == 0`: none) to make disconnected strips.
    fn grid(side: usize, gap: usize) -> (usize, Vec<usize>, Vec<usize>) {
        let mut row_ptr = vec![0usize];
        let mut col_idx = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let a = r * side + c;
                col_idx.push(a);
                if c + 1 < side && (gap == 0 || (c + 1) % gap != 0) {
                    col_idx.push(a + 1);
                }
                if r + 1 < side {
                    col_idx.push(a + side);
                }
                row_ptr.push(col_idx.len());
            }
        }
        (side * side, row_ptr, col_idx)
    }

    fn assert_bijection(n: usize, fwd: &[u32], inv: &[u32]) {
        assert_eq!(fwd.len(), n);
        assert_eq!(inv.len(), n);
        for i in 0..n {
            assert_eq!(inv[fwd[i] as usize] as usize, i);
            assert_eq!(fwd[inv[i] as usize] as usize, i);
        }
    }

    #[test]
    fn nested_dissection_produces_valid_bijection() {
        let (n, row_ptr, col_idx) = grid(40, 0);
        let (fwd, inv) = nested_dissection_order(
            n,
            &row_ptr,
            &col_idx,
            NdParams {
                leaf_size: 64,
                ..NdParams::legacy()
            },
        );
        assert_bijection(n, &fwd, &inv);
    }

    #[test]
    fn default_is_a_deterministic_bijection() {
        for gap in [0, 23] {
            let (n, row_ptr, col_idx) = grid(90, gap);
            let params = NdParams {
                leaf_size: 64,
                ..NdParams::default()
            };
            let (fwd, inv) = nested_dissection_order(n, &row_ptr, &col_idx, params);
            assert_bijection(n, &fwd, &inv);
            let again = nested_dissection_order(n, &row_ptr, &col_idx, params);
            assert_eq!((fwd, inv), again);
        }
    }

    #[test]
    fn separators_split_the_graph() {
        let (n, row_ptr, col_idx) = grid(120, 0);
        let g = build_symmetric_graph(n, &row_ptr, &col_idx);
        let one_sided = NdParams {
            fm_one_sided: true,
            ..NdParams::default()
        };
        for params in [NdParams::legacy(), NdParams::default(), one_sided] {
            let part = node_bisection(&g, &params);
            let (mut a, mut b, mut s) = (0usize, 0usize, 0usize);
            for (u, &pu) in part.iter().enumerate() {
                match pu {
                    0 => a += 1,
                    1 => b += 1,
                    _ => s += 1,
                }
                for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
                    assert!(pu == 2 || part[v as usize] == 2 || pu == part[v as usize]);
                }
            }
            assert!(a > 0 && b > 0, "both sides non-empty");
            // A 120 x 120 grid has a 120-vertex straight separator; allow a ragged one.
            assert!(s <= 3 * 120, "separator of {s} vertices");
            assert!(a.max(b) as f64 <= 0.6 * n as f64, "sides {a} / {b}");
        }
    }

    #[test]
    fn min_cover_separator_covers_every_cut_edge() {
        let (n, row_ptr, col_idx) = grid(30, 0);
        let g = build_symmetric_graph(n, &row_ptr, &col_idx);
        // A jagged split: side 0 is the cells left of a staircase.
        let mut part: Vec<u8> = (0..n).map(|u| u8::from(u % 30 > 10 + u / 60)).collect();
        fm_edge_refine(&g, &mut part, 0.55, 4);
        min_cover_separator(&g, &mut part);
        let mut s = 0;
        for (u, &pu) in part.iter().enumerate() {
            s += usize::from(pu == 2);
            for &v in &g.adjncy[g.xadj[u] as usize..g.xadj[u + 1] as usize] {
                assert!(pu == 2 || part[v as usize] == 2 || pu == part[v as usize]);
            }
        }
        assert!(s > 0 && s <= 60, "separator of {s} vertices");
    }

    #[test]
    fn overrides_parse() {
        let p = NdParams::legacy()
            .with_overrides("v2, leaf=256,frac=0.6,match=seq,init=node,limit=99,fm=1")
            .unwrap();
        assert_eq!(p.leaf_size, 256);
        assert_eq!(p.seps, NdParams::default().seps);
        assert!(!p.random_match && !p.edge_init && p.fm_one_sided);
        assert_eq!(p.fm_limit, 99);
        assert_eq!(
            NdParams::default().with_overrides("v1"),
            Some(NdParams::legacy())
        );
        assert!(NdParams::default().with_overrides("leaf=x").is_none());
        assert!(NdParams::default().with_overrides("frac=0.4").is_none());
        assert!(NdParams::default().with_overrides("bogus=1").is_none());
    }
}
