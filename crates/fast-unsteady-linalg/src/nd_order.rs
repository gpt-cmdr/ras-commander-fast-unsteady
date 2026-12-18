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
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NdParams {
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
}

impl Default for NdParams {
    fn default() -> Self {
        Self {
            leaf_size: 512,
            coarse_limit: 120,
            initial_trials: 4,
            fm_passes: 2,
            max_side_frac: 0.58,
            threads: 1,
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

    let part = multilevel_vertex_separator(g, params);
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

/// Multilevel vertex separator: coarsen -> multi-start GGGP -> uncoarsen + 2-sided vertex FM.
fn multilevel_vertex_separator(g: &Graph, params: &NdParams) -> Vec<u8> {
    let mut levels: Vec<(Graph, Vec<u32>)> = Vec::new();
    let mut cur: &Graph = g;
    let mut level_idx = 0usize;
    while cur.n > params.coarse_limit {
        let (coarse, cmap) = coarsen_hem(cur, level_idx & 1 == 1);
        level_idx += 1;
        let ratio = coarse.n as f64 / cur.n as f64;
        levels.push((coarse, cmap));
        cur = &levels.last().unwrap().0;
        if ratio > 0.85 {
            break;
        }
    }

    let mut work = RefineWork::new(g.n);
    let local_trials = if g.n >= 8192 {
        params.initial_trials
    } else {
        params.initial_trials.min(2)
    };
    let mut part = initial_bisect(cur, params, &mut work, local_trials);
    refine_vertex_separator(cur, &mut part, params, &mut work, params.fm_passes.max(2));

    for idx in (0..levels.len()).rev() {
        let parent: &Graph = if idx == 0 { g } else { &levels[idx - 1].0 };
        let cmap = &levels[idx].1;
        let mut fine_part = vec![0u8; parent.n];
        for (u, &cu) in cmap.iter().enumerate() {
            fine_part[u] = part[cu as usize];
        }
        let passes = if parent.n >= 4096 {
            params.fm_passes
        } else {
            1
        };
        refine_vertex_separator(parent, &mut fine_part, params, &mut work, passes);
        part = fine_part;
    }

    part
}

/// Heavy-Edge Matching coarsening with cache-friendly alternating sequential visit order.
fn coarsen_hem(g: &Graph, reverse: bool) -> (Graph, Vec<u32>) {
    let n = g.n;
    let mut cmap = vec![u32::MAX; n];

    let mut cn = 0u32;
    for step_i in 0..n {
        let u = if reverse { n - 1 - step_i } else { step_i };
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

    for _pass in 0..max_passes {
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
        let max_bad = (sep_nodes.len() / 2).clamp(16, 48);

        loop {
            let cand_a = loop {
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
                    locked[v] = pass_stamp;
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

        if best_ws == start_ws && best_imbal >= start_imbal {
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

    #[test]
    fn nested_dissection_produces_valid_bijection() {
        let side = 40usize;
        let n = side * side;
        let mut row_ptr = vec![0usize];
        let mut col_idx = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let a = r * side + c;
                col_idx.push(a);
                if c + 1 < side {
                    col_idx.push(a + 1);
                }
                if r + 1 < side {
                    col_idx.push(a + side);
                }
                row_ptr.push(col_idx.len());
            }
        }
        let (fwd, inv) = nested_dissection_order(
            n,
            &row_ptr,
            &col_idx,
            NdParams {
                leaf_size: 64,
                ..Default::default()
            },
        );
        assert_eq!(fwd.len(), n);
        assert_eq!(inv.len(), n);
        for i in 0..n {
            assert_eq!(inv[fwd[i] as usize] as usize, i);
            assert_eq!(fwd[inv[i] as usize] as usize, i);
        }
    }
}
