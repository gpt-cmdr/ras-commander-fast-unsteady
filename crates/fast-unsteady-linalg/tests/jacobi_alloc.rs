//! Keep this the only test in its process so the allocator counts the worker pool too.
use fast_unsteady_linalg::jacobi::{JacobiOptions, JacobiPcgSolver};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: Counting = Counting;

// SAFETY: forwards the original layout and pointer to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: unchanged allocator contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: unchanged allocator contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn warmed_pressure_solves_allocate_nothing() {
    let n = 24577;
    let mut row_ptr = vec![0];
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        col_idx.push(i);
        values.push(4.0);
        if i + 1 < n {
            col_idx.push(i + 1);
            values.push(-1.0);
        }
        row_ptr.push(values.len());
    }
    let a = CsrMatrix {
        pattern: CsrPattern {
            n,
            row_ptr,
            col_idx,
        },
        values,
    };
    let rhs: Vec<_> = (0..n).map(|i| (i % 11) as f64).collect();
    let mut x = vec![0.0; n];
    for threads in [1, 2] {
        let mut solver = JacobiPcgSolver::new(
            JacobiOptions {
                threads,
                ..Default::default()
            },
            Box::new(|| panic!("unexpected fallback")),
        );
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &rhs, &mut x).unwrap();
        let start = ALLOCATIONS.load(Relaxed);
        for _ in 0..3 {
            solver.factor_solve(&a, &rhs, &mut x).unwrap();
        }
        let allocations = ALLOCATIONS.load(Relaxed) - start;
        assert_eq!(allocations, 0, "{threads} threads");
        assert!(solver.last_iterations() > 5);
    }
}
