//! Scoped flush of subnormal numbers (x86-64 SSE flush-to-zero and denormals-are-zero).
//!
//! An x86 floating-point instruction with a subnormal operand or result (magnitude below
//! 2.2e-308) takes about a hundred cycles longer. The Cholesky factor of a mesh with nearly dry
//! cells holds a few tenths of a percent of such entries, and then costs more than twice the
//! time of the same factorization without them. Inside a [`Scope`] the calling thread, and the
//! other threads of its rayon pool when the work is threaded, treat subnormals as zero; the
//! previous mode returns when the scope ends, so no other code is affected. Other targets run
//! unchanged.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::cell::Cell;

    /// Flush-to-zero (bit 15) and denormals-are-zero (bit 6) of the SSE control register.
    const FTZ_DAZ: u32 = 0x8040;

    thread_local! {
        /// The control register of this thread before `enter`.
        static PRIOR: Cell<u32> = const { Cell::new(0) };
    }

    fn read() -> u32 {
        let mut v = 0u32;
        // SAFETY: stores the control register to a live local.
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut v, options(nostack)) };
        v
    }

    fn write(v: u32) {
        // SAFETY: loads a control word read from the register, with only the two mode bits added.
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const v, options(nostack)) };
    }

    #[inline(never)]
    pub fn enter() {
        let v = read();
        PRIOR.set(v);
        write(v | FTZ_DAZ);
    }

    #[inline(never)]
    pub fn leave() {
        write(PRIOR.get());
    }
}

/// While alive, subnormal numbers are flushed to zero on this thread and, for threaded work,
/// on every thread of the current rayon pool.
pub struct Scope {
    /// The mode was turned on and must be turned off.
    active: bool,
    /// The other threads of the pool were switched too.
    pool: bool,
    /// The calling thread is one of them, so the pool switch covered it.
    covered: bool,
}

impl Scope {
    /// `enabled` false makes a scope that does nothing. `threaded` says the work runs on the
    /// rayon pool (threads above one, with `faer-parallel`).
    pub fn new(enabled: bool, threaded: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        if enabled {
            #[cfg(feature = "faer-parallel")]
            let (pool, covered) = if threaded {
                let covered = rayon::current_thread_index().is_some();
                rayon::broadcast(|_| x86::enter());
                (true, covered)
            } else {
                (false, false)
            };
            #[cfg(not(feature = "faer-parallel"))]
            let (pool, covered) = (false, false);
            if !covered {
                x86::enter();
            }
            return Self {
                active: true,
                pool,
                covered,
            };
        }
        let _ = (enabled, threaded);
        Self {
            active: false,
            pool: false,
            covered: false,
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(feature = "faer-parallel")]
            if self.pool {
                rayon::broadcast(|_| x86::leave());
            }
            if !self.covered {
                x86::leave();
            }
        }
        let _ = (self.pool, self.covered);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::Scope;
    use std::hint::black_box;

    /// A subnormal operand reads as zero.
    fn flushed() -> bool {
        black_box(1e-310_f64) * black_box(1.0) == 0.0
    }

    #[test]
    fn the_mode_holds_in_the_scope_and_ends_with_it() {
        assert!(!flushed());
        {
            let _scope = Scope::new(true, false);
            assert!(flushed());
        }
        assert!(!flushed());
        let _off = Scope::new(false, false);
        assert!(!flushed());
    }

    #[cfg(feature = "faer-parallel")]
    #[test]
    fn the_mode_holds_on_every_pool_thread() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        // The scope opens on a pool thread, as the engines' solves do.
        pool.install(|| {
            {
                let _scope = Scope::new(true, true);
                assert!(flushed());
                let on_pool = rayon::broadcast(|_| flushed());
                assert!(on_pool.iter().all(|&f| f), "{on_pool:?}");
            }
            assert!(!flushed());
            assert!(rayon::broadcast(|_| flushed()).iter().all(|&f| !f));
        });
    }
}
