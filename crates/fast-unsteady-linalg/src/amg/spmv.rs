//! Row-wise FP64 product and residual. Isolated (often dry) cells have
//! no stored neighbours. Equal CSR endpoints prove a whole block is
//! diagonal, without looking at each row. Mixed blocks keep CSR order.
use super::SymCsr;

impl SymCsr {
    #[inline]
    fn scalar_rows(&self, start: usize, x: &[f64], b: Option<&[f64]>, out: &mut [f64]) {
        for (offset, dst) in out.iter_mut().enumerate() {
            let i = start + offset;
            let mut sum = self.diag[i] * x[i];
            for k in self.row_ptr[i] as usize..self.row_ptr[i + 1] as usize {
                sum += self.off_val[k] * x[self.col_idx[k] as usize];
            }
            *dst = b.map_or(sum, |rhs| rhs[i] - sum);
        }
    }

    pub(super) fn product(&self, start: usize, x: &[f64], b: Option<&[f64]>, out: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if out.len() >= 64 {
            // SAFETY: width is capped by runtime feature detection. Each
            // kernel checks the slice lengths before using vector loads.
            match width() {
                #[cfg(stable_avx512)]
                8 => return unsafe { self.rows512(start, x, b, out) },
                4 => return unsafe { self.rows256(start, x, b, out) },
                _ => {}
            }
        }
        self.scalar_rows(start, x, b, out)
    }
}

#[cfg(target_arch = "x86_64")]
fn width() -> usize {
    static WIDTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIDTH.get_or_init(|| {
        let cap = std::env::var("FAST_UNSTEADY_AMG_SIMD").unwrap_or_default();
        if cap == "base" {
            return 1;
        }
        #[cfg(stable_avx512)]
        if cap != "avx2" && is_x86_feature_detected!("avx512f") {
            return 8;
        }
        if is_x86_feature_detected!("avx2") {
            4
        } else {
            1
        }
    })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    macro_rules! kernel {
        ($(#[$attr:meta])* $name:ident,$feature:literal,$n:literal,$load:ident,$mul:ident,$sub:ident,$store:ident) => {
            $(#[$attr])*
            #[target_feature(enable=$feature)]
            pub(super) unsafe fn $name(
                &self,
                start: usize,
                x: &[f64],
                b: Option<&[f64]>,
                out: &mut [f64],
            ) {
                let end = start.checked_add(out.len()).unwrap();
                assert!(
                    end <= self.diag.len() && end <= x.len() && b.is_none_or(|v| end <= v.len())
                );
                let mut rows = out.chunks_exact_mut($n);
                let mut i = start;
                for dst in &mut rows {
                    if self.row_ptr[i] == self.row_ptr[i + $n] {
                        // SAFETY: all inputs cover start..end, dst is one complete
                        // disjoint vector, and no alignment is required.
                        unsafe {
                            let value =
                                $mul($load(self.diag.as_ptr().add(i)), $load(x.as_ptr().add(i)));
                            let result = match b {
                                Some(rhs) => $sub($load(rhs.as_ptr().add(i)), value),
                                None => value,
                            };
                            $store(dst.as_mut_ptr(), result);
                        }
                    } else {
                        self.scalar_rows(i, x, b, dst);
                    }
                    i += $n;
                }
                self.scalar_rows(i, x, b, rows.into_remainder());
            }
        };
    }

    impl SymCsr {
        kernel!(
            rows256,
            "avx2",
            4,
            _mm256_loadu_pd,
            _mm256_mul_pd,
            _mm256_sub_pd,
            _mm256_storeu_pd
        );
        #[cfg(stable_avx512)]
        kernel!(
            #[clippy::msrv = "1.89.0"] // Only compiled with stable_avx512 (build.rs).
            rows512,
            "avx512f",
            8,
            _mm512_loadu_pd,
            _mm512_mul_pd,
            _mm512_sub_pd,
            _mm512_storeu_pd
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn widths_match_ordered_scalar_for_mixed_rows_offsets_and_tails() {
        let mut a = super::super::tests::poisson_2d(13, 0.2);
        // Leave some wet rows on both sides of a long isolated run.
        for i in 0..a.pattern.n {
            for k in a.pattern.row_ptr[i] + 1..a.pattern.row_ptr[i + 1] {
                if (21..130).contains(&i) {
                    a.values[k] = 0.0
                }
            }
        }
        let a = SymCsr::from_upper(&a).unwrap();
        let x: Vec<_> = (0..a.n)
            .map(|i| {
                if i % 7 == 0 {
                    -0.0
                } else {
                    (i as f64 - 17.0) / 31.0
                }
            })
            .collect();
        let b: Vec<_> = x.iter().map(|v| v * 3.9).collect();
        for start in 0..8 {
            for rhs in [None, Some(&b[..])] {
                let mut expected = vec![0.; a.n - start];
                a.scalar_rows(start, &x, rhs, &mut expected);
                let mut got = expected.clone();
                let check = |got: &[f64]| {
                    assert!(
                        expected
                            .iter()
                            .zip(got)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    )
                };
                if is_x86_feature_detected!("avx2") {
                    got.fill(f64::NAN);
                    // SAFETY: checked above.
                    unsafe { a.rows256(start, &x, rhs, &mut got) }
                    check(&got);
                }
                #[cfg(stable_avx512)]
                if is_x86_feature_detected!("avx512f") {
                    got.fill(f64::NAN);
                    // SAFETY: checked above.
                    unsafe { a.rows512(start, &x, rhs, &mut got) }
                    check(&got);
                }
            }
        }
    }
}
