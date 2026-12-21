### VRAM-resident backend: exact RTZ smoother weights without a directed-rounding division

- Under `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1`, the RTZ Q0.16 smoother weights
  `floor(65536 |a_ij| / a_ii)` are now formed from one round-to-nearest reciprocal per row
  instead of one `__ddiv_rd` division per entry. The product is accepted when its fraction is at
  least `2^-30` from an integer, and is otherwise corrected with the exact sign of one fused
  multiply-add per step, so every stored weight is still the exact floor and strict results are
  bitwise unchanged. The device kernels and the host twin share the code and store bit-identical
  weights. The host form also no longer stores 65535 when `65536 |a_ij|` overflows while
  `|a_ij| / a_ii` is small. The default (`CERT_STRICT` unset or `0`) keeps the reciprocal
  product of the ensemble branch and computes no per-row reciprocal.
- `cuda/test_cert_rtz.cu` checks the floor against an independent `__ddiv_rd` reference on the
  2x2 counterexample, 500,000 boundary quotients and 120,000 adversarial values, and times the
  refresh kernel against the per-entry `__ddiv_rd` form.
