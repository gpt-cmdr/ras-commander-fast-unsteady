//! Fixed-exponent power for positive binary32 hydraulic radii.

const TWO_THIRDS: f32 = 2.0 / 3.0;
const BUCKETS: [(f64, f64); 16] = [
    (0.9696969696969697, 1.020726307141452),
    (0.9142857142857143, 1.0615620345411725),
    (0.8648648648648649, 1.1016268143886854),
    (0.8205128205128205, 1.140975767627578),
    (0.7804878048780488, 1.179657467070347),
    (0.7441860465116279, 1.2177149951773787),
    (0.7111111111111111, 1.2551867899062044),
    (0.6808510638297872, 1.2921073285945979),
    (0.6530612244897959, 1.3285076864421324),
    (0.6274509803921569, 1.3644159967483656),
    (0.6037735849056604, 1.3998578333525122),
    (0.5818181818181818, 1.4348565308558476),
    (0.5614035087719298, 1.4694334546358807),
    (0.5423728813559322, 1.5036082300044598),
    (0.5245901639344263, 1.5373989378628272),
    (0.5079365079365079, 1.5708222826862448),
];

/// Evaluate x^p for p = f32(2/3), including the binary32 exponent's rounding bias.
#[inline]
pub(crate) fn two_thirds(x: f32) -> f32 {
    if !(x > 0.0 && x.is_finite()) {
        return f64::from(x).powf(f64::from(TWO_THIRDS)) as f32;
    }
    // Decompose x = 2^e * m, 1 <= m < 2. Promotion also normalizes f32 subnormals.
    let bits = f64::from(x).to_bits();
    let exponent = ((bits >> 52) as i32) - 1023;
    let frac = bits & ((1 << 52) - 1);
    let mantissa = f64::from_bits(frac | (1023 << 52));

    // e = 3q + r, 0 <= r < 3. The bias makes division unsigned and avoids a sign branch.
    let biased = (exponent + 150) as u32;
    let quotient = (biased / 3) as i32 - 50;
    let remainder = biased % 3;
    let scale = f64::from_bits(((1023 + 2 * quotient) as u64) << 52);
    let factor = [1.0, 1.587_401_073_829_247_4, 2.519_842_169_194_248][remainder as usize];
    // exp(q * (3p - 2) * ln(2)), with |q * (3p - 2) * ln(2)| < 2.1e-6.
    let bias = f64::from(quotient) * 4.131_479_147_433_908_5e-8;
    let correction = 1.0 + bias * (1.0 + 0.5 * bias);

    // Each bucket stores (1/c, c^p) for its center c. Apply the binomial series for
    // (1 + z)^p through degree 7, where z = m/c - 1 and |z| <= 1/33.
    let (reciprocal, center_power) = BUCKETS[(frac >> 48) as usize];
    let z = mantissa * reciprocal - 1.0;
    let z2 = z * z;
    let even = 1.0
        + z2 * (-0.11111110779974176 + z2 * (-0.028806582829098613 + z2 * -0.013869836030709922));
    let odd = 0.6666666865348816
        + z2 * (0.04938271384180321 + z2 * (0.019204388438265333 + z2 * 0.010567494079269147));
    let approx = ((even + z * odd) * center_power) * (factor * correction) * scale;

    // Positive f32 inputs give normal f32 outputs. The rounding midpoint is where the bottom
    // 29 mantissa bits equal 2^28. Use the promoted power when the approximation is close
    // enough that its error could affect rounding. The 512 f64-ulp guard covers the series
    // truncation (less than 8e-15 relative) and the rounding in the f64 operations above.
    let discarded = approx.to_bits() & ((1 << 29) - 1);
    if discarded.abs_diff(1 << 28) <= 512 {
        return f64::from(x).powf(f64::from(TWO_THIRDS)) as f32;
    }
    approx as f32
}
