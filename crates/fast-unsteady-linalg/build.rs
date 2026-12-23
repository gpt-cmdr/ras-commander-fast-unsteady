// AVX-512F target features and intrinsics became stable in Rust 1.89.
// Keep the portable and AVX2 paths on the workspace's minimum toolchain.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(stable_avx512)");
    let version = std::process::Command::new(std::env::var_os("RUSTC").unwrap())
        .arg("--version")
        .output()
        .expect("rustc --version");
    let version = String::from_utf8_lossy(&version.stdout);
    if let Some(release) = version.split_whitespace().nth(1) {
        let mut parts = release.split('.');
        let major = parts.next().and_then(|s| s.parse::<u32>().ok());
        let minor = parts.next().and_then(|s| s.parse::<u32>().ok());
        if (major, minor) >= (Some(1), Some(89)) {
            println!("cargo:rustc-cfg=stable_avx512");
        }
    }
}
