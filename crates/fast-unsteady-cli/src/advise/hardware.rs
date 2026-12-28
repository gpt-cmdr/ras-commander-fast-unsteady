//! The machines `advise` predicts for: a table of rented ones, and this one as it finds it.

use super::model::CCD_CORES;
use super::process::run_within;
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq)]
pub enum Processor {
    Cpu {
        cores: usize,
        /// Memory bandwidth of the whole machine and the most one core reaches, GB/s.
        bandwidth: f64,
        core_bandwidth: f64,
        /// Time of its cores for the same arithmetic, against the Genoa cores of the fit.
        core_time: f64,
    },
    Gpu {
        vcpus: f64,
        /// Memory bandwidth, GB/s.
        bandwidth: f64,
        vram_gib: f64,
        /// Time of its host for the solver's part there, against the GTX 1660 Ti's (W-1370P).
        host: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hardware {
    pub name: String,
    pub description: String,
    /// `None` for a machine with no price given.
    pub usd_per_hour: Option<f64>,
    /// `None` when unknown: no memory limit then applies.
    pub host_gib: Option<f64>,
    pub processor: Processor,
    /// Runs of this engine on such a machine are among those the constants were fitted to.
    pub measured: bool,
    /// The machine `advise` runs on.
    pub local: bool,
}

impl Hardware {
    pub fn is_cpu(&self) -> bool {
        matches!(self.processor, Processor::Cpu { .. })
    }
}

/// The names of this machine: its cores and its first GPU.
pub const LOCAL_CPU: &str = "local-cpu";
pub const LOCAL_GPU: &str = "local-gpu";
/// `--hardware local` names both.
pub const LOCAL: &str = "local";
pub const CATALOG_NAMES: [&str; 8] = [
    "e5-32c",
    "x9-32c",
    "rtx6000",
    "a10",
    "a100",
    "h100",
    "w1370p",
    "gtx1660ti",
];

/// List prices of 2026-12, whole instances. The last two are office machines without a price:
/// they are in the table only when asked for by name.
pub fn catalog() -> Vec<Hardware> {
    let cpu =
        |name: &str, description: &str, usd, bandwidth, core_bandwidth, core_time, measured| {
            Hardware {
                name: name.into(),
                description: description.into(),
                usd_per_hour: Some(usd),
                host_gib: Some(128.0),
                processor: Processor::Cpu {
                    cores: 32,
                    bandwidth,
                    core_bandwidth,
                    core_time,
                },
                measured,
                local: false,
            }
        };
    let gpu = |name: &str, description: &str, usd, host_gib, gpu: [f64; 4]| Hardware {
        name: name.into(),
        description: description.into(),
        usd_per_hour: Some(usd),
        host_gib: Some(host_gib),
        processor: Processor::Gpu {
            vcpus: gpu[0],
            bandwidth: gpu[1],
            vram_gib: gpu[2],
            host: gpu[3],
        },
        measured: true,
        local: false,
    };
    vec![
        cpu(
            CATALOG_NAMES[0],
            "OCI VM.Standard.E5.Flex, 32 Genoa cores, 128 GB",
            1.216,
            280.0,
            35.0,
            1.0,
            true,
        ),
        cpu(
            CATALOG_NAMES[1],
            "OCI VM.Standard3.Flex, 32 Ice Lake cores, 128 GB",
            1.472,
            160.0,
            14.0,
            1.0,
            false,
        ),
        gpu(
            CATALOG_NAMES[2],
            "Quadro RTX 6000 24 GB, 14 vCPU",
            0.69,
            46.0,
            [14.0, 672.0, 24.0, 1.63],
        ),
        gpu(
            CATALOG_NAMES[3],
            "A10 24 GB, 30 vCPU",
            1.29,
            200.0,
            [30.0, 600.0, 24.0, 0.935],
        ),
        gpu(
            CATALOG_NAMES[4],
            "A100 40 GB, 30 vCPU",
            1.99,
            200.0,
            [30.0, 1555.0, 40.0, 1.19],
        ),
        gpu(
            CATALOG_NAMES[5],
            "H100 PCIe 80 GB, 26 vCPU",
            3.79,
            200.0,
            [26.0, 2000.0, 80.0, 1.39],
        ),
        Hardware {
            name: CATALOG_NAMES[6].into(),
            description: "Xeon W-1370P workstation, 8 cores, 64 GB".into(),
            usd_per_hour: None,
            host_gib: Some(62.0),
            processor: Processor::Cpu {
                cores: 8,
                bandwidth: 40.0,
                core_bandwidth: 14.0,
                core_time: 0.923,
            },
            measured: true,
            local: false,
        },
        Hardware {
            name: CATALOG_NAMES[7].into(),
            description: "GeForce GTX 1660 Ti 6 GB, 8 host cores".into(),
            usd_per_hour: None,
            host_gib: Some(62.0),
            processor: Processor::Gpu {
                vcpus: 8.0,
                bandwidth: 288.0,
                vram_gib: 6.0,
                host: 1.0,
            },
            measured: true,
            local: false,
        },
    ]
}

/// The memory bandwidth (GB/s) of a GPU by its driver name: the data sheet's.
fn gpu_bandwidth(name: &str) -> Option<f64> {
    // The longer of two names that contain each other comes first.
    const BANDWIDTHS: [(&str, f64); 34] = [
        ("H200", 4800.0),
        ("H100 PCIe", 2000.0),
        ("H100", 3350.0),
        ("A100-SXM4-80GB", 2039.0),
        ("A100 80GB", 1935.0),
        ("A100", 1555.0),
        ("L40S", 864.0),
        ("L4", 300.0),
        ("A10G", 600.0),
        ("A10", 600.0),
        ("V100", 900.0),
        ("T4", 320.0),
        ("Quadro RTX 6000", 672.0),
        ("RTX 6000 Ada", 960.0),
        ("RTX A6000", 768.0),
        ("RTX A5000", 768.0),
        ("RTX A4000", 448.0),
        ("RTX A2000", 288.0),
        ("P2200", 200.0),
        ("P2000", 140.0),
        ("P4000", 243.0),
        ("P5000", 288.0),
        ("GTX 1660 Ti", 288.0),
        ("GTX 1660", 192.0),
        ("GTX 1080 Ti", 484.0),
        ("RTX 2080 Ti", 616.0),
        ("RTX 3060", 360.0),
        ("RTX 3080", 760.0),
        ("RTX 3090", 936.0),
        ("RTX 4070", 504.0),
        ("RTX 4080", 717.0),
        ("RTX 4090", 1008.0),
        ("RTX 5080", 960.0),
        ("RTX 5090", 1792.0),
    ];
    let known = BANDWIDTHS.iter().find(|(part, _)| name.contains(part));
    known.map(|&(_, bandwidth)| bandwidth)
}

/// The total of `/proc/meminfo`, as GiB.
#[cfg(any(not(windows), test))]
fn memory_gib(meminfo: &str) -> Option<f64> {
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / f64::from(1 << 20))
}

/// This machine's memory, GiB.
#[cfg(not(windows))]
pub(crate) fn local_memory_gib() -> Option<f64> {
    memory_gib(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// This machine's memory, GiB.
#[allow(clippy::unnecessary_lazy_evaluations)]
#[cfg(windows)]
pub(crate) fn local_memory_gib() -> Option<f64> {
    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        /// Physical, page-file and virtual memory: the total and what is free.
        bytes: [[u64; 2]; 3],
        extended: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: u32::try_from(size_of::<MemoryStatus>()).ok()?,
        ..MemoryStatus::default()
    };
    // SAFETY: `status` has the layout of `MEMORYSTATUSEX` and says how long it is.
    let read = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    let total = status.bytes[0][0];
    (read && total > 0).then(|| total as f64 / (1u64 << 30) as f64)
}

/// The processor's name and its physical cores, from `/proc/cpuinfo`.
fn processor(cpuinfo: &str) -> (Option<String>, usize) {
    let value = |line: &str| line.split_once(':').map(|(_, v)| v.trim().to_owned());
    let mut name = None;
    let mut socket = String::new();
    let mut cores = std::collections::BTreeSet::new();
    for line in cpuinfo.lines() {
        if line.starts_with("model name") {
            name = name.or_else(|| value(line));
        } else if line.starts_with("physical id") {
            socket = value(line).unwrap_or_default();
        } else if line.starts_with("core id") {
            cores.insert((socket.clone(), value(line)));
        }
    }
    (name, cores.len())
}

/// GB/s of `a = b + s c` on `threads` threads, the best of three passes over arrays past the
/// caches.
fn triad(threads: usize) -> f64 {
    const LENGTH: usize = 6 << 20;
    let mut arrays: Vec<_> = (0..threads)
        .map(|_| {
            (
                vec![0.0_f64; LENGTH],
                vec![1.0_f64; LENGTH],
                vec![2.0_f64; LENGTH],
            )
        })
        .collect();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let started = Instant::now();
        std::thread::scope(|scope| {
            for (a, b, c) in &mut arrays {
                scope.spawn(move || {
                    for ((a, b), c) in a.iter_mut().zip(b.iter()).zip(c.iter()) {
                        *a = b + 3.0 * c;
                    }
                    std::hint::black_box(&a[LENGTH / 2]);
                });
            }
        });
        best = best.min(started.elapsed().as_secs_f64());
    }
    (threads * LENGTH * 24) as f64 / best / 1e9
}

/// This machine's cores, measured in a fraction of a second.
pub fn local_cpu(usd_per_hour: Option<f64>) -> Hardware {
    let read = |path| std::fs::read_to_string(path).unwrap_or_default();
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let (name, physical) = processor(&read("/proc/cpuinfo"));
    // An affinity mask or a container may leave fewer than the machine has.
    let cores = if physical == 0 {
        available
    } else {
        physical.min(available)
    };
    let host_gib = local_memory_gib();
    let (bandwidth, core_bandwidth) = (triad(cores), triad(1));
    Hardware {
        name: LOCAL_CPU.into(),
        description: format!(
            "{}, {cores} cores, {}, {bandwidth:.0} GB/s measured",
            name.as_deref().unwrap_or("this machine"),
            host_gib.map_or("memory unknown".into(), |gib| format!("{gib:.0} GiB")),
        ),
        usd_per_hour,
        host_gib,
        processor: Processor::Cpu {
            cores,
            bandwidth: bandwidth.max(core_bandwidth),
            core_bandwidth,
            core_time: 1.0,
        },
        measured: false,
        local: true,
    }
}

/// A GPU as its driver names it.
#[derive(Debug, Clone, PartialEq)]
struct Card {
    name: String,
    vram_gib: f64,
    bandwidth: f64,
}

/// The card `nvidia-smi` lists first.
fn listed_card(csv: &str) -> Result<Card, String> {
    let line = csv.lines().next().unwrap_or_default().trim();
    let fields = line.rsplit_once(',').and_then(|(name, mib)| {
        let mib: f64 = mib.trim().parse().ok()?;
        Some((name.trim(), mib / 1024.0))
    });
    let (name, vram_gib) = fields.ok_or_else(|| match line {
        "" => "nvidia-smi names no GPU".to_owned(),
        line => format!("nvidia-smi names no GPU but says {line:?}"),
    })?;
    let bandwidth = gpu_bandwidth(name)
        .ok_or_else(|| format!("the memory bandwidth of {name:?} is not in the table"))?;
    Ok(Card {
        name: name.to_owned(),
        vram_gib,
        bandwidth,
    })
}

/// This machine's first card. `nvidia-smi` is asked once and given `LISTING`: with a driver that
/// hangs it never answers.
fn local_card() -> Result<Card, String> {
    /// A cold driver takes a few seconds.
    const LISTING: Duration = Duration::from_secs(15);
    static CARD: OnceLock<Result<Card, String>> = OnceLock::new();
    let ask = || {
        let mut query = Command::new("nvidia-smi");
        query.args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]);
        let answer = run_within(&mut query, LISTING).map_err(|e| format!("nvidia-smi: {e}"))?;
        if answer.status.is_none() {
            let limit = LISTING.as_secs();
            return Err(format!("nvidia-smi gave no answer within {limit} s"));
        }
        listed_card(&String::from_utf8_lossy(&answer.stdout))
    };
    CARD.get_or_init(ask).clone()
}

/// The memory bandwidth (GB/s) of this machine's first GPU.
pub fn local_gpu_bandwidth() -> Result<f64, String> {
    Ok(local_card()?.bandwidth)
}

/// This machine's first GPU, or why there is none to predict for.
pub fn local_gpu(cpu: &Hardware, usd_per_hour: Option<f64>) -> Result<Hardware, String> {
    let Card {
        name,
        vram_gib,
        bandwidth,
    } = local_card()?;
    let cores = match cpu.processor {
        Processor::Cpu { cores, .. } => cores,
        Processor::Gpu { vcpus, .. } => vcpus as usize,
    };
    Ok(Hardware {
        name: LOCAL_GPU.into(),
        description: format!("{name} {vram_gib:.0} GiB, {bandwidth:.0} GB/s, {cores} host cores"),
        usd_per_hour,
        host_gib: cpu.host_gib,
        processor: Processor::Gpu {
            vcpus: cores.min(CCD_CORES * 4) as f64,
            bandwidth,
            vram_gib,
            host: 1.0,
        },
        measured: false,
        local: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_is_in_the_order_of_its_names() {
        let names: Vec<_> = catalog().into_iter().map(|h| h.name).collect();
        assert_eq!(names, CATALOG_NAMES);
    }

    #[test]
    fn a_gpu_is_known_by_its_driver_name() {
        for (name, bandwidth) in [
            ("NVIDIA A10", Some(600.0)),
            ("NVIDIA A100-SXM4-40GB", Some(1555.0)),
            ("NVIDIA H100 PCIe", Some(2000.0)),
            ("NVIDIA GeForce GTX 1660 Ti", Some(288.0)),
            ("Quadro P2200", Some(200.0)),
            ("Quadro RTX 6000", Some(672.0)),
            ("Matrox G200", None),
        ] {
            assert_eq!(gpu_bandwidth(name), bandwidth, "{name}");
        }
    }

    #[test]
    fn hyperthreads_are_not_cores() {
        let thread =
            |core| format!("model name\t: Xeon\nphysical id\t: 0\ncore id\t\t: {core}\n\n");
        let cpuinfo: String = [0, 1, 0, 1].into_iter().map(thread).collect();
        assert_eq!(processor(&cpuinfo), (Some("Xeon".into()), 2));
        assert_eq!(processor(""), (None, 0));
        assert_eq!(memory_gib("MemTotal:       67108864 kB\n"), Some(64.0));
        assert_eq!(memory_gib(""), None);
    }

    #[test]
    fn this_machine_has_a_core_and_a_bandwidth() {
        let local = local_cpu(None);
        let Processor::Cpu {
            cores, bandwidth, ..
        } = local.processor
        else {
            panic!("a CPU");
        };
        assert!(cores >= 1 && bandwidth > 0.1);
        assert!(local.host_gib.is_some_and(|gib| gib > 0.5 && gib < 1e5));
    }

    #[test]
    fn a_listing_without_a_card_says_what_it_said() {
        let card = listed_card("Quadro P2200, 5120\nOther, 1\n").unwrap();
        assert_eq!((card.vram_gib, card.bandwidth), (5.0, 200.0));
        assert_eq!(listed_card("").unwrap_err(), "nvidia-smi names no GPU");
        let failed = listed_card("NVIDIA-SMI has failed because of the driver").unwrap_err();
        assert!(failed.contains("has failed"), "{failed}");
        let unknown = listed_card("Matrox G200, 16").unwrap_err();
        assert!(unknown.contains("not in the table"), "{unknown}");
    }
}
