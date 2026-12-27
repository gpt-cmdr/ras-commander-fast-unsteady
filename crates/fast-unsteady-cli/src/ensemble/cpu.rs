//! Each lane binds its own calling thread before it creates any solver threads.
//! New Linux threads inherit that mask. No change to the main thread or the process environment.
use super::{MAX_STORMS, STORM_STACK_BYTES, StormRun};
use fast_unsteady_bundle::pool::Pool;
use std::sync::Arc;

#[derive(Debug, Default)]
pub(crate) struct Options {
    pub workers: Option<usize>,
    pub threads: Option<usize>,
    pub pin: Option<String>,
}

#[derive(Debug, PartialEq, serde::Serialize)]
pub(crate) struct Packing {
    threads_per_worker: usize,
    /// Empty masks mean no affinity, including the portable fallback.
    masks: Vec<Vec<usize>>,
}

impl Options {
    pub fn is_set(&self) -> bool {
        self.workers.is_some() || self.threads.is_some() || self.pin.is_some()
    }

    /// Takes the value of `flag` when it is one of these options.
    pub fn take(
        &mut self,
        flag: &str,
        value: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        let mut count = |what: &str| {
            let v = value()?;
            v.parse()
                .map_err(|_| format!("{what} needs a positive integer, got {v}"))
        };
        match flag {
            "--cpu-workers" => self.workers = Some(count(flag)?),
            "--cpu-threads-per-worker" => self.threads = Some(count(flag)?),
            "--cpu-pin" => self.pin = Some(value()?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn finish(
        self,
        storms: usize,
        concurrent: bool,
        gpu: bool,
        rest: &mut Vec<String>,
    ) -> Result<Option<Packing>, String> {
        if !self.is_set() {
            return Ok(None);
        }
        let args = crate::parse(rest)?;
        if gpu
            || args
                .backend
                .as_deref()
                .is_some_and(|s| s.starts_with("gpu"))
            || args.vram_flag.is_some()
        {
            return Err("CPU worker options cannot be combined with GPU options".into());
        }
        let workers = self.workers.unwrap_or(if concurrent { storms } else { 1 });
        if !(1..=MAX_STORMS).contains(&workers) || (!concurrent && workers != 1) {
            return Err(format!(
                "--cpu-workers requires 1..={MAX_STORMS} (1 in sequential mode)"
            ));
        }
        let workers = workers.min(storms);
        let threads = self.threads.unwrap_or(args.threads);
        if threads == 0 || threads > rayon::max_num_threads() {
            return Err("invalid --cpu-threads-per-worker count".into());
        }
        if rest.iter().any(|f| f == "--threads") {
            if threads != args.threads {
                return Err("--threads and --cpu-threads-per-worker disagree".into());
            }
        } else {
            rest.extend(["--threads".into(), threads.to_string()]);
        }
        if args.faer_threads.is_some_and(|n| n > threads) {
            return Err("--faer-threads exceeds threads per worker".into());
        }
        if args.backend.as_deref() == Some("faer")
            && cfg!(feature = "faer-parallel")
            && args.faer_threads.is_none()
        {
            rest.extend(["--faer-threads".into(), threads.to_string()]);
        }
        if args.backend.as_deref().is_none_or(|s| s == "mkl")
            && crate::mkl_thread_request(threads, std::env::var(crate::MKL_THREADS_ENV).ok())?
                > threads
        {
            return Err("FAST_UNSTEADY_MKL_THREADS exceeds threads per worker".into());
        }
        if args.backend.as_deref() == Some("amg") {
            let options =
                crate::solver_env::amg_options(&fast_unsteady_linalg::settings::process_env)
                    .map_err(|e| e.detail)?;
            if options.threads == 0 || options.threads > threads {
                return Err(
                    "set FAST_UNSTEADY_AMG_THREADS to a positive count within the worker budget"
                        .into(),
                );
            }
        }
        let unbound = || vec![Vec::new(); workers];
        let masks = match self.pin.as_deref().unwrap_or("auto") {
            "none" => unbound(),
            mode @ ("auto" | "ccd") => {
                match platform::detect()
                    .and_then(|domains| place(domains, workers, threads))
                    .and_then(probe)
                {
                    Ok(masks) => masks,
                    Err(e) if mode == "auto" => {
                        eprintln!("fast-unsteady: CPU workers unpinned ({e})");
                        unbound()
                    }
                    Err(e) => return Err(format!("--cpu-pin ccd: {e}")),
                }
            }
            _ => return Err("--cpu-pin must be auto, ccd or none".into()),
        };
        Ok(Some(Packing {
            threads_per_worker: threads,
            masks,
        }))
    }
}

/// A container can expose sysfs and still deny affinity changes. Check
/// before starting any solve, on a short-lived thread with the same cpuset.
fn probe(masks: Vec<Vec<usize>>) -> Result<Vec<Vec<usize>>, String> {
    std::thread::Builder::new()
        .spawn(move || {
            for mask in &masks {
                platform::bind(mask)?;
            }
            Ok(masks)
        })
        .map_err(|e| e.to_string())?
        .join()
        .map_err(|_| "affinity probe panicked")?
}

/// Spread across caches before taking a second disjoint group in any cache.
fn place(
    domains: Vec<Vec<usize>>,
    workers: usize,
    threads: usize,
) -> Result<Vec<Vec<usize>>, String> {
    let mut groups: Vec<_> = domains.iter().map(|d| d.chunks_exact(threads)).collect();
    let mut masks = Vec::new();
    loop {
        let before = masks.len();
        for group in &mut groups {
            if let Some(mask) = group.next() {
                masks.push(mask.to_vec());
                if masks.len() == workers {
                    return Ok(masks);
                }
            }
        }
        if before == masks.len() {
            return Err(format!(
                "cannot fit {workers} workers of {threads} physical cores in the allowed L3 domains"
            ));
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use libc::{CPU_ISSET, CPU_SET, CPU_SETSIZE, cpu_set_t};
    use std::collections::{BTreeMap, BTreeSet};
    use std::io;

    fn allowed() -> Result<Vec<usize>, String> {
        // SAFETY: a writable cpu_set_t of the supplied size. Only inspect valid bit indices.
        unsafe {
            let mut set: cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, size_of::<cpu_set_t>(), &mut set) != 0 {
                return Err(io::Error::last_os_error().to_string());
            }
            Ok((0..CPU_SETSIZE as usize)
                .filter(|&i| CPU_ISSET(i, &set))
                .collect())
        }
    }

    pub fn bind(mask: &[usize]) -> Result<(), String> {
        // SAFETY: the mask came from sched_getaffinity. Validate indices independently.
        unsafe {
            let mut set: cpu_set_t = std::mem::zeroed();
            for &cpu in mask {
                if cpu >= CPU_SETSIZE as usize {
                    return Err("CPU outside cpu_set_t".into());
                }
                CPU_SET(cpu, &mut set)
            }
            if libc::sched_setaffinity(0, size_of::<cpu_set_t>(), &set) != 0 {
                return Err(io::Error::last_os_error().to_string());
            }
        }
        if allowed()? != mask {
            return Err("kernel narrowed the requested affinity".into());
        }
        Ok(())
    }

    fn list(s: &str) -> Option<Vec<usize>> {
        let mut ids = BTreeSet::new();
        for item in s.trim().split(',') {
            let (a, b) = item.split_once('-').unwrap_or((item, item));
            let (a, b) = (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?);
            if a > b || b >= CPU_SETSIZE as usize {
                return None;
            }
            ids.extend(a..=b);
        }
        Some(ids.into_iter().collect())
    }

    fn domains(
        cpus: Vec<usize>,
        read: impl Fn(usize, &str) -> Option<String>,
    ) -> Option<Vec<Vec<usize>>> {
        let mut groups = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        let mut seen = BTreeSet::new();
        for cpu in cpus {
            let cache = list(&read(cpu, "cache/index3/shared_cpu_list")?)?;
            let core = list(&read(cpu, "topology/thread_siblings_list")?)?;
            if !cache.contains(&cpu)
                || !core.contains(&cpu)
                || read(cpu, "cache/index3/level")?.trim() != "3"
            {
                return None;
            }
            if seen.insert(core) {
                groups.entry(cache).or_default().push(cpu)
            }
        }
        Some(groups.into_values().collect())
    }

    pub fn detect() -> Result<Vec<Vec<usize>>, String> {
        domains(allowed()?, |cpu, file| {
            std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{file}")).ok()
        })
        .ok_or_else(|| "missing or invalid L3/SMT topology".into())
    }

    #[test]
    fn cpuset_can_exclude_the_first_sibling() {
        assert_eq!(list("0,3-4,9\n"), Some(vec![0, 3, 4, 9]));
        for s in ["", "-2", "3-1", "1,", "0-99999"] {
            assert!(list(s).is_none())
        }
        let d = domains(vec![1, 4, 5, 7], |cpu, f| {
            Some(match f {
                "cache/index3/level" => "3".into(),
                "topology/thread_siblings_list" => format!("{},{}", cpu % 4, cpu % 4 + 4),
                _ if cpu % 4 < 2 => "0-1,4-5".into(),
                _ => "2-3,6-7".into(),
            })
        });
        assert_eq!(d, Some(vec![vec![1, 4], vec![7]]));
    }
}

#[cfg(not(target_os = "linux"))]
mod platform {
    pub fn detect() -> Result<Vec<Vec<usize>>, String> {
        Err("L3 binding requires Linux".into())
    }
    pub fn bind(_: &[usize]) -> Result<(), String> {
        Err("affinity unavailable".into())
    }
}

impl Packing {
    pub(crate) fn lanes(&self) -> usize {
        self.masks.len()
    }

    fn bind(mask: &[usize]) -> Result<(), String> {
        if mask.is_empty() {
            return Ok(());
        }
        platform::bind(mask)
    }

    /// Run `work` on a Rayon pool of its own, named after `name`: fresh driver TLS even when a
    /// lane runs several solves, and all faer joins and parallel iterators execute in this
    /// private registry. The pool inherits the affinity of the calling thread.
    fn on_threads<T: Send>(
        &self,
        name: &str,
        work: impl FnOnce() -> T + Send,
    ) -> Result<std::thread::Result<T>, String> {
        let name = name.to_owned();
        let threads = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.threads_per_worker)
                .stack_size(STORM_STACK_BYTES)
                .thread_name(move |i| format!("{name}-{i}"))
                .build()
                .map_err(|e| e.to_string())?,
        );
        Ok(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || threads.install(|| fast_unsteady_h5::with_codec_pool(threads.clone(), work)),
        )))
    }

    /// Run `work` on the CPUs and with the threads of `lane`. The calling thread must be one of
    /// this solve's own: it stays bound to the lane.
    pub(crate) fn on_lane<T: Send>(
        &self,
        lane: usize,
        name: &str,
        work: impl FnOnce() -> T + Send,
    ) -> Result<std::thread::Result<T>, String> {
        Self::bind(&self.masks[lane])?;
        self.on_threads(name, work)
    }

    pub(super) fn run(
        &self,
        storms: usize,
        pool: &Arc<Pool>,
        one: impl Fn(usize) -> StormRun + Sync,
    ) -> Result<Vec<StormRun>, String> {
        #[cfg(feature = "faer")]
        let ordering = Arc::new(fast_unsteady_linalg::faer_spd::SharedOrdering::default());
        let solve = |k| {
            #[cfg(feature = "faer")]
            {
                ordering.install(|| one(k))
            }
            #[cfg(not(feature = "faer"))]
            {
                one(k)
            }
        };
        let one = &solve;
        let workers = self.masks.len();
        std::thread::scope(|scope| {
            let mut lanes = Vec::new();
            for (lane, mask) in self.masks.iter().enumerate() {
                lanes.push(
                    std::thread::Builder::new()
                        .name(format!("cpu-{lane}"))
                        .spawn_scoped(scope, move || {
                            Self::bind(mask)?;
                            let mut runs = Vec::new();
                            for k in (lane..storms).step_by(workers) {
                                let run = self
                                    .on_threads(&format!("storm-{k}"), || {
                                        let _entered = pool.enter();
                                        one(k)
                                    })?
                                    .unwrap_or_else(|_| StormRun::panicked());
                                runs.push((k, run));
                            }
                            Ok::<_, String>(runs)
                        })
                        .map_err(|e| e.to_string())?,
                );
            }
            let mut results = Vec::with_capacity(storms);
            for lane in lanes {
                results.extend(lane.join().map_err(|_| "CPU worker panicked")??);
            }
            results.sort_unstable_by_key(|r| r.0);
            Ok(results.into_iter().map(|r| r.1).collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_storms_get_fresh_tls_and_preserve_result_order() {
        thread_local! {static USED:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
        let packing = Packing {
            threads_per_worker: 2,
            masks: vec![vec![], vec![]],
        };
        let pool = Pool::new();
        let runs = packing
            .run(5, &pool, |k| {
                assert!(!USED.replace(true));
                assert_eq!(rayon::current_num_threads(), 2);
                assert!(
                    fast_unsteady_bundle::Bundle::open_shared("missing.hdf".as_ref(), None)
                        .is_err()
                );
                assert!(k != 1, "isolated failure");
                StormRun {
                    code: std::process::ExitCode::SUCCESS,
                    seconds: k as f64,
                    gpu_device: None,
                    provenance: None,
                }
            })
            .unwrap();
        assert_eq!(runs.len(), 5);
        assert_eq!(pool.stats().bundles_reused, 4);
        for (k, r) in runs.iter().enumerate() {
            if k == 1 {
                assert_eq!(r.code, std::process::ExitCode::from(101))
            } else {
                assert_eq!(r.seconds, k as f64)
            }
        }
    }

    #[test]
    fn cpu_flags_stay_on_the_driver() {
        let parse = |extra: &str| {
            super::super::parse(
                &format!("plan --rain-scales 1,2 --out-dir out {extra}")
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        let req = parse("--cpu-workers 1 --cpu-pin none --cpu-threads-per-worker 2").unwrap();
        assert_eq!(req.rest, ["--threads", "2"]);
        assert_eq!(req.cpu.unwrap().masks.len(), 1);
        for bad in [
            "--cpu-workers 0",
            "--cpu-workers 2 --ensemble-mode sequential",
            "--cpu-threads-per-worker 0",
            "--cpu-pin socket",
            "--cpu-pin auto --solver gpu-amg-vram",
            "--cpu-pin none --gpu-devices auto",
            "--cpu-threads-per-worker 2 --threads 3",
            "--cpu-workers 1 --faer-threads 2",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn spread_then_split_never_straddles() {
        let domains: Vec<_> = (0..4)
            .map(|i| (8 * i..8 * i + 8).collect::<Vec<_>>())
            .collect();
        assert_eq!(place(domains.clone(), 4, 8).unwrap(), domains);
        let masks = place(domains.clone(), 5, 2).unwrap();
        assert_eq!(
            masks,
            vec![
                vec![0, 1],
                vec![8, 9],
                vec![16, 17],
                vec![24, 25],
                vec![2, 3]
            ]
        );
        assert!(place(domains, 5, 7).is_err());
    }
}
