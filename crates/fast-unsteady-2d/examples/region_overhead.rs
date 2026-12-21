//! perf/2d-analysis: cost of one parallel element-map region on this OS.
//!
//! Each region maps `items` independent items (a few hundred flops each, about the cost of an
//! SWE face section + trace) into a result vector in item order, like the parallel SWE face pass.
//! Three executors, `regions` regions each, with serial work between regions (as in a solver
//! step, so workers go idle between regions):
//! - `serial`: one thread;
//! - `rayon`: a rayon pool, fixed chunks of 256 (as `par.rs`);
//! - `team`: a persistent team of spinning threads with a fixed partition (no park between
//!   regions while the step runs; parks after a spin budget).
//!
//! Usage: `region_overhead <threads> <items> <regions> <gap_us>`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[inline(never)]
fn work(i: usize) -> f64 {
    let mut x = i as f64 * 1e-3 + 1.0;
    for _ in 0..60 {
        x = (x * 1.000_001 + 0.5).sqrt() + 0.25 / x;
    }
    x
}

fn gap(us: u64) {
    let t = Instant::now();
    while t.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

type Job = Arc<dyn Fn(usize) + Send + Sync>;
type JobSlot = Arc<std::sync::Mutex<Option<Job>>>;

struct Team {
    threads: usize,
    epoch: Arc<AtomicUsize>,
    done: Arc<AtomicUsize>,
    job: JobSlot,
    handles: Vec<std::thread::JoinHandle<()>>,
    stop: Arc<AtomicUsize>,
}

impl Team {
    fn new(threads: usize) -> Self {
        let epoch = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicUsize::new(0));
        let job: JobSlot = Arc::new(std::sync::Mutex::new(None));
        let handles = (1..threads)
            .map(|id| {
                let (epoch, done, job, stop) =
                    (epoch.clone(), done.clone(), job.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut seen = 0;
                    loop {
                        let mut spins = 0u64;
                        while epoch.load(Ordering::Acquire) == seen {
                            if stop.load(Ordering::Relaxed) != 0 {
                                return;
                            }
                            spins += 1;
                            if spins < 200_000 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                        seen = epoch.load(Ordering::Acquire);
                        let f = job.lock().unwrap().clone().unwrap();
                        f(id);
                        done.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();
        Self {
            threads,
            epoch,
            done,
            job,
            handles,
            stop,
        }
    }

    fn run(&self, f: Job) {
        *self.job.lock().unwrap() = Some(f.clone());
        self.done.store(0, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        f(0);
        while self.done.load(Ordering::Acquire) != self.threads - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.stop.store(1, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let (threads, items, regions, gap_us) = (a[0], a[1], a[2], a[3] as u64);
    let reference: Vec<f64> = (0..items).map(work).collect();

    let t = Instant::now();
    for _ in 0..regions {
        let out: Vec<f64> = (0..items).map(work).collect();
        assert_eq!(out[items - 1].to_bits(), reference[items - 1].to_bits());
        gap(gap_us);
    }
    let serial = t.elapsed().as_secs_f64();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let t = Instant::now();
    for _ in 0..regions {
        use rayon::prelude::*;
        let out: Vec<f64> = pool.install(|| {
            (0..items)
                .into_par_iter()
                .with_min_len(256)
                .map(work)
                .collect()
        });
        assert_eq!(out[items - 1].to_bits(), reference[items - 1].to_bits());
        gap(gap_us);
    }
    let rayon = t.elapsed().as_secs_f64();

    let team = Team::new(threads);
    let out = Arc::new((0..items).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
    let t = Instant::now();
    for _ in 0..regions {
        let o = out.clone();
        let chunk = items.div_ceil(threads);
        team.run(Arc::new(move |id| {
            for i in id * chunk..((id + 1) * chunk).min(items) {
                o[i].store(work(i).to_bits() as usize, Ordering::Relaxed);
            }
        }));
        assert_eq!(
            out[items - 1].load(Ordering::Relaxed) as u64,
            reference[items - 1].to_bits()
        );
        gap(gap_us);
    }
    let team_s = t.elapsed().as_secs_f64();
    drop(team);
    let per = |s: f64| 1e6 * s / regions as f64;
    println!(
        "threads={threads} items={items} regions={regions} gap_us={gap_us} serial={:.1}us rayon={:.1}us team={:.1}us per region (incl. gap)",
        per(serial),
        per(rayon),
        per(team_s)
    );
}
