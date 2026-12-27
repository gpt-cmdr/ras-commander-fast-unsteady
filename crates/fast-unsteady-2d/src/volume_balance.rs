//! Opt-in water balance of the 2D time loops, step by step ([`VOLUME_BALANCE_ENV`]).
//!
//! The reported volume accounting compares the start and the end of a run, and it books
//! flow-hydrograph withdrawals nowhere because HEC-RAS does not (ND-2,
//! docs/native-defects.md). This balance compares the storage of every cell after each accepted
//! step, dry cells included and with no tolerance, with the water that crossed the area's
//! boundary in that step, withdrawals included. A run without the variable does none of this
//! work; the solution never depends on it.

use std::fs::{File, OpenOptions};
use std::io::Write;

/// `1` prints one line per area at the end of the run. Any other value names a CSV file that
/// also receives one row per accepted step ([`HEADER`]).
pub const VOLUME_BALANCE_ENV: &str = "FAST_UNSTEADY_VOLUME_BALANCE";
/// The refusal key of a balance that a route or a mode of running cannot give.
pub const VOLUME_BALANCE_KEY: &str = "output.volume_balance";
/// The CSV columns. `net_in_ft3` is the water booked into the area in the step less the water
/// booked out; `step_error_ft3` is the storage change less that.
pub const HEADER: &str =
    "area,step,end_s,storage_ft3,net_in_ft3,step_error_ft3,cumulative_error_ft3";

const FT3_PER_ACRE_FOOT: f64 = 43560.0;

/// What [`VOLUME_BALANCE_ENV`] asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Off,
    /// The line at the end of the run.
    Line,
    /// The line, and the rows in this file.
    Rows(String),
}

/// The value of [`VOLUME_BALANCE_ENV`].
pub fn request() -> Request {
    let value = std::env::var(VOLUME_BALANCE_ENV).unwrap_or_default();
    match value.trim() {
        "" | "0" => Request::Off,
        "1" => Request::Line,
        path => Request::Rows(path.to_owned()),
    }
}

/// Why `what` does not run with a balance, when one is asked for: it books none, and a file with
/// a header and no rows, or no line at all, would pass for a balanced run.
pub fn refuse(what: &str) -> Result<(), String> {
    if request() == Request::Off {
        return Ok(());
    }
    Err(format!(
        "{VOLUME_BALANCE_KEY}: {VOLUME_BALANCE_ENV} is set, and {what} does not report a water \
         balance"
    ))
}

pub(crate) struct VolumeBalance {
    area: String,
    rows: Option<File>,
    start: f64,
    storage: f64,
    /// Net water booked into the area since the start.
    net_in: f64,
    steps: u64,
    /// The step error of the largest magnitude and the end time of its step.
    worst: (f64, f64),
    /// The sum of the step errors' magnitudes: errors that cancel later stay in it.
    absolute: f64,
    /// The cumulative and the worst step error of the same steps with the boundary terms taken
    /// from the discharges of the device's faces, not from the booked volumes.
    device: Option<(f64, f64)>,
}

impl VolumeBalance {
    /// The balance of `area` from `storage` ft³ at the start of its time loop, when asked for.
    pub(crate) fn start(area: &str, storage: impl FnOnce() -> f64) -> Result<Option<Self>, String> {
        let rows = match request() {
            Request::Off => return Ok(None),
            Request::Line => None,
            Request::Rows(path) => {
                Some(open(&path).map_err(|e| format!("{VOLUME_BALANCE_ENV}: {path}: {e}"))?)
            }
        };
        Ok(Some(Self::new(area, storage(), rows)))
    }

    fn new(area: &str, storage: f64, rows: Option<File>) -> Self {
        Self {
            area: area.into(),
            rows,
            start: storage,
            storage,
            net_in: 0.0,
            steps: 0,
            worst: (0.0, 0.0),
            absolute: 0.0,
            device: None,
        }
    }

    /// The device's own balance of the steps so far ([`Self::device`]).
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn device_faces(&mut self, cumulative: f64, worst: f64) {
        self.device = Some((cumulative, worst));
    }

    /// An accepted step ended at `end_seconds` with `storage` ft³ in the cells; `net_in` ft³
    /// have been booked into the area since the start.
    pub(crate) fn step(
        &mut self,
        end_seconds: f64,
        storage: f64,
        net_in: f64,
    ) -> Result<(), String> {
        let entered = net_in - self.net_in;
        let error = (storage - self.storage) - entered;
        self.steps += 1;
        self.absolute += error.abs();
        // A NaN error is the worst one from then on.
        if self.steps == 1 || error.is_nan() || error.abs() > self.worst.0.abs() {
            self.worst = (error, end_seconds);
        }
        self.storage = storage;
        self.net_in = net_in;
        let (cumulative, step) = (self.cumulative(), self.steps);
        if let Some(rows) = &mut self.rows {
            let area = self.area.replace('"', "\"\"");
            writeln!(
                rows,
                "\"{area}\",{step},{end_seconds},{storage:.17e},{entered:.17e},{error:.6e},{cumulative:.6e}"
            )
            .map_err(|e| format!("{VOLUME_BALANCE_ENV}: {e}"))?;
        }
        Ok(())
    }

    /// Storage gained since the start less the water booked into the area, ft³.
    fn cumulative(&self) -> f64 {
        (self.storage - self.start) - self.net_in
    }

    /// Print the balance. `withdrawn` ft³ left through flow-hydrograph lines without being in
    /// the reported accounting; the balance counts them.
    pub(crate) fn report(&self, withdrawn: f64) {
        eprintln!("{}", self.summary(withdrawn));
    }

    fn summary(&self, withdrawn: f64) -> String {
        let feet = |ft3: f64| ft3 / FT3_PER_ACRE_FOOT;
        let cumulative = self.cumulative();
        let largest = self.start.max(self.storage).max(self.net_in.abs());
        let percent = if largest > 0.0 {
            100.0 * cumulative / largest
        } else {
            0.0
        };
        let mut line = format!(
            "[volume-balance] {:?}: {} steps, storage {:.9e} -> {:.9e} acre-ft, net inflow {:.9e} \
             acre-ft; cumulative error {:.4e} acre-ft ({percent:.3e} %), sum of step errors \
             {:.4e} acre-ft, worst step {:.4e} acre-ft ending at {} s",
            self.area,
            self.steps,
            feet(self.start),
            feet(self.storage),
            feet(self.net_in),
            feet(cumulative),
            feet(self.absolute),
            feet(self.worst.0),
            self.worst.1,
        );
        if let Some((cumulative, worst)) = self.device {
            line += &format!(
                "; from the device's face flows: cumulative error {:.4e} acre-ft, worst step \
                 {:.4e} acre-ft",
                feet(cumulative),
                feet(worst)
            );
        }
        if withdrawn != 0.0 {
            line += &format!(
                "; {:.9e} acre-ft withdrawn are not in the reported accounting (ND-2)",
                feet(withdrawn)
            );
        }
        line
    }
}

/// The areas of a run, and runs one after another, share a file: rows are appended, under one
/// header. Runs at once must not (`Request::Rows`): a row is more than one write.
fn open(path: &str) -> std::io::Result<File> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if file.metadata()?.len() == 0 {
        writeln!(file, "{HEADER}")?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_errors_that_cancel_stay_visible() {
        let mut balance = VolumeBalance::new("A", 100.0, None);
        balance.step(10.0, 112.0, 10.0).unwrap();
        balance.step(20.0, 117.0, 20.0).unwrap();
        // Two steps of 10 ft³ each: 2 ft³ too much, then 5 ft³ too little.
        assert_eq!(balance.cumulative(), -3.0);
        assert_eq!(balance.absolute, 7.0);
        assert_eq!(balance.worst, (-5.0, 20.0));
        balance.step(30.0, 120.0, 20.0).unwrap();
        assert_eq!(balance.cumulative(), 0.0);
        assert_eq!((balance.absolute, balance.worst.1), (10.0, 20.0));
        let line = balance.summary(43560.0);
        assert!(line.contains("3 steps") && line.contains("1.000000000e0 acre-ft withdrawn"));
        assert!(!balance.summary(0.0).contains("withdrawn"));
        assert!(!line.contains("device"));
        balance.device = Some((-43560.0, 87120.0));
        let line = balance.summary(0.0);
        assert!(line.contains("cumulative error -1.0000e0 acre-ft, worst step 2.0000e0 acre-ft"));
    }

    #[test]
    fn a_broken_balance_is_reported_as_nan() {
        let mut balance = VolumeBalance::new("A", 1.0, None);
        balance.step(1.0, f64::NAN, 0.0).unwrap();
        balance.step(2.0, 1.0, 0.0).unwrap();
        assert!(balance.worst.0.is_nan() && balance.absolute.is_nan());
        assert!(balance.summary(0.0).contains("NaN"));
    }

    #[test]
    fn the_rows_of_every_area_follow_one_header() {
        let path = std::env::temp_dir().join(format!("balance-{}.csv", std::process::id()));
        let _ = std::fs::remove_file(&path);
        for area in ["A", "B"] {
            let file = open(path.to_str().unwrap()).unwrap();
            let mut balance = VolumeBalance::new(area, 0.0, Some(file));
            balance.step(30.0, 2.0, 1.5).unwrap();
        }
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        assert_eq!(lines[0], HEADER);
        assert!(lines[1].starts_with("\"A\",1,30,2.0") && lines[2].starts_with("\"B\",1,30,"));
        assert!(lines[1].ends_with(",5.000000e-1,5.000000e-1"), "{text}");
    }
}
