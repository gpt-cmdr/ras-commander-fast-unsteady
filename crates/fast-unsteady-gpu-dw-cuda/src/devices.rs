//! Which CUDA devices the VRAM-resident sessions of this process run on.
//!
//! By default a session runs on the device of its solver options. An ensemble may name several
//! devices, or take every visible one: the plugin then puts each new session on the device with
//! the fewest live sessions that has room for it (`cuda/session_scheduler.h`). A session keeps
//! its device, and every device keeps its own shared static buffers and its own memory gate.

use crate::backend::{CudaAgmgBackend, device_capabilities_from_info};
use crate::loader::{AgmgLibrary, CudaDwDeviceStats};
use crate::solver::GpuAmgOptions;
use fast_unsteady_accel_abi::{AccelError, DeviceCapabilities};
use std::cell::Cell;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The devices sessions may run on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SessionDevices {
    /// The device of the session's solver options.
    #[default]
    Configured,
    /// Every visible device the plugin can run on. With a plugin that cannot place sessions, the
    /// configured device.
    Visible,
    /// These CUDA device numbers.
    Listed(Vec<i32>),
}

impl SessionDevices {
    /// Parses `auto` (every visible device) or a comma-separated list of CUDA device numbers.
    pub fn parse(text: &str) -> Result<Self, String> {
        if text.trim().eq_ignore_ascii_case("auto") {
            return Ok(Self::Visible);
        }
        let mut ids = Vec::new();
        for part in text.split(',') {
            let id = part
                .trim()
                .parse::<i32>()
                .ok()
                .filter(|&id| id >= 0)
                .ok_or_else(|| format!("{part:?} is not a CUDA device number"))?;
            if ids.contains(&id) {
                return Err(format!("device {id} is listed twice"));
            }
            ids.push(id);
        }
        Ok(Self::Listed(ids))
    }
}

/// One device sessions may run on.
#[derive(Debug, Clone)]
pub(crate) struct SessionDevice {
    pub id: i32,
    pub capabilities: DeviceCapabilities,
    /// The most device memory one session may take, in bytes.
    pub vram_cap: u64,
}

/// The devices of a session about to be created.
#[derive(Debug, Clone)]
pub(crate) struct Candidates {
    /// Not empty.
    pub devices: Arc<Vec<SessionDevice>>,
    /// Whether the plugin holds the list and chooses; otherwise there is one device.
    pub placed_by_plugin: bool,
}

struct State {
    choice: SessionDevices,
    /// What the choice came to when the first session was created.
    resolved: Option<Result<Candidates, AccelError>>,
}

static STATE: Mutex<State> = Mutex::new(State {
    choice: SessionDevices::Configured,
    resolved: None,
});

thread_local! {
    static LAST_DEVICE: Cell<Option<i32>> = const { Cell::new(None) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The CUDA driver starting on a thread of its own ([`start_early`]). Dropping it waits for the
/// thread, so that a process never ends inside the driver's start.
#[derive(Debug, Default)]
pub struct EarlyStart(Option<std::thread::JoinHandle<()>>);

impl Drop for EarlyStart {
    fn drop(&mut self) {
        if let Some(thread) = self.0.take() {
            let _ = thread.join();
        }
    }
}

/// Loads the plugin and creates the context of the configured device while the caller reads its
/// model: the first use of a device takes some tenths of a second, which its session then does
/// not wait for. It decides nothing. An error is dropped here and met again, with its message, by
/// the session. Call it after the solver options are configured.
pub fn start_early() -> EarlyStart {
    let start = || {
        if let Ok(lib) = AgmgLibrary::global() {
            let _ = lib.probe(crate::solver::options().device_id);
        }
    };
    let thread = std::thread::Builder::new().name("cuda-start".into());
    EarlyStart(thread.spawn(start).ok())
}

/// Chooses the devices of the sessions created from now on. Nothing is probed until then.
pub fn set_session_devices(choice: SessionDevices) {
    *state() = State {
        choice,
        resolved: None,
    };
}

/// The device of the last session the calling thread created.
pub fn last_session_device() -> Option<i32> {
    LAST_DEVICE.get()
}

pub(crate) fn record_session_device(id: i32) {
    LAST_DEVICE.set(Some(id));
}

/// What one device did for the sessions of this process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionDeviceReport {
    pub device: i32,
    pub name: String,
    pub stats: CudaDwDeviceStats,
}

/// The devices the plugin placed sessions on, in their order. Empty when the devices were not
/// chosen with [`set_session_devices`], or no session was created.
pub fn session_device_reports() -> Vec<SessionDeviceReport> {
    let Some(Ok(candidates)) = state().resolved.clone() else {
        return Vec::new();
    };
    let Ok(lib) = AgmgLibrary::global() else {
        return Vec::new();
    };
    let report = |d: &SessionDevice| {
        Some(SessionDeviceReport {
            device: d.id,
            name: d.capabilities.name.clone(),
            stats: lib.dw_device_stats(d.id)?,
        })
    };
    candidates.devices.iter().filter_map(report).collect()
}

/// Device `id` with its memory cap, or why the engine cannot run on it.
fn probe(lib: &AgmgLibrary, id: i32, opts: &GpuAmgOptions) -> Result<SessionDevice, AccelError> {
    let capabilities = device_capabilities_from_info(&lib.probe(id)?);
    if !capabilities.supports_unsteady_l2_dw() {
        return Err(AccelError::Unavailable(format!(
            "CUDA device '{}' does not meet L2 DW requirements",
            capabilities.name
        )));
    }
    Ok(SessionDevice {
        id,
        vram_cap: CudaAgmgBackend::effective_vram_cap(&capabilities, opts.max_vram_mb),
        capabilities,
    })
}

/// The devices a session with these options may run on.
pub(crate) fn candidates(
    lib: &AgmgLibrary,
    opts: &GpuAmgOptions,
) -> Result<Candidates, AccelError> {
    let one = |id| {
        Ok(Candidates {
            devices: Arc::new(vec![probe(lib, id, opts)?]),
            placed_by_plugin: false,
        })
    };
    let mut state = state();
    if state.choice == SessionDevices::Configured {
        drop(state);
        return one(opts.device_id);
    }
    if let Some(resolved) = &state.resolved {
        return resolved.clone();
    }
    let visible = lib.dw_device_count();
    let resolved = match (&state.choice, visible) {
        (SessionDevices::Listed(ids), Some(visible)) => ids
            .iter()
            .map(|&id| {
                if id < visible {
                    return probe(lib, id, opts);
                }
                Err(AccelError::Unavailable(format!(
                    "there is no CUDA device {id}: {visible} visible"
                )))
            })
            .collect::<Result<Vec<_>, _>>()
            .and_then(|devices| placed(lib, devices)),
        (SessionDevices::Listed(ids), None) if ids.len() > 1 => Err(AccelError::Unavailable(
            "the loaded CUDA plugin cannot place sessions on several devices; build it again"
                .into(),
        )),
        (SessionDevices::Listed(ids), None) => one(ids[0]),
        (_, Some(visible)) => {
            usable(visible, |id| probe(lib, id, opts)).and_then(|devices| placed(lib, devices))
        }
        (_, None) => one(opts.device_id),
    };
    state.resolved = Some(resolved.clone());
    resolved
}

/// The devices of `0..visible` the engine can run on, or the first reason when it is none.
fn usable(
    visible: i32,
    probe: impl Fn(i32) -> Result<SessionDevice, AccelError>,
) -> Result<Vec<SessionDevice>, AccelError> {
    let mut devices = Vec::new();
    let mut first_error = None;
    for id in 0..visible {
        match probe(id) {
            Ok(device) => devices.push(device),
            Err(e) => {
                first_error.get_or_insert(e);
            }
        }
    }
    if devices.is_empty() {
        return Err(first_error
            .unwrap_or_else(|| AccelError::Unavailable("no CUDA device is visible".into())));
    }
    Ok(devices)
}

/// Hands the devices to the plugin.
fn placed(lib: &AgmgLibrary, devices: Vec<SessionDevice>) -> Result<Candidates, AccelError> {
    let list: Vec<_> = devices.iter().map(|d| (d.id, d.vram_cap)).collect();
    lib.dw_set_devices(&list)?;
    Ok(Candidates {
        devices: Arc::new(devices),
        placed_by_plugin: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_accel_abi::{AcceleratorKind, BandwidthTier, DeviceVendor};

    fn device(id: i32) -> SessionDevice {
        SessionDevice {
            id,
            capabilities: DeviceCapabilities {
                kind: AcceleratorKind::Cuda,
                vendor: DeviceVendor::Nvidia,
                name: format!("card {id}"),
                vram_bytes: 24 << 30,
                unified_memory: false,
                native_f64: true,
                bandwidth_gb_s: Some(900.0),
                bandwidth_tier: BandwidthTier::from_gb_s(900.0),
            },
            vram_cap: 0,
        }
    }

    #[test]
    fn a_device_list_is_auto_or_distinct_numbers() {
        use SessionDevices::{Listed, Visible};
        assert_eq!(SessionDevices::parse("auto"), Ok(Visible));
        assert_eq!(SessionDevices::parse("0"), Ok(Listed(vec![0])));
        assert_eq!(SessionDevices::parse("2, 0,1"), Ok(Listed(vec![2, 0, 1])));
        for bad in ["", "0,", "-1", "0,x", "1.0", "0,1,0", "all,0"] {
            assert!(SessionDevices::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn every_usable_device_is_taken_and_an_unusable_one_is_left_out() {
        let ids = |r: Result<Vec<SessionDevice>, AccelError>| {
            r.map(|v| v.iter().map(|d| d.id).collect::<Vec<_>>())
                .map_err(|e| e.to_string())
        };
        let refuse = |id: i32| Err(AccelError::Unavailable(format!("card {id} is too old")));
        assert_eq!(ids(usable(3, |id| Ok(device(id)))), Ok(vec![0, 1, 2]));
        let without_1 = usable(3, |id| if id == 1 { refuse(id) } else { Ok(device(id)) });
        assert_eq!(ids(without_1), Ok(vec![0, 2]));
        let none = ids(usable(2, refuse)).unwrap_err();
        assert!(none.contains("card 0 is too old"), "{none}");
        assert!(usable(0, refuse).is_err());
    }
}
