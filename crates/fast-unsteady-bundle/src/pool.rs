//! One open bundle for several solves of the same plan in one process.
//!
//! An ensemble runs the same plan once per storm. Without a pool every storm reads the plan HDF,
//! decodes its datasets and builds its own mesh and property tables. A thread that has entered a
//! [`Pool`] gets the pool's single open bundle from [`Bundle::open_shared`], and
//! [`Bundle::shared`] keeps one copy of each value derived from it that no storm modifies.
//!
//! A thread without a pool is unaffected: `open_shared` opens the files, and `shared` builds the
//! value and keeps nothing, so a solve run alone does what it did before.
//!
//! The first storm opens the bundle for the whole ensemble. Keep local input files immutable
//! until every storm finishes. Large local plans can be mapped and their identity is checked
//! before publishing results. Network plans and FAST_UNSTEADY_MMAP=0 use owned bytes.
//!
//! An ensemble of several plans over one mesh (one hyetograph per plan) uses a pool made by
//! [`Pool::sharing_geometry`]: bundles whose `Geometry` groups are identical, compared byte for
//! byte when a bundle is opened ([`crate::hdf::H5::mesh_difference`]: every dataset and every
//! attribute except the times at which HEC-RAS compiled the geometry,
//! [`crate::hdf::COMPILE_STAMPS`]), also share the values of [`Bundle::shared_geometry`], which
//! are read from that group alone and read no such time. Every other value stays with its own
//! bundle. [`Bundle::shared_topology`] also shares the invariant mesh and cell data across
//! changes to Manning's n and loss layers. Uploads and warm-up snapshots require exact geometry.

use crate::{Bundle, BundleError, OpenOptions};
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// A lock whose holder panicked still guards a consistent map or an empty slot.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct Counters {
    bundles_opened: AtomicU64,
    bundles_reused: AtomicU64,
    values_built: AtomicU64,
    values_reused: AtomicU64,
}

/// How often a pool opened or built something, and how often it handed out what it had.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub bundles_opened: u64,
    pub bundles_reused: u64,
    pub values_built: u64,
    pub values_reused: u64,
    /// The distinct `Geometry` groups of the bundles opened, in a pool that shares geometry
    /// (0 in one that does not).
    pub geometries: u64,
    /// Distinct meshes after allowing per-storm roughness and loss parameters.
    pub topologies: u64,
}

type Key = (PathBuf, Option<String>, OpenOptions);
type Opened = Result<Arc<Bundle>, BundleError>;

/// The group whose identical copies share geometry values.
const GEOMETRY: &str = "Geometry";

#[derive(Default)]
struct Geometries {
    exact: HashMap<u64, Vec<Arc<Bundle>>>,
    topologies: Vec<Arc<Bundle>>,
}

/// The bundles open for the threads that entered it.
#[derive(Default)]
pub struct Pool {
    bundles: Mutex<HashMap<Key, Arc<OnceLock<Opened>>>>,
    counters: Arc<Counters>,
    /// In a pool that shares geometry, the first bundle opened with each distinct `Geometry`
    /// group; it carries that group's [`Slots`].
    geometries: Option<Mutex<Geometries>>,
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Pool>>> = const { RefCell::new(None) };
}

/// Holds the calling thread in a pool; dropping it restores the pool the thread was in before.
pub struct Entered {
    previous: Option<Arc<Pool>>,
    /// The guard belongs to the thread that entered.
    _thread: PhantomData<*const ()>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        let previous = self.previous.take();
        CURRENT.with(|c| *c.borrow_mut() = previous);
    }
}

impl Pool {
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// A pool whose bundles with identical `Geometry` groups also share the values of
    /// [`Bundle::shared_geometry`]. Opening a bundle then compares its group with that of each
    /// distinct geometry opened before it.
    pub fn sharing_geometry() -> Arc<Self> {
        Arc::new(Self {
            geometries: Some(Mutex::default()),
            ..Self::default()
        })
    }

    /// Makes this the pool of the calling thread until the guard is dropped.
    #[must_use = "the thread leaves the pool when the guard is dropped"]
    pub fn enter(self: &Arc<Self>) -> Entered {
        Entered {
            previous: CURRENT.with(|c| c.borrow_mut().replace(self.clone())),
            _thread: PhantomData,
        }
    }

    pub fn stats(&self) -> PoolStats {
        let c = &self.counters;
        let (geometries, topologies) = self.geometries.as_ref().map_or((0, 0), |groups| {
            let groups = lock(groups);
            (
                groups.exact.values().map(|v| v.len() as u64).sum(),
                groups.topologies.len() as u64,
            )
        });
        PoolStats {
            bundles_opened: c.bundles_opened.load(Ordering::Relaxed),
            bundles_reused: c.bundles_reused.load(Ordering::Relaxed),
            values_built: c.values_built.load(Ordering::Relaxed),
            values_reused: c.values_reused.load(Ordering::Relaxed),
            geometries,
            topologies,
        }
    }

    /// Attaches the slots of the bundles whose `Geometry` group is identical to `bundle`'s, or
    /// new slots when none is, in a pool that shares geometry.
    fn attach_geometry(&self, bundle: Bundle) -> Opened {
        let Some(geometries) = &self.geometries else {
            return Ok(Arc::new(bundle));
        };
        let hint = bundle.h5.storm_hint().map_err(BundleError::Read)?;
        let mut geometries = lock(geometries);
        let mut bundle = bundle;
        // The same bytes can decode differently under different unit systems and rulesets.
        let compatible = |seen: &Bundle| {
            seen.summary.units_system == bundle.summary.units_system
                && seen.summary.ruleset == bundle.summary.ruleset
        };
        for seen in geometries.exact.get(&hint).into_iter().flatten() {
            if compatible(seen)
                && seen
                    .h5
                    .mesh_difference(&bundle.h5, GEOMETRY)
                    .map_err(BundleError::Read)?
                    .is_none()
            {
                bundle.geometry_slots = seen.geometry_slots.clone();
                bundle.geometry_id = seen.geometry_id;
                bundle.topology_slots = seen.topology_slots.clone();
                return Ok(Arc::new(bundle));
            }
        }
        for seen in &geometries.topologies {
            if compatible(seen)
                && seen
                    .h5
                    .topology_difference(&bundle.h5, GEOMETRY)
                    .map_err(BundleError::Read)?
                    .is_none()
            {
                bundle.topology_slots = seen.topology_slots.clone();
                break;
            }
        }
        let fresh = || Arc::new(Slots::new(self.counters.clone()));
        let new_topology = bundle.topology_slots.is_none();
        bundle.topology_slots.get_or_insert_with(fresh);
        bundle.geometry_slots = Some(fresh());
        let bundle = Arc::new(bundle);
        if new_topology {
            geometries.topologies.push(bundle.clone());
        }
        geometries
            .exact
            .entry(hint)
            .or_default()
            .push(bundle.clone());
        Ok(bundle)
    }

    /// The pool's bundle of these files. Threads that ask for one being opened wait for it, and
    /// every one of them gets the error of an open that failed.
    fn open(&self, hdf: &Path, geometry_token: Option<&str>, options: OpenOptions) -> Opened {
        let key = (hdf.to_owned(), geometry_token.map(str::to_owned), options);
        let slot = lock(&self.bundles).entry(key).or_default().clone();
        let mut opened_here = false;
        let opened = slot
            .get_or_init(|| {
                opened_here = true;
                Bundle::open_with_options(hdf, geometry_token, options).and_then(|mut bundle| {
                    bundle.slots = Some(Slots::new(self.counters.clone()));
                    self.attach_geometry(bundle)
                })
            })
            .clone();
        let counter = if opened_here {
            &self.counters.bundles_opened
        } else {
            &self.counters.bundles_reused
        };
        counter.fetch_add(1, Ordering::Relaxed);
        let bundle = opened?;
        bundle.h5.verify_source().map_err(BundleError::Read)?;
        Ok(bundle)
    }
}

type Value = Arc<dyn Any + Send + Sync>;
/// Empty until the first caller built the value; locked while it does.
type Slot = Arc<Mutex<Option<Value>>>;

/// The values shared by the users of one pooled bundle.
pub(crate) struct Slots {
    values: Mutex<HashMap<(TypeId, String), Slot>>,
    counters: Arc<Counters>,
}

impl Slots {
    fn new(counters: Arc<Counters>) -> Self {
        Self {
            values: Mutex::default(),
            counters,
        }
    }

    fn get<T, E>(&self, key: &str, build: impl FnOnce() -> Result<T, E>) -> Result<Arc<T>, E>
    where
        T: Any + Send + Sync,
    {
        let slot = lock(&self.values)
            .entry((TypeId::of::<T>(), key.to_owned()))
            .or_default()
            .clone();
        let mut slot = lock(&slot);
        if let Some(value) = slot.as_ref() {
            self.counters.values_reused.fetch_add(1, Ordering::Relaxed);
            let value = value.clone().downcast::<T>();
            return Ok(value.expect("the key holds the value's type"));
        }
        let value = Arc::new(build()?);
        *slot = Some(value.clone());
        self.counters.values_built.fetch_add(1, Ordering::Relaxed);
        Ok(value)
    }
}

impl Bundle {
    /// As [`Bundle::open`], but a thread in a [`Pool`] gets the pool's open bundle.
    pub fn open_shared(hdf: &Path, geometry_token: Option<&str>) -> Opened {
        Self::open_shared_with_options(hdf, geometry_token, OpenOptions::default())
    }

    /// As [`Bundle::open_shared`], with caller-supplied [`OpenOptions`].
    pub fn open_shared_with_options(
        hdf: &Path,
        geometry_token: Option<&str>,
        options: OpenOptions,
    ) -> Opened {
        match CURRENT.with(|c| c.borrow().clone()) {
            Some(pool) => pool.open(hdf, geometry_token, options),
            None => Self::open_with_options(hdf, geometry_token, options).map(Arc::new),
        }
    }

    /// Whether other solves in this process may use this open bundle.
    pub fn is_shared(&self) -> bool {
        self.slots.is_some()
    }

    /// The value `build` makes, one copy for every user of a pooled bundle.
    ///
    /// `key` names the value among those of its type. Its content must depend on nothing but the
    /// bundle and the process-wide settings, because the first caller's value serves the others.
    /// Callers that ask for a value being built wait for it. An error is returned and not kept.
    /// `build` may ask for other values, but not for this one.
    pub fn shared<T, E>(&self, key: &str, build: impl FnOnce() -> Result<T, E>) -> Result<Arc<T>, E>
    where
        T: Any + Send + Sync,
    {
        match &self.slots {
            Some(slots) => slots.get(key, build),
            None => build().map(Arc::new),
        }
    }

    /// As [`Bundle::shared`], but in a pool that shares geometry ([`Pool::sharing_geometry`])
    /// one copy also serves every pooled bundle whose `Geometry` group is identical to this
    /// one's. The value must depend on nothing but that group and the process-wide settings; it
    /// must not read the times at which HEC-RAS compiled the group
    /// ([`crate::hdf::COMPILE_STAMPS`]), which may differ between those bundles.
    pub fn shared_geometry<T, E>(
        &self,
        key: &str,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E>
    where
        T: Any + Send + Sync,
    {
        match &self.geometry_slots {
            Some(slots) => slots.get(key, build),
            None => self.shared(key, build),
        }
    }

    /// Process-local identity of the first bundle with this exact geometry in this pool.
    pub fn geometry_id(&self) -> u64 {
        self.geometry_id
    }

    /// As [`Bundle::shared_geometry`], for values independent of all fields excluded by
    /// [`crate::hdf::H5::topology_difference`]. Never cache loss or roughness data here.
    pub fn shared_topology<T: Any + Send + Sync, E>(
        &self,
        key: &str,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        match &self.topology_slots {
            Some(slots) => slots.get(key, build),
            None => self.shared(key, build),
        }
    }

    /// Whether the same topology slots serve both bundles in this pool.
    pub fn shares_topology_with(&self, other: &Bundle) -> bool {
        matches!((&self.topology_slots, &other.topology_slots), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
    }

    /// Whether this bundle and `other` share the values of [`Bundle::shared_geometry`]: both
    /// came from one pool that shares geometry, with identical `Geometry` groups.
    pub fn shares_geometry_with(&self, other: &Bundle) -> bool {
        match (&self.geometry_slots, &other.geometry_slots) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn is_shareable<T: Send + Sync>() {}

    #[test]
    fn a_bundle_can_be_shared_by_threads() {
        is_shareable::<Bundle>();
    }

    #[test]
    fn a_thread_outside_a_pool_opens_its_own() {
        let missing = Path::new("no-such-dir/x.p01.tmp.hdf");
        assert!(matches!(
            Bundle::open_shared(missing, None),
            Err(BundleError::Missing(_))
        ));
        let pool = Pool::new();
        {
            let _entered = pool.enter();
            assert!(Bundle::open_shared(missing, None).is_err());
            assert!(Bundle::open_shared(missing, None).is_err());
        }
        assert!(Bundle::open_shared(missing, None).is_err());
        let stats = pool.stats();
        assert_eq!((stats.bundles_opened, stats.bundles_reused), (1, 1));
    }

    #[test]
    fn leaving_a_pool_restores_the_outer_one() {
        let (outer, inner) = (Pool::new(), Pool::new());
        let current = || CURRENT.with(|c| c.borrow().clone());
        let _a = outer.enter();
        {
            let _b = inner.enter();
            assert!(Arc::ptr_eq(&current().unwrap(), &inner));
        }
        assert!(Arc::ptr_eq(&current().unwrap(), &outer));
        // Another thread is in no pool until it enters one.
        std::thread::spawn(|| assert!(CURRENT.with(|c| c.borrow().is_none())))
            .join()
            .unwrap();
    }

    #[test]
    fn a_failed_build_is_not_kept_and_types_do_not_collide() {
        let slots = Slots::new(Arc::default());
        assert_eq!(
            slots.get::<u64, _>("k", || Err("no")).unwrap_err(),
            "no",
            "the caller gets the error"
        );
        assert_eq!(*slots.get::<u64, String>("k", || Ok(3)).unwrap(), 3);
        assert_eq!(*slots.get::<u64, String>("k", || Ok(4)).unwrap(), 3);
        assert_eq!(*slots.get::<u32, String>("k", || Ok(5)).unwrap(), 5);
        assert_eq!(*slots.get::<u64, String>("other", || Ok(6)).unwrap(), 6);
    }

    /// Plans on one mesh: `tests/pool_geometry.rs`.
    #[test]
    fn a_failed_open_adds_no_geometry() {
        let pool = Pool::sharing_geometry();
        let _entered = pool.enter();
        assert!(Bundle::open_shared(Path::new("no-such-dir/x.p01.tmp.hdf"), None).is_err());
        assert_eq!(pool.stats().geometries, 0);
        assert_eq!(Pool::new().stats().geometries, 0);
    }

    #[test]
    fn concurrent_callers_build_a_value_once() {
        let slots = Slots::new(Arc::default());
        let builds = AtomicU64::new(0);
        let start = Barrier::new(8);
        let values: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        slots
                            .get::<u64, String>("k", || {
                                builds.fetch_add(1, Ordering::Relaxed);
                                Ok(7)
                            })
                            .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
        assert!(values.iter().all(|v| Arc::ptr_eq(v, &values[0])));
    }
}
