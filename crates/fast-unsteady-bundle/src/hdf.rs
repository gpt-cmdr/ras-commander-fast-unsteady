//! Minimal read helpers over `hdf5-reader`: navigate to a path, read attributes as typed values,
//! list members. Datatypes are interpreted from the raw datatype message (HDF5 file format
//! specification, datatype message), so only fixed-point, floating-point and fixed-string scalars
//! and arrays are decoded; anything else is reported as `Other`.

mod input;

use crate::units::Quantity;
use hdf5_reader::storage::{BytesStorage, DynStorage, MmapStorage};
use hdf5_reader::{Dataset, Hdf5File, group::Group, messages::dataspace::DataspaceType};
pub use input::{MappedInput, can_map_file};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq)]
enum Comparison {
    Exact,
    Mesh,
    Topology,
}

fn area_group(path: &str) -> bool {
    path.strip_prefix("Geometry/2D Flow Areas/")
        .is_some_and(|name| !name.is_empty() && !name.contains('/'))
}

fn storm_layer(parent: &str, member: &str) -> bool {
    (parent == "Geometry" && matches!(member, "Infiltration" | "Land Cover (Manning's n)"))
        || (area_group(parent) && matches!(member, "Infiltration" | "Percent Impervious"))
}

const FACE_TABLE: &str = "Faces Area Elevation Values";

pub type Result<T> = std::result::Result<T, String>;

/// A decoded attribute value.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Value {
    Text(String),
    Texts(Vec<String>),
    Int(i64),
    Ints(Vec<i64>),
    Float(f64),
    Floats(Vec<f64>),
    Other(String),
}

impl Value {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Trims HEC-RAS fixed-width string padding (NULs and trailing spaces).
pub fn trim_fixed(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).trim_end().to_owned()
}

/// Decodes `count` elements of a raw datatype message `dt` from little/big-endian `raw` bytes.
pub fn decode(dt: &[u8], raw: &[u8], count: usize, scalar: bool) -> Value {
    if dt.len() < 8 {
        return Value::Other("short datatype".into());
    }
    let class = dt[0] & 0x0f;
    let big = dt[1] & 0x01 == 1;
    let size = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
    if size == 0 || raw.len() < size * count {
        return Value::Other("short payload".into());
    }
    let el = |i: usize| -> Vec<u8> {
        let mut b = raw[i * size..(i + 1) * size].to_vec();
        if big {
            b.reverse();
        }
        b
    };
    match class {
        0 => {
            let signed = dt[1] & 0x08 != 0;
            let v: Vec<i64> = (0..count)
                .map(|i| {
                    let b = el(i);
                    let mut w = [0u8; 8];
                    w[..size.min(8)].copy_from_slice(&b[..size.min(8)]);
                    let u = u64::from_le_bytes(w);
                    if signed && size < 8 {
                        let shift = 64 - 8 * size as u32;
                        ((u << shift) as i64) >> shift
                    } else {
                        u as i64
                    }
                })
                .collect();
            if scalar {
                Value::Int(v[0])
            } else {
                Value::Ints(v)
            }
        }
        1 => {
            let v: Vec<f64> = (0..count)
                .map(|i| {
                    let b = el(i);
                    match size {
                        4 => f64::from(f32::from_le_bytes(b[..4].try_into().unwrap())),
                        8 => f64::from_le_bytes(b[..8].try_into().unwrap()),
                        _ => f64::NAN,
                    }
                })
                .collect();
            if scalar {
                Value::Float(v[0])
            } else {
                Value::Floats(v)
            }
        }
        3 => {
            let v: Vec<String> = (0..count)
                .map(|i| trim_fixed(&raw[i * size..(i + 1) * size]))
                .collect();
            if scalar {
                Value::Text(v[0].clone())
            } else {
                Value::Texts(v)
            }
        }
        c => Value::Other(format!("datatype class {c}")),
    }
}

/// One attribute of the object at `object` of an SI plan, in the US Customary view: a float
/// converts as its quantity ([`crate::units::attribute`]), and a value that was stored in
/// binary32 stays a binary32 value.
fn us_attribute(object: &str, name: &str, value: &mut Value) {
    let convert = |quantity: Quantity, v: f64| {
        if quantity == Quantity::Same {
            v
        } else if f64::from(v as f32) == v {
            f64::from(quantity.to_us_f32(v as f32))
        } else {
            quantity.to_us(v)
        }
    };
    match value {
        Value::Float(v) => *v = convert(crate::units::attribute(object, name), *v),
        Value::Floats(values) => {
            let quantity = crate::units::attribute(object, name);
            for v in values {
                *v = convert(quantity, *v);
            }
        }
        Value::Text(text) => {
            let seen = crate::units::attribute_text(object, name, text);
            if seen != text {
                *text = seen.to_owned();
            }
        }
        _ => {}
    }
}

/// Attributes of a group or dataset, by name.
pub fn attrs_of(raw: Vec<hdf5_reader::RawAttribute>) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for item in raw {
        let (msg, dt) = item.into_parts();
        let scalar = msg.dataspace.dataspace_type != DataspaceType::Simple;
        let count = if scalar {
            1
        } else {
            msg.dataspace.dims.iter().product::<u64>() as usize
        };
        let v = if msg.dataspace.dataspace_type == DataspaceType::Null {
            Value::Other("null dataspace".into())
        } else {
            decode(&dt, &msg.raw_data, count, scalar)
        };
        out.insert(msg.name.clone(), v);
    }
    out
}

/// An attribute as stored: (datatype message, dimensions, simple?, null?, bytes).
type RawAttr = (Vec<u8>, Vec<u64>, bool, bool, Vec<u8>);
/// Attributes by name as stored.
type RawAttrs = BTreeMap<String, RawAttr>;

/// Attributes in which HEC-RAS records when it compiled the geometry or read a source layer
/// (terrain, land cover, infiltration), as `DDMMMYYYY HH:MM:SS`. Plans compiled from one
/// geometry at different times differ in these alone. [`H5::mesh_difference`] skips them.
pub const COMPILE_STAMPS: [&str; 8] = [
    "Data Date",
    "Geometry Time",
    "Infiltration Date Last Modified",
    "Infiltration File Date",
    "Land Cover Date Last Modified",
    "Land Cover File Date",
    "Property Tables Last Computed",
    "Terrain File Date",
];

/// Whether `bytes` read `DDMMMYYYY HH:MM:SS` (any case), padded with NUL or space bytes.
fn is_timestamp(bytes: &[u8]) -> bool {
    let end = bytes
        .iter()
        .rposition(|&c| c != 0 && c != b' ')
        .map_or(0, |i| i + 1);
    let text = &bytes[..end];
    text.len() == 18
        && text.iter().enumerate().all(|(i, &c)| match i {
            2..=4 => c.is_ascii_alphabetic(),
            9 => c == b' ',
            12 | 15 => c == b':',
            _ => c.is_ascii_digit(),
        })
}

/// A scalar fixed-length string attribute named in [`COMPILE_STAMPS`] that holds a time.
fn is_compile_stamp(name: &str, (datatype, _, simple, null, bytes): &RawAttr) -> bool {
    const STRING_CLASS: u8 = 3;
    COMPILE_STAMPS.contains(&name)
        && !simple
        && !null
        && datatype.first().is_some_and(|b| b & 0x0f == STRING_CLASS)
        && is_timestamp(bytes)
}

fn raw_attrs(raw: Vec<hdf5_reader::RawAttribute>) -> RawAttrs {
    raw.into_iter()
        .map(|item| {
            let (msg, dt) = item.into_parts();
            let space = &msg.dataspace;
            let shape = (
                dt.to_vec(),
                space.dims.to_vec(),
                space.dataspace_type == DataspaceType::Simple,
                space.dataspace_type == DataspaceType::Null,
                msg.raw_data.to_vec(),
            );
            (msg.name.clone(), shape)
        })
        .collect()
}

/// An open file with path navigation.
pub struct H5 {
    pub file: Hdf5File,
    /// Original path on disk, when opened from a file (used by opt-in `.fumesh` cache).
    source_path: Option<std::path::PathBuf>,
    /// Complete bytes, including a possible user block skipped by Hdf5File::storage().
    source: DynStorage,
    mapped: Option<input::MappedInput>,
    /// Children of every group visited, by group path. Path lookups otherwise re-parse every
    /// level's member headers on each call (`Model::from_bundle` makes about 60 lookups).
    members_cache: Mutex<HashMap<String, Arc<Members>>>,
    /// Logical bytes of datasets read through the fast chunked path, by path.
    raw_cache: Mutex<HashMap<String, Arc<Vec<u8>>>>,
    /// Present the float values of an SI plan in US Customary units ([`crate::units`]).
    us_view: bool,
}

type Members = (Vec<Group>, Vec<Dataset>);

/// A node found by path.
pub enum Node {
    Group(Group),
    Dataset(Box<Dataset>),
}

/// Files at or above this threshold are opened via read-only memory map (`MmapStorage`) so large
/// 2D plan HDFs (500 MB – 3 GB+) open in <1 ms without eagerly copying unused hydraulic tables
/// into RAM. Smaller files keep the one-shot `std::fs::read` path.
const MMAP_THRESHOLD_BYTES: u64 = 16 << 20;

/// The values of a float dataset of `SIZE`-byte elements, decoded one at a time as the arrays of
/// [`H5`] decode them, the conversion of an SI plan included.
pub struct Values<const SIZE: usize> {
    raw: Arc<Vec<u8>>,
    columns: Option<&'static [Quantity]>,
}

impl<const SIZE: usize> Values<SIZE> {
    /// The number of values.
    pub fn count(&self) -> usize {
        self.raw.len() / SIZE
    }

    fn quantity(&self, index: usize) -> Option<Quantity> {
        self.columns.map(|columns| columns[index % columns.len()])
    }
}

impl Values<4> {
    pub fn get(&self, index: usize) -> f32 {
        let value = f32::from_le_bytes(self.raw.as_chunks::<4>().0[index]);
        self.quantity(index).map_or(value, |q| q.to_us_f32(value))
    }
}

impl Values<8> {
    pub fn get(&self, index: usize) -> f64 {
        let value = f64::from_le_bytes(self.raw.as_chunks::<8>().0[index]);
        self.quantity(index).map_or(value, |q| q.to_us(value))
    }
}

impl H5 {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        if std::fs::metadata(path).map_err(err)?.len() >= MMAP_THRESHOLD_BYTES
            && let Some((mapped, mmap)) = input::MappedInput::open(path)
        {
            let h5 = Self::from_storage(path, Arc::new(MmapStorage::new(mmap)), Some(mapped))?;
            h5.verify_source()?;
            return Ok(h5);
        }
        Self::open_in_memory(path)
    }

    /// Own the complete file so replacing it in place cannot invalidate this view.
    pub fn open_in_memory(path: &std::path::Path) -> Result<Self> {
        let source = BytesStorage::new(std::fs::read(path).map_err(err)?);
        Self::from_storage(path, Arc::new(source), None)
    }

    fn from_storage(
        path: &std::path::Path,
        source: DynStorage,
        mapped: Option<input::MappedInput>,
    ) -> Result<Self> {
        Ok(Self {
            file: Hdf5File::from_storage(source.clone()).map_err(err)?,
            source_path: Some(path.to_path_buf()),
            source,
            mapped,
            members_cache: Mutex::new(HashMap::new()),
            raw_cache: Mutex::new(HashMap::new()),
            us_view: false,
        })
    }

    /// Verify the path still names the mapped input, with unchanged length and mtime.
    /// Call after solving, before publishing. This cannot make concurrent truncation safe.
    pub fn verify_source(&self) -> Result<()> {
        if let (Some(mapped), Some(path)) = (&self.mapped, self.source_path()) {
            mapped.verify(path)?;
        }
        Ok(())
    }

    /// Release the HDF buffers while keeping a mapped input's identity for a
    /// final check after a long solve or several independent decoding passes.
    pub fn into_mapped_input(self) -> Option<MappedInput> {
        self.mapped
    }

    /// Raw bytes of this exact open snapshot, including any HDF5 user block.
    pub fn source_storage(&self) -> &dyn hdf5_reader::storage::Storage {
        self.source.as_ref()
    }

    /// From here on, read the float values of this SI plan in US Customary units, as HEC-RAS
    /// converts them when it reads the plan ([`crate::units`]): every float dataset, float
    /// compound member and float attribute read through this file. Integer and text values, and
    /// the comparisons of stored bytes ([`Self::difference`], [`Self::canonical`]), are the
    /// file's own. A float dataset or compound member the units module does not name is refused.
    pub fn present_si_as_us_customary(&mut self) {
        self.us_view = true;
    }

    /// Whether float values are converted from SI units as they are read.
    pub fn presents_us_customary_view(&self) -> bool {
        self.us_view
    }

    fn si_columns(&self, path: &str, shape: &[u64]) -> Result<Option<&'static [Quantity]>> {
        if !self.us_view {
            return Ok(None);
        }
        let name = path.trim_matches('/');
        let columns = crate::units::dataset(name)
            .ok_or_else(|| format!("{name}: no SI unit conversion is defined for this dataset"))?;
        if columns.len() > 1 && shape.last().copied() != Some(columns.len() as u64) {
            return Err(format!(
                "{name}: {} columns expected for the SI unit conversion, shape {shape:?}",
                columns.len()
            ));
        }
        Ok(Some(columns))
    }

    /// The source HDF5 path on disk, if opened from a file.
    pub fn source_path(&self) -> Option<&std::path::Path> {
        self.source_path.as_deref()
    }

    pub fn root(&self) -> Result<Group> {
        self.file.root_group().map_err(err)
    }

    /// Finds a group or dataset by slash-separated path ("" is the root group).
    pub fn find(&self, path: &str) -> Result<Option<Node>> {
        let mut g = self.root()?;
        let mut at = String::new();
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        for (i, part) in parts.iter().enumerate() {
            let members = self.group_members(&at, &g)?;
            let (groups, datasets) = &*members;
            if let Some(child) = groups.iter().find(|c| c.name() == *part) {
                g = child.clone();
                if !at.is_empty() {
                    at.push('/');
                }
                at.push_str(part);
                continue;
            }
            if i + 1 == parts.len()
                && let Some(d) = datasets.iter().find(|d| d.name() == *part)
            {
                return Ok(Some(Node::Dataset(Box::new(d.clone()))));
            }
            return Ok(None);
        }
        Ok(Some(Node::Group(g)))
    }

    fn group_members(&self, path: &str, g: &Group) -> Result<Arc<Members>> {
        if let Some(m) = self.members_cache.lock().map_err(err)?.get(path) {
            return Ok(m.clone());
        }
        let m = Arc::new(g.members().map_err(err)?);
        self.members_cache
            .lock()
            .map_err(err)?
            .insert(path.to_owned(), m.clone());
        Ok(m)
    }

    pub fn group(&self, path: &str) -> Result<Option<Group>> {
        Ok(match self.find(path)? {
            Some(Node::Group(g)) => Some(g),
            _ => None,
        })
    }

    pub fn dataset(&self, path: &str) -> Result<Option<Dataset>> {
        Ok(match self.find(path)? {
            Some(Node::Dataset(d)) => Some(*d),
            _ => None,
        })
    }

    pub fn exists(&self, path: &str) -> Result<bool> {
        Ok(self.find(path)?.is_some())
    }

    /// Attributes of the object at `path` (empty when absent).
    pub fn attrs(&self, path: &str) -> Result<BTreeMap<String, Value>> {
        let mut attrs = match self.find(path)? {
            Some(Node::Group(g)) => attrs_of(g.raw_attributes().map_err(err)?),
            Some(Node::Dataset(d)) => attrs_of(d.raw_attributes().map_err(err)?),
            None => BTreeMap::new(),
        };
        if self.us_view {
            let object = path.trim_matches('/');
            for (name, value) in &mut attrs {
                us_attribute(object, name, value);
            }
        }
        Ok(attrs)
    }

    /// A dataset's logical bytes. Native v1-B-tree deflate layouts take the fast chunked read
    /// (`fast_unsteady_h5::chunked`, one B-tree walk and a reused inflate state; cached here by
    /// path); anything else reads through `hdf5-reader`, which caches decoded datasets itself.
    fn raw_bytes(&self, path: &str, d: &Dataset) -> Result<Arc<Vec<u8>>> {
        if let Some(raw) = self.raw_cache.lock().map_err(err)?.get(path) {
            return Ok(raw.clone());
        }
        match fast_unsteady_h5::chunked::read_v1_deflate(&self.file, d) {
            Some(raw) => {
                let raw = Arc::new(raw);
                self.raw_cache
                    .lock()
                    .map_err(err)?
                    .insert(path.to_owned(), raw.clone());
                Ok(raw)
            }
            None => Ok(Arc::new(d.read_raw_bytes().map_err(err)?)),
        }
    }

    /// The first difference between the object at `path` in this file and in `other`, or `None`
    /// when both hold the same groups and datasets, by name, with the same attributes (name,
    /// datatype, dataspace and bytes) and, for each dataset, the same datatype, shape and logical
    /// bytes. Storage (chunking, compression, member order in the file) is not compared. Nothing
    /// read here is cached.
    pub fn difference(&self, other: &H5, path: &str) -> Result<Option<String>> {
        self.compare(other, path, Comparison::Exact)
    }

    /// As [`H5::difference`], except that an attribute named in [`COMPILE_STAMPS`] is skipped
    /// in both files when it is a scalar string holding a `DDMMMYYYY HH:MM:SS` time in each.
    /// Every other attribute, and every dataset, is compared as there. Plans compiled from one
    /// geometry at different times are then on one mesh; a stamp with another value or type in
    /// one file is still a difference, as it is kept in that file only.
    pub fn mesh_difference(&self, other: &H5, path: &str) -> Result<Option<String>> {
        self.compare(other, path, Comparison::Mesh)
    }

    /// As [`H5::mesh_difference`], allowing only the storm loss layers, land cover and
    /// Manning's n (column 3 of a four-column f32 face table) to vary.
    pub fn topology_difference(&self, other: &H5, path: &str) -> Result<Option<String>> {
        self.compare(other, path.trim_matches('/'), Comparison::Topology)
    }

    /// Prefilter for the exact geometry cache. A Monte Carlo batch should not compare
    /// every pair of large meshes. A hit still requires a full mesh comparison.
    pub(crate) fn storm_hint(&self) -> Result<u64> {
        use std::hash::{DefaultHasher, Hasher};
        let mut hash = DefaultHasher::new();
        let (mut areas, _) = self.members("Geometry/2D Flow Areas")?;
        areas.sort();
        for area in areas {
            for name in [FACE_TABLE, "Infiltration/Curve Number"] {
                let path = format!("Geometry/2D Flow Areas/{area}/{name}");
                if let Some(d) = self.dataset(&path)? {
                    hash.write(&self.comparison_bytes(&d)?);
                }
            }
        }
        Ok(hash.finish())
    }

    fn comparison_bytes(&self, d: &Dataset) -> Result<Vec<u8>> {
        match fast_unsteady_h5::chunked::read_v1_deflate(&self.file, d) {
            Some(raw) => Ok(raw),
            None => d.read_raw_bytes().map_err(err),
        }
    }

    /// Append a record of the object at `path` to `out`, equal for two files exactly when
    /// [`H5::difference`] finds none between them: every group and dataset by path, with its
    /// attributes (name, datatype, dataspace and bytes) and, for a dataset, its datatype, shape
    /// and logical bytes. `skip` leaves out an object (`skip(path, None)`), or one attribute of
    /// it (`skip(path, Some(name))`). Every field carries its length, so no two trees run
    /// together.
    pub fn canonical(
        &self,
        path: &str,
        skip: &dyn Fn(&str, Option<&str>) -> bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        fn field(out: &mut Vec<u8>, bytes: &[u8]) {
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        fn shape(out: &mut Vec<u8>, dims: &[u64]) {
            out.extend_from_slice(&(dims.len() as u64).to_le_bytes());
            out.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        }
        fn attributes(out: &mut Vec<u8>, attrs: &RawAttrs) {
            out.extend_from_slice(&(attrs.len() as u64).to_le_bytes());
            for (name, (datatype, dims, simple, null, bytes)) in attrs {
                field(out, name.as_bytes());
                field(out, datatype);
                shape(out, dims);
                out.extend([u8::from(*simple), u8::from(*null)]);
                field(out, bytes);
            }
        }
        if skip(path, None) {
            return Ok(());
        }
        let node = self.find(path)?;
        out.push(match &node {
            None => 0,
            Some(Node::Group(_)) => 1,
            Some(Node::Dataset(_)) => 2,
        });
        field(out, path.as_bytes());
        let kept = |raw| {
            let mut attrs = raw_attrs(raw);
            attrs.retain(|name, _| !skip(path, Some(name)));
            attrs
        };
        match node {
            None => {}
            Some(Node::Group(g)) => {
                attributes(out, &kept(g.raw_attributes().map_err(err)?));
                let (groups, datasets) = g.members().map_err(err)?;
                let mut names: Vec<_> = groups.iter().map(|g| g.name().to_owned()).collect();
                names.extend(datasets.iter().map(|d| d.name().to_owned()));
                names.sort();
                for name in names {
                    let child = if path.is_empty() {
                        name
                    } else {
                        format!("{path}/{name}")
                    };
                    self.canonical(&child, skip, out)?;
                }
                // The end of this group's members.
                out.push(3);
            }
            Some(Node::Dataset(d)) => {
                attributes(out, &kept(d.raw_attributes().map_err(err)?));
                field(out, &d.raw_datatype().map_err(err)?);
                shape(out, d.shape());
                field(out, &self.raw_bytes(path, &d)?);
            }
        }
        Ok(())
    }

    fn compare(&self, other: &H5, path: &str, mode: Comparison) -> Result<Option<String>> {
        let at = |what: &str| Ok(Some(format!("{path}: {what}")));
        let attrs = |raw| {
            let mut attrs = raw_attrs(raw);
            if mode != Comparison::Exact {
                attrs.retain(|name, attr| !is_compile_stamp(name, attr));
            }
            attrs
        };
        match (self.find(path)?, other.find(path)?) {
            (None, None) => Ok(None),
            (Some(Node::Group(a)), Some(Node::Group(b))) => {
                if attrs(a.raw_attributes().map_err(err)?)
                    != attrs(b.raw_attributes().map_err(err)?)
                {
                    return at("attributes differ");
                }
                let names = |g: &Group| -> Result<(Vec<String>, Vec<String>)> {
                    let (groups, datasets) = g.members().map_err(err)?;
                    let sorted = |mut v: Vec<String>| {
                        if mode == Comparison::Topology {
                            v.retain(|name| !storm_layer(path, name));
                        }
                        v.sort();
                        v
                    };
                    Ok((
                        sorted(groups.iter().map(|g| g.name().to_owned()).collect()),
                        sorted(datasets.iter().map(|d| d.name().to_owned()).collect()),
                    ))
                };
                let (ga, da) = names(&a)?;
                if (ga.clone(), da.clone()) != names(&b)? {
                    return at("members differ");
                }
                for child in ga.iter().chain(&da) {
                    let child = if path.is_empty() {
                        child.clone()
                    } else {
                        format!("{path}/{child}")
                    };
                    if let Some(d) = self.compare(other, &child, mode)? {
                        return Ok(Some(d));
                    }
                }
                Ok(None)
            }
            (Some(Node::Dataset(a)), Some(Node::Dataset(b))) => {
                if attrs(a.raw_attributes().map_err(err)?)
                    != attrs(b.raw_attributes().map_err(err)?)
                {
                    return at("attributes differ");
                }
                let dt = a.raw_datatype().map_err(err)?;
                if dt != b.raw_datatype().map_err(err)? {
                    return at("datatypes differ");
                }
                if a.shape() != b.shape() {
                    return at("shapes differ");
                }
                let left = self.comparison_bytes(&a)?;
                let right = other.comparison_bytes(&b)?;
                if mode == Comparison::Topology
                    && path
                        .rsplit_once('/')
                        .is_some_and(|(parent, name)| area_group(parent) && name == FACE_TABLE)
                {
                    let [rows, 4] = a.shape() else {
                        return at("expected four face table columns");
                    };
                    if dt.len() < 8
                        || dt[0] & 0xf != 1
                        || dt[4..8] != 4u32.to_le_bytes()
                        || rows.checked_mul(16) != Some(left.len() as u64)
                        || left.len() != right.len()
                    {
                        return at("expected f32 face table rows");
                    }
                    // Compare bytes, including signed zero and the last row.
                    if left
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .zip(right.as_chunks::<16>().0)
                        .any(|(l, r)| l[..12] != r[..12])
                    {
                        return at("face elevation, area or wetted perimeter differs");
                    }
                } else if left != right {
                    return at("values differ");
                }
                Ok(None)
            }
            (Some(_), None) | (None, Some(_)) => at("present in one file only"),
            _ => at("a group in one file, a dataset in the other"),
        }
    }

    /// Child group names and child dataset names of a group.
    pub fn members(&self, path: &str) -> Result<(Vec<String>, Vec<String>)> {
        let Some(g) = self.group(path)? else {
            return Ok((Vec::new(), Vec::new()));
        };
        let (groups, datasets) = g.members().map_err(err)?;
        Ok((
            groups.iter().map(|g| g.name().to_owned()).collect(),
            datasets.iter().map(|d| d.name().to_owned()).collect(),
        ))
    }

    /// Shape of a dataset, if it exists.
    pub fn shape(&self, path: &str) -> Result<Option<Vec<u64>>> {
        Ok(self.dataset(path)?.map(|d| d.shape().to_vec()))
    }

    /// Reads a little-endian 32-bit float dataset: (shape, row-major values).
    pub fn f32_array(&self, path: &str) -> Result<(Vec<u64>, Vec<f32>)> {
        let (shape, raw) = self.numeric_raw(path, 1, 4)?;
        let mut v: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if let Some(columns) = self.si_columns(path, &shape)? {
            for (index, value) in v.iter_mut().enumerate() {
                *value = columns[index % columns.len()].to_us_f32(*value);
            }
        }
        Ok((shape, v))
    }

    /// Reads an eight-bit integer flag dataset: (shape, row-major bytes).
    pub fn u8_array(&self, path: &str) -> Result<(Vec<u64>, Vec<u8>)> {
        let (shape, raw) = self.numeric_raw(path, 0, 1)?;
        Ok((shape, Arc::unwrap_or_clone(raw)))
    }

    /// Reads a little-endian 64-bit float dataset: (shape, row-major values).
    pub fn f64_array(&self, path: &str) -> Result<(Vec<u64>, Vec<f64>)> {
        let (shape, raw) = self.numeric_raw(path, 1, 8)?;
        let mut values: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| f64::from_le_bytes(*bytes))
            .collect();
        if let Some(columns) = self.si_columns(path, &shape)? {
            for (index, value) in values.iter_mut().enumerate() {
                *value = columns[index % columns.len()].to_us(*value);
            }
        }
        Ok((shape, values))
    }

    /// Reads a little-endian signed 32-bit integer dataset: (shape, row-major values).
    pub fn i32_array(&self, path: &str) -> Result<(Vec<u64>, Vec<i32>)> {
        let (shape, raw) = self.numeric_raw(path, 0, 4)?;
        let v = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        Ok((shape, v))
    }

    /// [`H5::f32_array`], undecoded: the reader decodes the values it wants, on any thread.
    pub fn f32_values(&self, path: &str) -> Result<(Vec<u64>, Values<4>)> {
        let (shape, raw) = self.numeric_raw(path, 1, 4)?;
        let columns = self.si_columns(path, &shape)?;
        Ok((shape, Values { raw, columns }))
    }

    /// [`H5::f64_array`], undecoded.
    pub fn f64_values(&self, path: &str) -> Result<(Vec<u64>, Values<8>)> {
        let (shape, raw) = self.numeric_raw(path, 1, 8)?;
        let columns = self.si_columns(path, &shape)?;
        Ok((shape, Values { raw, columns }))
    }

    /// Forget the decompressed bytes of a dataset that no reader is expected to ask for again; a
    /// later read takes them from the file. The property tables of a large mesh are gigabytes.
    pub fn release(&self, path: &str) {
        if let Ok(mut cache) = self.raw_cache.lock() {
            cache.remove(path);
        }
    }

    fn numeric_raw(&self, path: &str, class: u8, size: usize) -> Result<(Vec<u64>, Arc<Vec<u8>>)> {
        let d = self
            .dataset(path)?
            .ok_or_else(|| format!("missing dataset {path}"))?;
        let dt = d.raw_datatype().map_err(err)?;
        if dt.len() < 8 || dt[0] & 0x0f != class {
            return Err(format!("{path}: datatype class is not {class}"));
        }
        if dt[1] & 0x01 != 0 {
            return Err(format!("{path}: big-endian data is not supported"));
        }
        let el = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
        if el != size {
            return Err(format!("{path}: element size {el}, expected {size}"));
        }
        let shape = d.shape().to_vec();
        let raw = self.raw_bytes(path, &d)?;
        let want = shape.iter().product::<u64>() as usize * size;
        if raw.len() != want {
            return Err(format!("{path}: {} bytes, expected {want}", raw.len()));
        }
        Ok((shape, raw))
    }

    /// The `Use Momentum` option of each culvert or gate group in `path`. HEC-RAS 6.6 has no such
    /// option and writes no such member, so every group reads as off.
    pub fn momentum_option(&self, path: &str) -> Result<Vec<f64>> {
        const OPTION: &str = "Use Momentum";
        let d = self
            .dataset(path)?
            .ok_or_else(|| format!("missing dataset {path}"))?;
        let members = compound_members(&d.raw_datatype().map_err(err)?)?;
        if members.iter().any(|m| m.name == OPTION) {
            return self.compound_number(path, OPTION);
        }
        let rows = self
            .shape(path)?
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
        Ok(vec![0.0; rows as usize])
    }

    /// Reads one numeric member (f32 or i32/u8 integer) of a compound dataset as f64 per record.
    pub fn compound_number(&self, path: &str, field: &str) -> Result<Vec<f64>> {
        let d = self
            .dataset(path)?
            .ok_or_else(|| format!("missing dataset {path}"))?;
        let dt = d.raw_datatype().map_err(err)?;
        let members = compound_members(&dt)?;
        let size = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
        let m = members
            .iter()
            .find(|m| m.name == field)
            .ok_or_else(|| format!("{path}: no compound member {field}"))?;
        let raw = self.raw_bytes(path, &d)?;
        let n = raw.len().checked_div(size).unwrap_or(0);
        // A float member of an SI plan converts as its quantity; integers are counts and indexes.
        let quantity = if self.us_view && m.class == 1 {
            let name = path.trim_matches('/');
            crate::units::compound_member(name, field).ok_or_else(|| {
                format!("{name}: no SI unit conversion is defined for member {field}")
            })?
        } else {
            Quantity::Same
        };
        (0..n)
            .map(|r| {
                let b = &raw[r * size + m.offset..r * size + m.offset + m.size];
                Ok(match (m.class, m.size) {
                    (1, 4) => {
                        f64::from(quantity.to_us_f32(f32::from_le_bytes(b.try_into().unwrap())))
                    }
                    (1, 8) => quantity.to_us(f64::from_le_bytes(b.try_into().unwrap())),
                    (0, 4) => f64::from(i32::from_le_bytes(b.try_into().unwrap())),
                    (0, 1) => f64::from(b[0]),
                    (0, 2) => f64::from(i16::from_le_bytes(b.try_into().unwrap())),
                    (c, s) => {
                        return Err(format!(
                            "{path}: member {field} has unsupported class {c} size {s}"
                        ));
                    }
                })
            })
            .collect()
    }

    /// Reads one f32 member of a compound dataset exactly (no widening round trip issues).
    pub fn compound_f32(&self, path: &str, field: &str) -> Result<Vec<f32>> {
        Ok(self
            .compound_number(path, field)?
            .into_iter()
            .map(|v| v as f32)
            .collect())
    }

    /// Whether a compound dataset has a member named `field`. A missing dataset has none.
    pub fn has_compound_member(&self, path: &str, field: &str) -> Result<bool> {
        let Some(d) = self.dataset(path)? else {
            return Ok(false);
        };
        let dt = d.raw_datatype().map_err(err)?;
        Ok(compound_members(&dt)?.iter().any(|m| m.name == field))
    }

    /// Reads the named fixed-string members of a compound dataset (one row per record).
    pub fn compound_strings(&self, path: &str, fields: &[&str]) -> Result<Vec<Vec<String>>> {
        let d = self
            .dataset(path)?
            .ok_or_else(|| format!("missing dataset {path}"))?;
        let dt = d.raw_datatype().map_err(err)?;
        let members = compound_members(&dt)?;
        let size = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
        let raw = self.raw_bytes(path, &d)?;
        let n = raw.len().checked_div(size).unwrap_or(0);
        let mut cols = Vec::new();
        for f in fields {
            let m = members
                .iter()
                .find(|m| m.name == *f)
                .ok_or_else(|| format!("{path}: no compound member {f}"))?;
            if m.class != 3 {
                return Err(format!("{path}: member {f} is not a fixed string"));
            }
            cols.push((m.offset, m.size));
        }
        Ok((0..n)
            .map(|r| {
                cols.iter()
                    .map(|(o, s)| trim_fixed(&raw[r * size + o..r * size + o + s]))
                    .collect()
            })
            .collect())
    }
}

/// One member of a compound datatype.
#[derive(Debug, Clone)]
pub struct Member {
    pub name: String,
    pub offset: usize,
    pub class: u8,
    pub size: usize,
}

/// Parses a compound datatype message (versions 1-3) into its members' names, offsets, classes
/// and sizes. Member types are read only as far as their own class and size.
pub fn compound_members(dt: &[u8]) -> Result<Vec<Member>> {
    if dt.len() < 8 || dt[0] & 0x0f != 6 {
        return Err("not a compound datatype".into());
    }
    let version = dt[0] >> 4;
    let n = u16::from_le_bytes([dt[1], dt[2]]) as usize;
    let size = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
    let mut at = 8;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let end = dt[at..]
            .iter()
            .position(|&c| c == 0)
            .ok_or("unterminated member name")?;
        let name = String::from_utf8_lossy(&dt[at..at + end]).into_owned();
        at += end + 1;
        if version < 3 {
            // Names are padded to a multiple of eight bytes.
            let len = end + 1;
            at += (8 - len % 8) % 8;
        }
        let offset = if version < 3 {
            let o = u32::from_le_bytes(dt[at..at + 4].try_into().unwrap()) as usize;
            at += 4;
            if version == 1 {
                // Dimensionality, reserved, permutation, reserved, four dimension sizes.
                at += 1 + 3 + 4 + 4 + 16;
            }
            o
        } else {
            let w = match size {
                0..=0xff => 1,
                0x100..=0xffff => 2,
                0x1_0000..=0xff_ffff => 3,
                _ => 4,
            };
            let mut b = [0u8; 4];
            b[..w].copy_from_slice(&dt[at..at + w]);
            at += w;
            u32::from_le_bytes(b) as usize
        };
        let class = dt[at] & 0x0f;
        let msize = u32::from_le_bytes(dt[at + 4..at + 8].try_into().unwrap()) as usize;
        at += datatype_len(&dt[at..])?;
        out.push(Member {
            name,
            offset,
            class,
            size: msize,
        });
    }
    Ok(out)
}

/// Encoded length of a (member) datatype message, for the classes HEC-RAS compounds use.
fn datatype_len(dt: &[u8]) -> Result<usize> {
    let class = dt[0] & 0x0f;
    Ok(match class {
        0 => 8 + 4,  // fixed point: offset, precision
        1 => 8 + 12, // floating point: offset, precision, exponent/mantissa layout, bias
        2 => 8 + 2,  // time
        3 => 8,      // string
        4 => 8 + 4,  // bitfield
        5 => {
            // opaque: NUL-terminated tag padded to eight bytes
            let end = dt[8..]
                .iter()
                .position(|&c| c == 0)
                .ok_or("bad opaque tag")?
                + 1;
            8 + end.div_ceil(8) * 8
        }
        c => return Err(format!("unsupported compound member datatype class {c}")),
    })
}
