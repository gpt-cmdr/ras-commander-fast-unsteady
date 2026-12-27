//! Reads an existing HDF5 file into an in-memory [`File`] image that the writer can re-encode.
//!
//! The pre-solve plan HDF is copied into the results file this way: the solver's output is the
//! input plan HDF plus the `Results` groups, as native HEC-RAS writes it. Every object is kept with
//! its raw datatype message, payload bytes, storage layout, filters and fill value. Objects the
//! writer cannot reproduce (references, variable-length types, null dataspaces, external storage,
//! filters other than shuffle and deflate) are refused rather than approximated.
//!
//! Port of `export.rs` from the ras-commander plan pre-compute writer prototype, writing to memory
//! instead of a schema directory.

use crate::writer::{Attr, Chunk, ChunkBytes, Dataset, File, H5Type, Storage, Values};
use crate::{Error, Result};
use hdf5_reader::{
    Dataset as RDataset, Datatype, Hdf5File, RawAttribute,
    group::Group,
    messages::{HdfMessage, dataspace::DataspaceType, layout::DataLayout},
    object_header::ObjectHeader,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

struct Reader<'a> {
    file: &'a Hdf5File,
    /// Copy chunks as stored instead of decoding them into `Dataset::data`.
    passthrough: bool,
    /// When true, keep only the minimal mapping geometry & plan metadata (see [`crate::slim`]).
    minimal_geometry: bool,
    image: File,
    addresses: HashMap<u64, String>,
    exclude: Vec<String>,
}

fn encoded(datatype: &[u8], what: &str) -> Result<H5Type> {
    let width = datatype
        .get(4..8)
        .map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")))
        .ok_or_else(|| Error::new(format!("short datatype message for {what}")))?;
    if width == 0 {
        return Err(Error::new(format!("zero-width datatype for {what}")));
    }
    Ok(H5Type::Encoded {
        message: datatype.to_vec(),
        width,
    })
}

fn validate_fixed_type(datatype: &Datatype, what: &str) -> Result<()> {
    match datatype {
        Datatype::Reference { .. } | Datatype::VarLen { .. } => Err(Error::new(format!(
            "{what}: references and variable-length types are not supported by the writer"
        ))),
        Datatype::Compound { fields, .. } => {
            for field in fields {
                validate_fixed_type(&field.datatype, what)?;
            }
            Ok(())
        }
        Datatype::Array { base, .. } | Datatype::Enum { base, .. } => {
            validate_fixed_type(base, what)
        }
        _ => Ok(()),
    }
}

fn decode_attributes(owner: &str, attrs: Vec<RawAttribute>) -> Result<Vec<Attr>> {
    attrs
        .into_iter()
        .map(|item| {
            let (msg, datatype) = item.into_parts();
            let what = format!("{owner}@{}", msg.name);
            validate_fixed_type(&msg.datatype, &what)?;
            if msg.dataspace.dataspace_type == DataspaceType::Null {
                return Err(Error::new(format!("{what}: null attribute dataspace")));
            }
            let shape = (msg.dataspace.dataspace_type == DataspaceType::Simple)
                .then_some(msg.dataspace.dims.clone());
            let count = shape.as_deref().unwrap_or_default().iter().product::<u64>() as usize;
            let dtype = encoded(&datatype, &what)?;
            let width = match &dtype {
                H5Type::Encoded { width, .. } => *width as usize,
                _ => unreachable!(),
            };
            let expected = count
                .checked_mul(width)
                .ok_or_else(|| Error::new(format!("{what}: oversized attribute")))?;
            let bytes = msg
                .raw_data
                .get(..expected)
                .ok_or_else(|| Error::new(format!("{what}: short attribute payload")))?;
            Ok(Attr {
                name: msg.name,
                dtype,
                shape,
                values: Values::Bytes(bytes.to_vec()),
            })
        })
        .collect()
}

impl Reader<'_> {
    fn attributes(&self, owner: &str, attrs: Vec<RawAttribute>) -> Result<Vec<Attr>> {
        decode_attributes(owner, attrs)
    }

    /// Records the object's address; returns false (and records a hard link) when the object was
    /// already visited under another path.
    fn record_address(&mut self, path: &str, address: u64) -> bool {
        if let Some(target) = self.addresses.get(&address) {
            self.image
                .hard_links
                .push((path.to_owned(), target.clone()));
            return false;
        }
        self.addresses.insert(address, path.to_owned());
        true
    }

    fn visit_group(&mut self, path: &str, group: Group) -> Result<()> {
        if self.exclude.iter().any(|e| e == path) {
            return Ok(());
        }
        if self.minimal_geometry && !crate::slim::keep_minimal_group(path) {
            return Ok(());
        }
        if !self.record_address(path, group.address()) {
            return Ok(());
        }
        let attrs = self.attributes(path, group.raw_attributes()?)?;
        if path.is_empty() {
            self.image.attrs = attrs;
        } else {
            // Recorded even when empty, so that empty groups are re-created.
            self.image.group_attrs.push((path.to_owned(), attrs));
        }
        let (groups, datasets) = group.members()?;
        for child in groups {
            let p = join(path, child.name());
            self.visit_group(&p, child)?;
        }
        for dataset in datasets {
            let p = join(path, dataset.name());
            self.visit_dataset(&p, dataset)?;
        }
        Ok(())
    }

    fn visit_dataset(&mut self, name: &str, dataset: RDataset) -> Result<()> {
        if self.exclude.iter().any(|e| e == name) {
            return Ok(());
        }
        if self.minimal_geometry && !crate::slim::keep_minimal_dataset(name) {
            return Ok(());
        }
        if !self.record_address(name, dataset.address()) {
            return Ok(());
        }
        validate_fixed_type(dataset.dtype(), name)?;
        let sb = self.file.superblock();
        let header = ObjectHeader::parse_at_storage(
            self.file.storage(),
            dataset.address(),
            sb.offset_size,
            sb.length_size,
        )?;
        let mut deflate = None;
        let mut shuffle = false;
        let mut pipelines = 0;
        let mut v1_chunks = None;
        for message in header.messages {
            match message {
                HdfMessage::DataLayout(l) => {
                    if let DataLayout::Chunked {
                        address,
                        dims,
                        chunk_indexing: None,
                        ..
                    } = l.layout
                    {
                        v1_chunks = Some((address, dims));
                    }
                }
                // A header can list the pipeline message more than once; the first is the one
                // that applies, and later copies are checked to be identical in effect.
                HdfMessage::FilterPipeline(pipeline) if pipelines > 0 => {
                    let same =
                        pipeline
                            .filters
                            .iter()
                            .all(|f| match (f.id, f.client_data.as_slice()) {
                                (2, [_]) => shuffle,
                                (1, [level]) => deflate == Some(*level),
                                _ => false,
                            });
                    if !same {
                        return Err(Error::new(format!("{name}: conflicting filter pipelines")));
                    }
                }
                HdfMessage::FilterPipeline(pipeline) => {
                    pipelines += 1;
                    for filter in pipeline.filters {
                        match (filter.id, filter.client_data.as_slice()) {
                            (2, [_]) if !shuffle && deflate.is_none() => shuffle = true,
                            (1, [level]) if deflate.is_none() => deflate = Some(*level),
                            (id, cd) => {
                                return Err(Error::new(format!(
                                    "{name}: unsupported filter pipeline (filter {id}, client data {cd:?})"
                                )));
                            }
                        }
                    }
                }
                HdfMessage::Dataspace(space) if space.dataspace_type == DataspaceType::Null => {
                    return Err(Error::new(format!("{name}: null dataset dataspace")));
                }
                HdfMessage::ExternalFiles(_) => {
                    return Err(Error::new(format!("{name}: external dataset storage")));
                }
                _ => {}
            }
        }
        let attrs = self.attributes(name, dataset.raw_attributes()?)?;
        let shape = (!dataset.shape().is_empty()).then(|| dataset.shape().to_vec());
        let dtype = encoded(&dataset.raw_datatype()?, name)?;
        let chunks: Option<Vec<u64>> = dataset
            .chunks()
            .map(|dims| dims.into_iter().map(u64::from).collect());
        let max_shape = chunks.as_ref().map(|_| {
            dataset
                .max_dims()
                .unwrap_or_else(|| dataset.shape())
                .to_vec()
        });
        let width = match &dtype {
            H5Type::Encoded { width, .. } => *width as usize,
            _ => unreachable!(),
        };
        let explicit_fill = dataset.fill_value().and_then(|v| v.value.clone());
        let fill = explicit_fill.clone().unwrap_or_else(|| vec![0; width]);
        if fill.len() != width {
            return Err(Error::new(format!("{name}: fill value width mismatch")));
        }
        // Chunks indexed by a version 1 B-tree, all with every filter applied, are copied as
        // stored; anything else is decoded and re-encoded by the writer.
        let raw_chunks = match (&chunks, v1_chunks) {
            (Some(c), Some((address, dims))) if self.passthrough => self.raw_chunks(
                name,
                address,
                &dims,
                c.len(),
                sb.offset_size,
                sb.length_size,
            ),
            _ => None,
        };
        let data = if raw_chunks.is_some() {
            Vec::new()
        } else if let Some(data) = crate::chunked::read_v1_deflate(self.file, &dataset) {
            data
        } else {
            dataset.read_raw_bytes()?
        };
        self.image.datasets.push(Dataset {
            name: name.to_owned(),
            dtype,
            shape,
            max_shape,
            data,
            raw_chunks,
            fill,
            fill_is_explicit: explicit_fill.is_some(),
            storage: Storage {
                chunks,
                deflate,
                shuffle,
            },
            attrs,
        });
        Ok(())
    }
}

impl Reader<'_> {
    /// The stored chunks of a version-1-B-tree chunked dataset, verbatim, or `None` when any
    /// chunk has a filter skipped (nonzero filter mask) or lies outside the file.
    fn raw_chunks(
        &self,
        name: &str,
        address: u64,
        dims: &[u32],
        rank: usize,
        offset_size: u8,
        length_size: u8,
    ) -> Option<Arc<Vec<Chunk>>> {
        if address == u64::MAX {
            return Some(Arc::default());
        }
        let leaves = hdf5_reader::btree_v1::collect_btree_v1_leaves_storage(
            self.file.storage(),
            address,
            offset_size,
            length_size,
            Some(dims.len() as u32),
            dims,
            None,
        )
        .ok()?;
        let mut out = Vec::with_capacity(leaves.len());
        for (key, addr) in leaves {
            let hdf5_reader::btree_v1::BTreeV1Key::RawData {
                chunk_size,
                filter_mask,
                offsets,
            } = key
            else {
                return None;
            };
            if filter_mask != 0 || offsets.len() < rank {
                return None;
            }
            let bytes = self
                .file
                .storage()
                .read_range(addr, chunk_size as usize)
                .ok()?;
            out.push((offsets[..rank].to_vec(), ChunkBytes::Input(bytes)));
        }
        let _ = name;
        Some(Arc::new(out))
    }
}

fn join(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_owned()
    } else {
        format!("{parent}/{name}")
    }
}

/// Reads every group, dataset, attribute and hard link of an HDF5 file into a writer image.
pub fn read_image(path: &Path) -> Result<File> {
    read_image_excluding(path, &[])
}

/// As [`read_image`], skipping the subtrees at the given top-level paths (e.g. `Results`).
/// Every dataset's values are decoded into `Dataset::data`.
pub fn read_image_excluding(path: &Path, exclude: &[&str]) -> Result<File> {
    read(path, exclude, false)
}

/// As [`read_image_excluding`], for copying a file: chunked datasets indexed by a version 1
/// B-tree keep their stored (filtered) chunks in `Dataset::raw_chunks` and are not decoded
/// (`data` is empty). Re-encoding them unchanged writes the same chunk bytes; this took the
/// read-decompress-recompress of the plan image out of the solve (about 9 ms of 40 on
/// JunctionHydraulics p04).
pub fn read_image_passthrough(path: &Path, exclude: &[&str]) -> Result<File> {
    read(path, exclude, true)
}

/// As [`read_image_passthrough`], from a file that is already open in memory. The stored chunks
/// are views of its bytes, so the image holds no second copy of them.
pub fn read_open_image_passthrough(file: &Hdf5File, exclude: &[&str]) -> Result<File> {
    read_open(file, exclude, true, false)
}

/// Extract ONLY the minimal mapping geometry and `Plan Data` metadata from an open plan HDF
/// (using zero-recompression `raw_chunks` passthrough). Skips the multi-GB preprocessed hydraulic
/// property tables (`Faces Profile Values`, `Faces Area Elevation Values`,
/// `Cells Volume Elevation Values`), `Event Conditions`, and `RUN_PRODUCT_GROUPS`.
pub fn read_open_minimal_geometry(file: &Hdf5File, exclude: &[&str]) -> Result<File> {
    read_open(file, exclude, true, true)
}

/// Convenience wrapper over [`read_open_minimal_geometry`] for a file on disk.
pub fn read_minimal_geometry(path: &Path, exclude: &[&str]) -> Result<File> {
    let bytes = std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    read_open_minimal_geometry(&Hdf5File::from_vec(bytes)?, exclude)
}

/// Reads only the root group's attributes from an already-open HDF5 file, preserving each
/// attribute's exact raw datatype message, shape, and payload bytes (e.g. `File Type`,
/// `File Version`, `Units System`, `Projection`).
pub fn read_open_root_attributes(file: &Hdf5File) -> Result<Vec<Attr>> {
    let root = file.root_group()?;
    decode_attributes("", root.raw_attributes()?)
}

/// Build a tiny plan-metadata shell with an HDF5 External Link `Geometry -> shared_geometry:/Geometry`
/// (zero geometry bytes copied per storm; readable by `h5py` and `libhdf5`-based tools).
pub fn read_open_external_geometry_shell(
    file: &Hdf5File,
    exclude: &[&str],
    shared_geometry_path: &str,
) -> Result<File> {
    let mut exclude_with_geom: Vec<&str> = exclude.to_vec();
    if !exclude_with_geom.contains(&"Geometry") {
        exclude_with_geom.push("Geometry");
    }
    let mut image = read_open(file, &exclude_with_geom, true, true)?;
    image.external_links.push((
        "Geometry".to_owned(),
        shared_geometry_path.to_owned(),
        "/Geometry".to_owned(),
    ));
    Ok(image)
}

fn read(path: &Path, exclude: &[&str], passthrough: bool) -> Result<File> {
    // Parse from memory (one read instead of many small positioned reads).
    let bytes = std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    // `from_vec` keeps the buffer (`from_bytes` copied it); stored chunks are read through
    // the file's storage, which also accounts for a user block.
    read_open(&Hdf5File::from_vec(bytes)?, exclude, passthrough, false)
}

fn read_open(
    file: &Hdf5File,
    exclude: &[&str],
    passthrough: bool,
    minimal_geometry: bool,
) -> Result<File> {
    let mut reader = Reader {
        file,
        passthrough,
        minimal_geometry,
        image: File::default(),
        addresses: HashMap::new(),
        exclude: exclude
            .iter()
            .map(|s| s.trim_matches('/').to_owned())
            .collect(),
    };
    let root = file.root_group()?;
    reader.visit_group("", root)?;
    Ok(reader.image)
}

/// Removes every object at or below `prefix` (a slash-separated path without a leading slash).
pub fn remove_subtree(image: &mut File, prefix: &str) {
    let inside = |p: &str| p == prefix || p.starts_with(&format!("{prefix}/"));
    image.datasets.retain(|d| !inside(&d.name));
    image.group_attrs.retain(|(p, _)| !inside(p));
    image
        .hard_links
        .retain(|(alias, target)| !inside(alias) && !inside(target));
}

/// Lists the top-level group names of an image.
pub fn top_level_groups(image: &File) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let names = image.group_attrs.iter().map(|(p, _)| p.as_str()).chain(
        image
            .datasets
            .iter()
            .filter(|d| d.name.contains('/'))
            .map(|d| d.name.as_str()),
    );
    for p in names {
        let top = p.split('/').next().unwrap_or_default().to_owned();
        if !top.is_empty() && !out.contains(&top) {
            out.push(top);
        }
    }
    out
}
