//! Infiltration and other losses: HEC-RAS 2025 0.1.0.5048-dev has none, so this mode has none.
//!
//! That release has no loss input among its layers, its plan settings or the groups of a prepared
//! file; its converter leaves out the infiltration of a HEC-RAS 6.x model; and a loss group added to
//! a prepared file by hand changes no bit of its result. There is nothing to compare a Curve Number,
//! Deficit and Constant or Green and Ampt method with. A file that does name one is refused, so that
//! no one takes a result without losses for one with them.
//!
//! Rain less its losses, worked out beforehand, can be given as gridded rain.

use fast_unsteady_bundle::hdf::H5;

use crate::quarantine::Mode2Error;

/// Words that name a loss, in the names of groups, datasets and attributes.
const NAMES: [&str; 8] = [
    "infiltration",
    "curve number",
    "ampt",
    "deficit",
    "impervious",
    "initial abstraction",
    "hydraulic conductivity",
    "soil",
];

/// Fails when anything under these groups is named after a loss, by its path.
pub fn refuse(h: &H5, groups: &[&str]) -> Result<(), Mode2Error> {
    let mut open: Vec<String> = groups.iter().map(|g| (*g).to_string()).collect();
    let bad = Mode2Error::Input;
    while let Some(path) = open.pop() {
        if !h.exists(&path).map_err(bad)? {
            continue;
        }
        let mut names: Vec<String> = h.attrs(&path).map_err(bad)?.into_keys().collect();
        let (inside, datasets) = h.members(&path).map_err(bad)?;
        names.extend(inside.iter().chain(&datasets).cloned());
        for name in &names {
            let lower = name.to_ascii_lowercase();
            if NAMES.iter().any(|word| lower.contains(word)) {
                return Err(bad(format!(
                    "{path}/{name}: infiltration and other losses are not modelled, and HEC-RAS \
                     2025 0.1.0.5048-dev has none; give the rain less its losses instead"
                )));
            }
        }
        open.extend(inside.iter().map(|name| format!("{path}/{name}")));
    }
    Ok(())
}
