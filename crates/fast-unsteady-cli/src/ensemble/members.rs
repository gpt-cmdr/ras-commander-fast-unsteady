//! One prepared plan with independent, absolute boundary ordinates.

use super::MAX_STORMS;
use fast_unsteady_2d::boundary::constants::{Constants, Lines};
use fast_unsteady_bundle::Bundle;
use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    members: Vec<Object<Member>>,
}

// Serde also accepts positional arrays for structs. Require named fields at both levels.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Fields<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Fields<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(serde::de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }
        d.deserialize_map(Fields(std::marker::PhantomData))
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Member {
    id: String,
    #[serde(default, deserialize_with = "ordinates")]
    flows: BTreeMap<String, f64>,
    #[serde(default, deserialize_with = "ordinates")]
    stages: BTreeMap<String, f64>,
}

// A map's ordinary deserializer silently keeps the last value of a repeated key.
fn ordinates<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, f64>, D::Error> {
    struct Ordinates;
    impl<'de> Visitor<'de> for Ordinates {
        type Value = BTreeMap<String, f64>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object mapping BC line names to numbers")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut result = BTreeMap::new();
            while let Some((name, value)) = map.next_entry::<String, f64>()? {
                if name.trim().is_empty() || !value.is_finite() {
                    return Err(M::Error::custom(
                        "expected a BC line name and a finite number",
                    ));
                }
                if result.insert(name.clone(), value).is_some() {
                    return Err(M::Error::custom(format!("duplicate BC line {name:?}")));
                }
            }
            Ok(result)
        }
    }
    d.deserialize_map(Ordinates)
}

fn parse(text: &str) -> Result<Vec<Member>, String> {
    let Object(Manifest { members }) = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if !(1..=MAX_STORMS).contains(&members.len()) {
        return Err(format!("expected 1 to {MAX_STORMS} members"));
    }
    let members: Vec<_> = members.into_iter().map(|Object(m)| m).collect();
    let mut ids = BTreeSet::new();
    for m in &members {
        let id = &m.id;
        let upper = id.to_ascii_uppercase();
        let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || matches!(
                upper.as_bytes(),
                [b'C', b'O', b'M', b'1'..=b'9'] | [b'L', b'P', b'T', b'1'..=b'9']
            );
        if id.is_empty()
            || id.len() > 128
            || reserved
            || !id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            return Err(format!("unsafe or empty member id {id:?}"));
        }
        if !ids.insert(upper) {
            return Err(format!("duplicate member id {id:?}"));
        }
        for (line, &value) in &m.flows {
            if value < 0.0 {
                return Err(format!("member {id:?}: negative flow on {line:?}"));
            }
            if m.stages.contains_key(line) {
                return Err(format!(
                    "member {id:?}: {line:?} occurs in both flows and stages"
                ));
            }
        }
    }
    Ok(members)
}

pub(super) fn read(path: &Path) -> Result<Vec<Member>, String> {
    std::fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|text| parse(&text))
        .map_err(|e| format!("--manifest {}: {e}", path.display()))
}

pub(super) fn prepare(bundle: &Bundle, members: &[Member]) -> Result<Vec<Constants>, String> {
    let lines = Lines::read(bundle)?;
    members
        .iter()
        .map(|m| {
            lines
                .prepare(&m.flows, &m.stages)
                .map_err(|e| format!("--manifest member {:?}: {e}", m.id))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_named_members_and_unambiguous_finite_ordinates() {
        for bad in [
            r#"{"members":[]}"#,
            r#"[[{"id":"x"}]]"#,
            r#"{"members":[["x",{},{}]]}"#,
            r#"{"members":[{}]}"#,
            r#"{"members":[{"id":""}]}"#,
            r#"{"members":[{"id":"../a"}]}"#,
            r#"{"members":[{"id":"a\\b"}]}"#,
            r#"{"members":[{"id":"a/b"}]}"#,
            r#"{"members":[{"id":"NUL"}]}"#,
            r#"{"members":[{"id":"x"},{"id":"x"}]}"#,
            r#"{"members":[{"id":"x"},{"id":"X"}]}"#,
            r#"{"members":[{"id":"x","flow":{}}]}"#,
            r#"{"members":[{"id":"x"}],"extra":true}"#,
            r#"{"members":[{"id":"x","flows":{"In":1,"In":2}}]}"#,
            r#"{"members":[{"id":"x","flows":{"In":1},"stages":{"In":2}}]}"#,
            r#"{"members":[{"id":"x","flows":{"In":-1}}]}"#,
            r#"{"members":[{"id":"x","flows":{"In":NaN}}]}"#,
            r#"{"members":[{"id":"x","stages":{"Out":Infinity}}]}"#,
            r#"{"members":[{"id":"x","stages":{"Out":1e500}}]}"#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let members = parse(r#"{"members":[{"id":"base"},{"id":"q100","flows":{"In":0,"Mid":10.5},"stages":{"Out":-2}}]}"#).unwrap();
        assert!(members[0].flows.is_empty());
        assert_eq!(members[1].flows["Mid"], 10.5);
        assert_eq!(members[1].stages["Out"], -2.0);
    }
}
