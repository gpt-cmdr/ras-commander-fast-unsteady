//! Local partial inertia for the finite-difference momentum equation (P1-02 §4.3).

use crate::Refusal;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Lpi {
    limit: f32,
    power: f32,
}

impl Lpi {
    pub(crate) fn read(path: &Path) -> Result<Option<Self>, Refusal> {
        let bytes = std::fs::read(path)
            .map_err(|e| Refusal::invalid(format!("{}: {e}", path.display())))?;
        Self::from_text(&String::from_utf8_lossy(&bytes))
    }

    pub(crate) fn from_text(text: &str) -> Result<Option<Self>, Refusal> {
        let mut lines = text.lines();
        if lines
            .by_ref()
            .find(|line| {
                line.trim() == "Mixed Flow - Acceleration term reduction based on Froude number"
            })
            .is_none()
        {
            return Ok(None);
        }
        let fields: Vec<_> = lines
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        match fields.as_slice() {
            ["F", ..] => Ok(None),
            ["T", power, limit, weight] => {
                let parse = |v: &str| {
                    v.parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .ok_or_else(|| Refusal::invalid(format!("invalid LPI parameter {v:?}")))
                };
                if parse(weight)? != 1.0 {
                    return Err(Refusal::unsupported(
                        "plan.lpi_weight",
                        "LPI weight differs from 1",
                        "P2",
                    ));
                }
                Ok(Some(Self {
                    limit: parse(limit)?,
                    power: parse(power)?,
                }))
            }
            _ => Err(Refusal::invalid("malformed mixed-flow sidecar record")),
        }
    }

    #[inline]
    pub(crate) fn froude(q: f32, area: f32, width: f32, gravity: f32) -> f32 {
        if area > 0.0 && area < 1.0e38 {
            let cube = crate::steady::hydpar::cube(area);
            crate::libm::powf(((q * q) * width) / (cube * gravity), 0.5)
        } else {
            0.0
        }
    }

    #[inline]
    pub(crate) fn sigma(self, fr: f32) -> f32 {
        if fr < self.limit {
            1.0 - crate::libm::powf(fr / self.limit, self.power)
        } else {
            0.0
        }
    }
}
