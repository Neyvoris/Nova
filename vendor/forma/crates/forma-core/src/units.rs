//! Model length units.
//!
//! Forma geometry is unitless internally: a coordinate of `1.0` means "one model unit".
//! The model unit defaults to the metre and can be set to anything
//! the export formats can describe (e.g. millimetres for a 3D-printed case). Exporters that
//! carry a unit (3MF, STEP) declare it; glTF (always metres by spec) is scaled from it;
//! OBJ/STL have no unit field and are written in model units.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Unit {
    Micrometer,
    Millimeter,
    Centimeter,
    #[default]
    Meter,
    Inch,
    Foot,
}

impl Unit {
    /// Parse a unit name (`m`, `mm`, `cm`, `um`, `in`, `ft` and common long forms), case-insensitive.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "m" | "meter" | "meters" | "metre" | "metres" => Ok(Self::Meter),
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Ok(Self::Millimeter),
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Ok(Self::Centimeter),
            "um" | "micron" | "microns" | "micrometer" | "micrometers" | "micrometre" | "micrometres" => {
                Ok(Self::Micrometer)
            }
            "in" | "inch" | "inches" => Ok(Self::Inch),
            "ft" | "foot" | "feet" => Ok(Self::Foot),
            other => Err(format!(
                "unknown unit '{other}' (valid: m, cm, mm, um, in, ft)"
            )),
        }
    }

    /// Length of one model unit in metres.
    pub fn meters_per_unit(self) -> f64 {
        match self {
            Self::Micrometer => 1e-6,
            Self::Millimeter => 1e-3,
            Self::Centimeter => 1e-2,
            Self::Meter => 1.0,
            Self::Inch => 0.0254,
            Self::Foot => 0.3048,
        }
    }

    /// Short symbol (`mm`, `m`, ...).
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Micrometer => "um",
            Self::Millimeter => "mm",
            Self::Centimeter => "cm",
            Self::Meter => "m",
            Self::Inch => "in",
            Self::Foot => "ft",
        }
    }

    /// Value of the 3MF core-spec `model/@unit` attribute.
    pub fn threemf_name(self) -> &'static str {
        match self {
            Self::Micrometer => "micron",
            Self::Millimeter => "millimeter",
            Self::Centimeter => "centimeter",
            Self::Meter => "meter",
            Self::Inch => "inch",
            Self::Foot => "foot",
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_aliases() {
        assert_eq!(Unit::parse("MM").unwrap(), Unit::Millimeter);
        assert_eq!(Unit::parse("metres").unwrap(), Unit::Meter);
        assert_eq!(Unit::parse("inches").unwrap(), Unit::Inch);
        assert_eq!(Unit::parse("micron").unwrap(), Unit::Micrometer);
        assert!(Unit::parse("parsec").is_err());
    }

    #[test]
    fn default_is_meter() {
        assert_eq!(Unit::default(), Unit::Meter);
        assert_eq!(Unit::Meter.meters_per_unit(), 1.0);
    }
}
