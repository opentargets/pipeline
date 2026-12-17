//! Shape check: each fetched row type against the ClickHouse types of the SQL it decodes.
//!
//! Rows decode positionally from `RowBinary` with validation off (clickhouse-rs#351), so a column
//! out of order, of another width or nullability misreads silently. With the `shape-check` feature
//! every fetch records its SQL and a tracer for its row type ([`record`]); the contract tests run
//! the query set, `DESCRIBE` each recorded SQL and compare ([`compare`]).

use std::{
    any::type_name,
    cell::Cell,
    collections::BTreeMap,
    fmt::Write as _,
    sync::{LazyLock, Mutex},
};

use clickhouse::{Row, query::Query};
use serde::de::DeserializeOwned;
use serde_reflection::{ContainerFormat, Format, Named, Registry, Samples, Tracer, TracerConfig};

type Trace = fn() -> Result<(Format, Registry), String>;

/// A fetch: the row type, its tracer and the SQL with its arguments bound.
#[derive(Clone)]
pub struct Fetch {
    pub rust: &'static str,
    pub trace: Trace,
    pub sql: String,
    /// The result columns are named after the row's fields; else only their positions count.
    pub named: bool,
}

static FETCHES: LazyLock<Mutex<BTreeMap<(&'static str, String), Fetch>>> =
    LazyLock::new(Mutex::default);

thread_local! {
    static TRACING: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread is tracing a row type: decoders that check values then accept any.
#[must_use]
pub fn tracing() -> bool { TRACING.get() }

/// Sets [`tracing`] while alive.
struct Tracing;

impl Tracing {
    fn start() -> Self {
        TRACING.set(true);
        Self
    }
}

impl Drop for Tracing {
    fn drop(&mut self) { TRACING.set(false); }
}

/// The integers the trace feeds to decoders, tried in turn: `serde_repr` enums reject a number
/// that is not a variant, and the API's start at 1.
const SAMPLE_INTEGERS: [i8; 3] = [1, 0, -1];

fn tracer(n: i8) -> Tracer {
    let u = n.unsigned_abs();
    Tracer::new(
        TracerConfig::default()
            .default_i8_value(n)
            .default_i16_value(n.into())
            .default_i32_value(n.into())
            .default_i64_value(n.into())
            .default_u8_value(u)
            .default_u16_value(u.into())
            .default_u32_value(u.into())
            .default_u64_value(u.into()),
    )
}

/// The format of `T` and of the types it names. An enum's variants need not all be traced: a
/// serde enum is reported whatever its variants.
fn trace<T: DeserializeOwned>() -> Result<(Format, Registry), String> {
    let _tracing = Tracing::start();
    let samples = Samples::new();
    let mut error = String::new();
    for n in SAMPLE_INTEGERS {
        let mut tracer = tracer(n);
        match tracer.trace_type::<T>(&samples) {
            Ok((format, _)) => return Ok((format, tracer.registry_unchecked())),
            Err(e) => error = format!("cannot trace: {e}"),
        }
    }
    Err(error)
}

/// Records a fetch of `T` rows by `query`, once per row type and SQL.
pub fn record<T: Row + DeserializeOwned>(query: &Query, named: bool) {
    let fields: Vec<String> = T::COLUMN_NAMES.iter().map(|c| format!("`{c}`")).collect();
    let sql = query
        .sql_display()
        .to_string()
        .replace("?fields", &fields.join(","));
    let rust = type_name::<T>();
    let fetch = Fetch {
        rust,
        trace: trace::<T>,
        sql: sql.clone(),
        named,
    };
    if let Ok(mut fetches) = FETCHES.lock() {
        fetches.entry((rust, sql)).or_insert(fetch);
    }
}

/// The fetches recorded so far, one per row type and SQL.
#[must_use]
pub fn fetches() -> Vec<Fetch> {
    FETCHES
        .lock()
        .map(|f| f.values().cloned().collect())
        .unwrap_or_default()
}

/// A ClickHouse type, as `DESCRIBE` prints it.
#[derive(Debug, Clone, PartialEq)]
pub enum ChType {
    Plain(String),
    Nullable(Box<ChType>),
    Array(Box<ChType>),
    Map(Box<ChType>, Box<ChType>),
    /// Elements with their names, when named.
    Tuple(Vec<(Option<String>, ChType)>),
    /// `Enum8` or `Enum16`, with its width in bytes.
    Enum(u8),
}

/// Parses a ClickHouse type. `LowCardinality` is dropped: it decodes as its inner type.
///
/// # Errors
/// The type is malformed.
pub fn parse(text: &str) -> Result<ChType, String> {
    let (t, rest) = parse_at(text.trim())?;
    if rest.trim().is_empty() {
        Ok(t)
    } else {
        Err(format!("trailing `{rest}` in `{text}`"))
    }
}

/// Splits `s` at the top-level commas, up to its closing parenthesis; returns the parts and what
/// follows the parenthesis.
fn args(s: &str) -> Result<(Vec<&str>, &str), String> {
    let (mut depth, mut quoted, mut start) = (0usize, false, 0usize);
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if quoted => i += 1,
            b'\'' => quoted = !quoted,
            b'(' if !quoted => depth += 1,
            b',' if !quoted && depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            b')' if !quoted => {
                if depth == 0 {
                    parts.push(s[start..i].trim());
                    return Ok((parts, &s[i + 1..]));
                }
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }
    Err(format!("unclosed `(` in `{s}`"))
}

fn parse_at(s: &str) -> Result<(ChType, &str), String> {
    let name_end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    let (name, rest) = s.split_at(name_end);
    let Some(inner) = rest.strip_prefix('(') else {
        return Ok((ChType::Plain(name.to_string()), rest));
    };
    let (parts, rest) = args(inner)?;
    let one = |i: usize| -> Result<ChType, String> {
        parse(
            parts
                .get(i)
                .ok_or_else(|| format!("`{name}` needs an argument"))?,
        )
    };
    let t = match name {
        "Nullable" => ChType::Nullable(Box::new(one(0)?)),
        "LowCardinality" => one(0)?,
        "Array" => ChType::Array(Box::new(one(0)?)),
        "Map" => ChType::Map(Box::new(one(0)?), Box::new(one(1)?)),
        "Enum8" => ChType::Enum(1),
        "Enum16" => ChType::Enum(2),
        "Tuple" => ChType::Tuple(parts.iter().map(|p| element(p)).collect::<Result<_, _>>()?),
        // Parameters that do not change the decoded width: precision, time zone, length.
        _ => ChType::Plain(name.to_string()),
    };
    Ok((t, rest))
}

/// A tuple element: `name Type`, `` `quoted name` Type `` or `Type`.
fn element(p: &str) -> Result<(Option<String>, ChType), String> {
    let p = p.trim();
    if let Some(quoted) = p.strip_prefix('`') {
        let end = quoted
            .find('`')
            .ok_or_else(|| format!("unclosed `` ` `` in `{p}`"))?;
        return Ok((Some(quoted[..end].to_string()), parse(&quoted[end + 1..])?));
    }
    let name_end = p.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
    match name_end {
        Some(i) if p.as_bytes()[i] == b' ' => {
            let (name, ty) = p.split_at(i);
            Ok((Some(name.trim_matches('`').to_string()), parse(ty)?))
        }
        _ => Ok((None, parse(p)?)),
    }
}

/// The `RowBinary` decodes a primitive of `ChType::Plain(name)` matches.
fn plain_matches(name: &str, f: &Format) -> bool {
    matches!(
        (name, f),
        ("String" | "FixedString", Format::Str | Format::Bytes)
            | ("Bool", Format::Bool)
            | ("UInt8", Format::U8)
            | ("UInt16" | "Date", Format::U16)
            | ("UInt32" | "DateTime" | "IPv4", Format::U32)
            | ("UInt64", Format::U64)
            | ("UInt128", Format::U128)
            | ("Int8", Format::I8)
            | ("Int16", Format::I16)
            | ("Int32" | "Date32", Format::I32)
            | ("Int64" | "DateTime64", Format::I64)
            | ("Int128", Format::I128)
            | ("Float32", Format::F32)
            | ("Float64", Format::F64)
    )
}

fn show(f: &Format) -> String {
    match f {
        Format::TypeName(n) => n.clone(),
        Format::Option(f) => format!("Option<{}>", show(f)),
        Format::Seq(f) => format!("Vec<{}>", show(f)),
        Format::Map { key, value } => format!("Map<{}, {}>", show(key), show(value)),
        Format::Tuple(fs) => format!("({})", fs.iter().map(show).collect::<Vec<_>>().join(", ")),
        other => format!("{other:?}"),
    }
}

/// Resolves a named type to its container, through newtypes.
fn resolve<'a>(f: &'a Format, registry: &'a Registry) -> Result<Resolved<'a>, String> {
    match f {
        Format::TypeName(name) => match registry.get(name) {
            Some(ContainerFormat::NewTypeStruct(inner)) => resolve(inner, registry),
            Some(ContainerFormat::Struct(fields)) => Ok(Resolved::Struct(fields)),
            Some(ContainerFormat::TupleStruct(fs)) => Ok(Resolved::Tuple(fs)),
            Some(ContainerFormat::Enum(_)) => Ok(Resolved::Enum(name)),
            Some(ContainerFormat::UnitStruct) => Ok(Resolved::Format(&Format::Unit)),
            None => Err(format!("`{name}` was not traced")),
        },
        Format::Tuple(fs) => Ok(Resolved::Tuple(fs)),
        Format::TupleArray { .. } => Err("fixed-size arrays are not checked".into()),
        other => Ok(Resolved::Format(other)),
    }
}

enum Resolved<'a> {
    Struct(&'a [Named<Format>]),
    Tuple(&'a [Format]),
    /// A serde enum: decodes a `Variant` index, not an `Enum8`/`Enum16` number.
    Enum(&'a str),
    Format(&'a Format),
}

/// Compares a column type with the Rust type decoding it; pushes `path: problem` per mismatch.
fn check(path: &str, ch: &ChType, f: &Format, registry: &Registry, out: &mut Vec<String>) {
    let resolved = match resolve(f, registry) {
        Ok(r) => r,
        Err(e) => return out.push(format!("{path}: {e}")),
    };
    let mut fail =
        |what: &str| out.push(format!("{path}: {} read as {}{what}", show_ch(ch), show(f)));
    match (ch, resolved) {
        (ChType::Nullable(c), Resolved::Format(Format::Option(inner))) => {
            check(path, c, inner, registry, out);
        }
        (ChType::Nullable(_), _) => fail(", which is not an Option"),
        (_, Resolved::Format(Format::Option(_))) => {
            fail(", which reads a null flag the column does not have");
        }
        (ChType::Array(c), Resolved::Format(Format::Seq(inner))) => {
            check(&format!("{path}[]"), c, inner, registry, out);
        }
        (ChType::Map(k, v), Resolved::Format(Format::Map { key, value })) => {
            check(&format!("{path}{{key}}"), k, key, registry, out);
            check(&format!("{path}{{value}}"), v, value, registry, out);
        }
        (ChType::Tuple(elements), Resolved::Struct(fields)) => {
            if elements.len() != fields.len() {
                fail(&format!(
                    ": {} elements, {} fields",
                    elements.len(),
                    fields.len()
                ));
                return;
            }
            for ((name, c), field) in elements.iter().zip(fields) {
                if let Some(name) = name
                    && *name != field.name
                {
                    out.push(format!(
                        "{path}.{}: element `{name}` in its place",
                        field.name
                    ));
                }
                check(
                    &format!("{path}.{}", field.name),
                    c,
                    &field.value,
                    registry,
                    out,
                );
            }
        }
        (ChType::Tuple(elements), Resolved::Tuple(fs)) => {
            if elements.len() != fs.len() {
                fail(&format!(
                    ": {} elements, {} fields",
                    elements.len(),
                    fs.len()
                ));
                return;
            }
            for (i, ((_, c), f)) in elements.iter().zip(fs).enumerate() {
                check(&format!("{path}.{i}"), c, f, registry, out);
            }
        }
        (ChType::Enum(1), Resolved::Format(Format::I8 | Format::U8))
        | (ChType::Enum(2), Resolved::Format(Format::I16 | Format::U16)) => {}
        (ChType::Plain(name), Resolved::Format(f)) if plain_matches(name, f) => {}
        (_, Resolved::Enum(name)) => {
            fail(&format!(" (serde enum `{name}` decodes a Variant index)"));
        }
        _ => fail(""),
    }
}

fn show_ch(ch: &ChType) -> String {
    match ch {
        ChType::Plain(n) => n.clone(),
        ChType::Nullable(c) => format!("Nullable({})", show_ch(c)),
        ChType::Array(c) => format!("Array({})", show_ch(c)),
        ChType::Map(k, v) => format!("Map({}, {})", show_ch(k), show_ch(v)),
        ChType::Tuple(es) => format!("Tuple({})", es.len()),
        ChType::Enum(w) => format!("Enum{}", u16::from(*w) * 8),
    }
}

/// Compares the columns a query returns, as `DESCRIBE` gives their names and types, with the row
/// type decoding them.
///
/// # Errors
/// The row type cannot be traced or a column type cannot be parsed.
pub fn compare(columns: &[(String, String)], fetch: &Fetch) -> Result<Vec<String>, String> {
    let (format, registry) = (fetch.trace)()?;
    let mut out = Vec::new();
    let parsed = columns
        .iter()
        .map(|(name, t)| Ok((name.clone(), parse(t)?)))
        .collect::<Result<Vec<_>, String>>()?;
    match resolve(&format, &registry)? {
        Resolved::Struct(fields) => {
            if parsed.len() != fields.len() {
                let _ = write!(
                    out.push_get(),
                    "{} columns, {} fields",
                    parsed.len(),
                    fields.len()
                );
            }
            for ((name, c), field) in parsed.iter().zip(fields) {
                if fetch.named && *name != field.name {
                    out.push(format!("{}: column `{name}` in its place", field.name));
                }
                check(&field.name, c, &field.value, &registry, &mut out);
            }
        }
        Resolved::Tuple(fs) if parsed.len() == fs.len() => {
            for ((name, c), f) in parsed.iter().zip(fs) {
                check(name, c, f, &registry, &mut out);
            }
        }
        _ if parsed.len() == 1 => check(&parsed[0].0, &parsed[0].1, &format, &registry, &mut out),
        _ => out.push(format!(
            "{} columns read as {}",
            parsed.len(),
            show(&format)
        )),
    }
    Ok(out)
}

trait PushGet {
    fn push_get(&mut self) -> &mut String;
}

impl PushGet for Vec<String> {
    fn push_get(&mut self) -> &mut String {
        self.push(String::new());
        self.last_mut().expect("just pushed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_named_tuples_and_enums() {
        let t = parse(
            "Array(Tuple(constraintType Enum8('lof' = 1, 'a,b' = 2), score Nullable(Float32), \
             m Map(LowCardinality(String), Array(UInt32))))",
        )
        .expect("parses");
        let ChType::Array(inner) = t else {
            panic!("{t:?}")
        };
        let ChType::Tuple(es) = *inner else { panic!() };
        assert_eq!(es[0], (Some("constraintType".into()), ChType::Enum(1)));
        assert_eq!(
            es[1].1,
            ChType::Nullable(Box::new(ChType::Plain("Float32".into())))
        );
        assert!(matches!(es[2].1, ChType::Map(..)));
    }

    #[derive(serde::Deserialize, clickhouse::Row)]
    #[serde(rename_all = "camelCase")]
    #[allow(dead_code)]
    struct Inner {
        constraint_type: String,
        score: Option<f64>,
    }

    #[derive(serde::Deserialize, clickhouse::Row)]
    #[allow(dead_code)]
    struct Outer {
        id: String,
        start: u32,
        inner: Vec<Inner>,
    }

    #[test]
    fn reports_order_width_nullability_and_enums() {
        let fetch = Fetch {
            rust: "Outer",
            trace: trace::<Outer>,
            sql: String::new(),
            named: true,
        };
        let columns = [
            ("id".into(), "Nullable(String)".into()),
            ("start".into(), "UInt32".into()),
            (
                "inner".into(),
                "Array(Tuple(score Nullable(Float32), constraintType Enum8('lof' = 1)))".into(),
            ),
        ];
        let problems = compare(&columns, &fetch).expect("compares");
        assert_eq!(
            problems,
            [
                "id: Nullable(String) read as Str, which is not an Option",
                "inner[].constraintType: element `score` in its place",
                "inner[].constraintType: Nullable(Float32) read as Str, which is not an Option",
                "inner[].score: element `constraintType` in its place",
                "inner[].score: Enum8 read as Option<F64>, which reads a null flag the column does not have",
            ]
        );
    }

    #[test]
    fn positional_fetches_skip_column_names_not_types() {
        let fetch = Fetch {
            rust: "Outer",
            trace: trace::<Outer>,
            sql: String::new(),
            named: false,
        };
        let columns = [
            ("query_id".into(), "String".into()),
            ("start".into(), "UInt64".into()),
            (
                "rows".into(),
                "Array(Tuple(constraintType Enum8('lof' = 1), score Nullable(Float32)))".into(),
            ),
        ];
        let problems = compare(&columns, &fetch).expect("compares");
        assert_eq!(
            problems,
            [
                "start: UInt64 read as U32",
                "inner[].constraintType: Enum8 read as Str",
                "inner[].score: Float32 read as F64",
            ]
        );
    }

    #[derive(serde::Deserialize, Clone, Copy)]
    #[serde(rename_all = "lowercase")]
    #[allow(dead_code)]
    enum Kind {
        Lof,
        Mis,
    }

    #[derive(serde::Deserialize, clickhouse::Row)]
    #[serde(rename_all = "camelCase")]
    #[allow(dead_code)]
    struct Enums {
        method: crate::entity::credible_set::FineMappingMethod,
        #[serde(deserialize_with = "crate::datasource::clickhouse::from_string")]
        by_name: Kind,
        native: Kind,
        after: Option<f64>,
    }

    #[test]
    fn traces_rows_with_numbered_named_and_serde_enums() {
        let fetch = Fetch {
            rust: "Enums",
            trace: trace::<Enums>,
            sql: String::new(),
            named: true,
        };
        let columns = [
            ("method".into(), "Enum8('PICS' = 1, 'SuSiE' = 2)".into()),
            ("byName".into(), "Enum8('lof' = 1, 'mis' = 2)".into()),
            ("native".into(), "Enum8('lof' = 1, 'mis' = 2)".into()),
            ("after".into(), "Nullable(Float32)".into()),
        ];
        let problems = compare(&columns, &fetch).expect("traces");
        assert_eq!(
            problems,
            [
                "byName: Enum8 read as Str",
                "native: Enum8 read as Kind (serde enum `Kind` decodes a Variant index)",
                "after: Float32 read as F64",
            ]
        );
        assert!(!tracing(), "tracing ends with the trace");
    }

    #[test]
    fn parses_backquoted_element_names() {
        let t = parse("Tuple(`my-field` String, score Float64)").expect("parses");
        assert_eq!(
            t,
            ChType::Tuple(vec![
                (Some("my-field".into()), ChType::Plain("String".into())),
                (Some("score".into()), ChType::Plain("Float64".into())),
            ])
        );
    }
}
