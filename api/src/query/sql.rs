use crate::{
    datasource::clickhouse::{ClickHouse, Query},
    query::sort::SortDirection,
};

pub trait Column: Copy + Send + Sync + 'static {
    fn as_sql(&self) -> &'static str;
    fn kind(&self) -> ValueKind; // what type of value this column accepts
}

pub trait Table: Send + Sync + 'static {
    type Col: Column;
    /// Table to read e.g. `my_table`, or a subquery in parentheses that describes the rows
    /// (for joins or computed columns), usually `include_str!`'d from a `.sql` file
    /// e.g. `(SELECT ... FROM ... JOIN ...)`.
    const NAME: &'static str;
    /// Unique column used as the final ORDER BY key so OFFSET paging is stable.
    const TIE_BREAKER: &'static str;
    /// Where to read the returned rows from, when [`Self::NAME`] only holds the columns to
    /// filter and sort on (e.g. a narrow index table). Only the page's rows are read from it, by
    /// [`Self::TIE_BREAKER`], so expensive columns and joins cost one page, not every candidate.
    /// It must have the tie-breaker and every sort column. `None` returns rows from `NAME`.
    const ROW_SOURCE: Option<&'static str> = None;
    /// Display-only columns joined onto the page's rows after filtering, sorting and paging, so a
    /// join costs one page, not every candidate. A subquery in parentheses that reads `FROM paged`
    /// and keeps all its columns first, then appends the new ones, e.g.
    /// `(SELECT p.*, v.x AS x FROM paged AS p LEFT JOIN v ON v.id = p.vId)`. The added columns
    /// can't be filtered, sorted or searched on. Can't be combined with [`Self::ROW_SOURCE`].
    const PAGE_JOIN: Option<&'static str> = None;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValueKind {
    Str,
    U32,
    U64,
    I64,
    F64,
    StrArray,
    U64Array,
}

/// Separator placed between fields when building the search text, so a match
/// can't span two fields. It's the ASCII "unit separator", which won't appear in data.
const SEARCH_SEP: &str = r"'\x1F'";

/// SQL expression turning a text column into a single string, or `None` if
/// the column isn't text.
fn as_text_sql<C: Column>(col: C) -> Option<String> {
    let name = col.as_sql();
    match col.kind() {
        // `ifNull` because one NULL makes the whole concatenation NULL, which would
        // drop the row from every search. It's a no-op on non-Nullable columns.
        ValueKind::Str => Some(format!("ifNull({name}, '')")),
        ValueKind::StrArray => Some(format!("arrayStringConcat({name}, {SEARCH_SEP})")),
        ValueKind::U32 | ValueKind::U64 | ValueKind::I64 | ValueKind::F64 | ValueKind::U64Array => {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub enum Value {
    Str(String),
    U32(u32),
    U64(u64),
    I64(i64),
    F64(f64),
    StrArray(Vec<String>),
    U64Array(Vec<u64>),
}
impl Value {
    fn kind(&self) -> ValueKind {
        match self {
            Value::Str(_) => ValueKind::Str,
            Value::U32(_) => ValueKind::U32,
            Value::U64(_) => ValueKind::U64,
            Value::I64(_) => ValueKind::I64,
            Value::F64(_) => ValueKind::F64,
            Value::StrArray(_) => ValueKind::StrArray,
            Value::U64Array(_) => ValueKind::U64Array,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}
impl Op {
    fn as_sql(self) -> &'static str {
        match self {
            Op::Eq => "=",
            Op::Ne => "!=",
            Op::Lt => "<",
            Op::Le => "<=",
            Op::Gt => ">",
            Op::Ge => ">=",
        }
    }
}

pub enum Filter<C: Column> {
    /// `col op ?`
    Compare { col: C, op: Op, value: Value },
    /// Case-insensitive substring match of `term` against any of `cols`.
    Search { cols: Vec<C>, term: Value },
    /// `col IN ?`: the column equals one of `values`.
    In { col: C, values: Value },
    /// `col IN (subquery)`: the column equals one of the subquery's rows. The subquery's `?`s
    /// are bound to `values`, in order. Use it when the set of values is too big to send in the
    /// query, or already lives in another table.
    InSubquery {
        col: C,
        subquery: &'static str,
        values: Vec<Value>,
    },
    /// Case-insensitive substring match of `term` against `col`. With `negate`, the column
    /// must not contain `term`.
    Contains { col: C, term: Value, negate: bool },
    /// `col IS NULL`, or `col IS NOT NULL` when `null` is false. Binds no value.
    IsNull { col: C, null: bool },
}

impl<C: Column> Filter<C> {
    /// A comparison filter. Errors if the value's type doesn't match the column.
    #[allow(clippy::missing_errors_doc)]
    pub fn new(col: C, op: Op, value: Value) -> Result<Self, String> {
        if col.kind() != value.kind() {
            return Err(format!(
                "column {} expects {:?}, got {:?}",
                col.as_sql(),
                col.kind(),
                value.kind()
            ));
        }
        Ok(Self::Compare { col, op, value })
    }

    /// A text search filter. Errors if `cols` is empty or any column isn't text.
    #[allow(clippy::missing_errors_doc)]
    pub fn search(cols: Vec<C>, term: String) -> Result<Self, String> {
        if cols.is_empty() {
            return Err("search needs at least one column".to_string());
        }
        if let Some(col) = cols.iter().find(|c| as_text_sql(**c).is_none()) {
            return Err(format!("column {} is not searchable", col.as_sql()));
        }
        Ok(Self::Search {
            cols,
            term: Value::Str(term),
        })
    }

    /// An `IN` filter over a `U64` column. Errors if `col` isn't `U64`.
    #[allow(clippy::missing_errors_doc)]
    pub fn in_u64(col: C, values: Vec<u64>) -> Result<Self, String> {
        if col.kind() != ValueKind::U64 {
            return Err(format!(
                "column {} expects U64, got {:?}",
                col.as_sql(),
                col.kind()
            ));
        }
        Ok(Self::In {
            col,
            values: Value::U64Array(values),
        })
    }

    /// An `IN` filter over a `Str` column. Errors if `col` isn't `Str`.
    #[allow(clippy::missing_errors_doc)]
    pub fn in_str(col: C, values: Vec<String>) -> Result<Self, String> {
        if col.kind() != ValueKind::Str {
            return Err(format!(
                "column {} expects Str, got {:?}",
                col.as_sql(),
                col.kind()
            ));
        }
        Ok(Self::In {
            col,
            values: Value::StrArray(values),
        })
    }

    /// An `IN (subquery)` filter. `subquery` must contain one `?` per entry of `values`, which
    /// are bound in order. Errors if the counts differ.
    #[allow(clippy::missing_errors_doc)]
    pub fn in_subquery(col: C, subquery: &'static str, values: Vec<Value>) -> Result<Self, String> {
        let placeholders = subquery.matches('?').count();
        if placeholders != values.len() {
            return Err(format!(
                "subquery has {placeholders} `?` but {} values: {subquery}",
                values.len()
            ));
        }
        Ok(Self::InSubquery {
            col,
            subquery,
            values,
        })
    }

    /// A case-insensitive substring filter on a `Str` column: the column contains `term`,
    /// or with `negate`, doesn't. Errors if `col` isn't `Str`.
    #[allow(clippy::missing_errors_doc)]
    pub fn contains(col: C, term: String, negate: bool) -> Result<Self, String> {
        if col.kind() != ValueKind::Str {
            return Err(format!(
                "column {} expects Str, got {:?}",
                col.as_sql(),
                col.kind()
            ));
        }
        Ok(Self::Contains {
            col,
            term: Value::Str(term),
            negate,
        })
    }

    /// `col IS NULL`, or `col IS NOT NULL` when `null` is false.
    #[must_use]
    pub fn is_null(col: C, null: bool) -> Self { Self::IsNull { col, null } }

    /// The SQL condition, with one `?` placeholder for [`Self::value`] if it has a value.
    fn to_sql(&self) -> String {
        match self {
            Self::Compare { col, op, .. } => format!("{} {} ?", col.as_sql(), op.as_sql()),
            Self::Contains { col, negate, .. } => format!(
                "positionCaseInsensitiveUTF8({}, ?) {} 0",
                col.as_sql(),
                if *negate { "=" } else { ">" }
            ),
            Self::IsNull { col, null } => format!(
                "{} {}",
                col.as_sql(),
                if *null { "IS NULL" } else { "IS NOT NULL" }
            ),
            Self::In { col, .. } => format!("{} IN ?", col.as_sql()),
            Self::InSubquery { col, subquery, .. } => format!("{} IN ({subquery})", col.as_sql()),
            Self::Search { cols, .. } => {
                let fields = cols
                    .iter()
                    .filter_map(|c| as_text_sql(*c))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "positionCaseInsensitiveUTF8(concatWithSeparator({SEARCH_SEP}, {fields}), ?) > 0"
                )
            }
        }
    }

    /// The values bound to this filter's `?`s, in order. Empty if it has none.
    fn values(&self) -> &[Value] {
        match self {
            Self::Compare { value, .. }
            | Self::Search { term: value, .. }
            | Self::In { values: value, .. }
            | Self::Contains { term: value, .. } => std::slice::from_ref(value),
            Self::InSubquery { values, .. } => values,
            Self::IsNull { .. } => &[],
        }
    }
}

pub struct OrderBy<C: Column> {
    pub col: C,
    pub dir: SortDirection,
}

impl<C: Column> OrderBy<C> {
    /// One `ORDER BY` term per column, all in the same direction, in order.
    #[must_use]
    pub fn each(cols: &[C], dir: SortDirection) -> Vec<Self> {
        cols.iter().map(|&col| Self { col, dir }).collect()
    }
}

pub struct PageSpec<T: Table> {
    pub filters: Vec<Filter<T::Col>>,
    pub order_by: Vec<OrderBy<T::Col>>,
    pub offset: u64,
    pub limit: u64,
}

macro_rules! columns {
    ($name:ident { $($variant:ident => $sql:literal : $kind:ident),* $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($variant),* }
        impl Column for $name {
            fn as_sql(&self) -> &'static str {
                match self { $(Self::$variant => $sql),* }
            }
            fn kind(&self) -> ValueKind {
                match self { $(Self::$variant => ValueKind::$kind),* }
            }
        }
    };
}
pub(crate) use columns;

/// Declares an enum whose variants are a subset of a [`columns!`] enum, with the
/// same names, and generates `as_col()` mapping each variant to its column.
///
/// Attributes (docs, derives, `#[graphql(...)]`) on the enum and on each variant are
/// passed through, so this works for GraphQL enums that expose a choice of columns to clients.
///
/// ```ignore
/// column_subset! {
///     #[derive(Clone, Copy, Enum)]
///     pub enum SearchField => VariantCredibleSetCol {
///         StudyId,
///         #[graphql(name = "DISEASE_NAMES")]
///         DiseaseNames,
///     }
/// }
/// ```
macro_rules! column_subset {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident => $col:ident {
            $( $(#[$vmeta:meta])* $variant:ident ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis enum $name { $( $(#[$vmeta])* $variant ),* }
        impl $crate::query::search::SearchColumn for $name {
            type Col = $col;
            fn as_col(self) -> $col {
                match self { $(Self::$variant => $col::$variant),* }
            }
        }
    };
}
pub(crate) use column_subset;

const TEMPLATE: &str = include_str!("../sql/base_query.sql");

/// Table-independent, ready for batching.
pub struct Rendered {
    sql: String,
    offset: u64,
    limit: u64,
    where_binds: Vec<Value>,
}

impl<T: Table> PageSpec<T> {
    #[must_use]
    pub fn render(&self) -> Rendered {
        let where_sql = if self.filters.is_empty() {
            "1".to_string()
        } else {
            self.filters
                .iter()
                .map(Filter::to_sql)
                .collect::<Vec<_>>()
                .join(" AND ")
        };

        let mut order: Vec<String> = self
            .order_by
            .iter()
            .map(|o| format!("{} {}", o.col.as_sql(), o.dir.as_sql()))
            .collect();
        order.push(format!("{} ASC", T::TIE_BREAKER));

        let order_by = order.join(", ");
        const {
            assert!(
                T::ROW_SOURCE.is_none() || T::PAGE_JOIN.is_none(),
                "a table can't have both ROW_SOURCE and PAGE_JOIN"
            );
        }
        let tie = T::TIE_BREAKER;
        let rows = match (T::ROW_SOURCE, T::PAGE_JOIN) {
            (Some(source), _) => format!(
                "(SELECT * FROM {source} WHERE {tie} IN (SELECT {tie} FROM paged) \
                 ORDER BY {order_by})"
            ),
            // The join doesn't keep the page's order, so sort again.
            (None, Some(join)) => format!("(SELECT * FROM {join} ORDER BY {order_by})"),
            (None, None) => "paged".to_string(),
        };

        let sql = TEMPLATE
            .replace("{{table}}", T::NAME)
            .replace("{{where}}", &where_sql)
            .replace("{{order_by}}", &order_by)
            .replace("{{rows}}", &rows);
        debug_assert!(!sql.contains("{{"), "unfilled template slot");

        Rendered {
            sql,
            offset: self.offset,
            limit: self.limit,
            where_binds: self
                .filters
                .iter()
                .flat_map(|f| f.values().iter().cloned())
                .collect(),
        }
    }
}

fn bind_value(q: Query, v: &Value) -> Query {
    match v {
        Value::Str(s) => q.bind(s.as_str()),
        Value::U32(n) => q.bind(*n),
        Value::U64(n) => q.bind(*n),
        Value::I64(n) => q.bind(*n),
        Value::F64(n) => q.bind(*n),
        Value::StrArray(ss) => q.bind(ss.as_slice()),
        Value::U64Array(ns) => q.bind(ns.as_slice()),
    }
}

#[must_use]
pub fn build(ch: &ClickHouse, items: &[Rendered]) -> Query {
    let sql = items
        .iter()
        .map(|r| r.sql.as_str())
        .collect::<Vec<_>>()
        .join(" UNION ALL ");

    items
        .iter()
        .enumerate()
        .fold(ch.query_uncounted(&sql).positional(), |q, (i, r)| {
            let q = q.bind(r.offset).bind(r.limit).bind(i as u64);
            r.where_binds.iter().fold(q, bind_value)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A fake table used only by the tests.
    columns!(TestCol {
        Id    => "id"    : Str,
        Score => "score" : F64,
        Count => "count" : U64,
        Tags  => "tags"  : StrArray,
    });

    struct TestTable;
    impl Table for TestTable {
        type Col = TestCol;
        const NAME: &'static str = "test_table";
        const TIE_BREAKER: &'static str = "id";
    }

    fn spec(filters: Vec<Filter<TestCol>>, order_by: Vec<OrderBy<TestCol>>) -> PageSpec<TestTable> {
        PageSpec {
            filters,
            order_by,
            offset: 0,
            limit: 10,
        }
    }

    #[test]
    fn no_filters_renders_where_1() {
        let r = spec(vec![], vec![]).render();
        assert!(r.sql.contains("WHERE 1"), "sql was:\n{}", r.sql);
        assert!(r.where_binds.is_empty());
    }

    #[test]
    fn plain_table_selects_everything() {
        let r = spec(vec![], vec![]).render();
        assert!(
            r.sql.contains("SELECT *\n        FROM test_table\n"),
            "sql was:\n{}",
            r.sql
        );
    }

    #[test]
    fn subquery_source_fills_table_slot() {
        struct Sub;
        impl Table for Sub {
            type Col = TestCol;
            const NAME: &'static str = "(SELECT 1 AS id)";
            const TIE_BREAKER: &'static str = "id";
        }
        let r = PageSpec::<Sub> {
            filters: vec![],
            order_by: vec![],
            offset: 0,
            limit: 10,
        }
        .render();
        assert!(
            r.sql.contains("SELECT *\n        FROM (SELECT 1 AS id)\n"),
            "sql was:\n{}",
            r.sql
        );
    }

    #[test]
    fn rows_come_from_paged_without_a_row_source() {
        let r = spec(vec![], vec![]).render();
        assert!(
            r.sql.contains("FROM paged\nGROUP BY"),
            "sql was:\n{}",
            r.sql
        );
    }

    #[test]
    fn row_source_reads_only_the_page_in_order() {
        struct Narrow;
        impl Table for Narrow {
            type Col = TestCol;
            const NAME: &'static str = "narrow";
            const TIE_BREAKER: &'static str = "id";
            const ROW_SOURCE: Option<&'static str> = Some("wide");
        }
        let r = PageSpec::<Narrow> {
            filters: vec![],
            order_by: vec![OrderBy {
                col: TestCol::Score,
                dir: SortDirection::Descending,
            }],
            offset: 0,
            limit: 10,
        }
        .render();
        assert!(
            r.sql.contains(
                "FROM (SELECT * FROM wide WHERE id IN (SELECT id FROM paged) \
                 ORDER BY score DESC, id ASC)\nGROUP BY"
            ),
            "sql was:\n{}",
            r.sql
        );
        assert!(r.sql.contains("FROM narrow\n"), "sql was:\n{}", r.sql);
    }

    #[test]
    fn page_join_wraps_the_page_in_order() {
        struct Joined;
        impl Table for Joined {
            type Col = TestCol;
            const NAME: &'static str = "base";
            const TIE_BREAKER: &'static str = "id";
            const PAGE_JOIN: Option<&'static str> =
                Some("(SELECT p.*, e.x AS x FROM paged AS p LEFT JOIN extra AS e ON e.id = p.id)");
        }
        let r = PageSpec::<Joined> {
            filters: vec![],
            order_by: vec![OrderBy {
                col: TestCol::Score,
                dir: SortDirection::Descending,
            }],
            offset: 0,
            limit: 10,
        }
        .render();
        assert!(
            r.sql.contains(
                "FROM (SELECT * FROM (SELECT p.*, e.x AS x FROM paged AS p LEFT JOIN extra AS e \
                 ON e.id = p.id) ORDER BY score DESC, id ASC)\nGROUP BY"
            ),
            "sql was:\n{}",
            r.sql
        );
        // Filtering and paging still read the base table only.
        assert!(r.sql.contains("FROM base\n"), "sql was:\n{}", r.sql);
    }

    #[test]
    fn compare_rejects_value_of_wrong_type() {
        let result = Filter::new(TestCol::Score, Op::Eq, Value::Str("high".to_string()));

        let Err(msg) = result else {
            panic!("expected an error for a Str value on an F64 column");
        };
        assert_eq!(msg, "column score expects F64, got Str");
    }

    #[test]
    fn compare_accepts_value_of_right_type() {
        let result = Filter::new(TestCol::Score, Op::Gt, Value::F64(1.0));
        assert!(result.is_ok());
    }

    #[test]
    fn in_subquery_renders_subquery_and_binds_its_value() {
        let f = Filter::in_subquery(
            TestCol::Id,
            "SELECT arrayJoin(ids) FROM other WHERE key = ?",
            vec![Value::Str("k".to_string())],
        )
        .unwrap();
        assert_eq!(
            f.to_sql(),
            "id IN (SELECT arrayJoin(ids) FROM other WHERE key = ?)"
        );
        let r = spec(vec![f], vec![]).render();
        assert!(matches!(r.where_binds.as_slice(), [Value::Str(k)] if k == "k"));
    }

    #[test]
    fn in_subquery_rejects_wrong_number_of_placeholders() {
        assert!(Filter::in_subquery(TestCol::Id, "SELECT 1", vec![Value::U64(1)]).is_err());
        assert!(Filter::in_subquery(TestCol::Id, "SELECT ? + ?", vec![Value::U64(1)]).is_err());
        assert!(Filter::in_subquery(TestCol::Id, "SELECT ?", vec![]).is_err());
    }

    #[test]
    fn in_subquery_binds_several_values_in_order_after_earlier_filters() {
        let r = spec(
            vec![
                Filter::new(TestCol::Score, Op::Gt, Value::F64(1.0)).unwrap(),
                Filter::in_subquery(
                    TestCol::Id,
                    "SELECT id FROM other WHERE a = ? AND b IN ?",
                    vec![
                        Value::Str("a".to_string()),
                        Value::StrArray(vec!["b".to_string()]),
                    ],
                )
                .unwrap(),
            ],
            vec![],
        )
        .render();
        assert!(
            r.sql
                .contains("score > ? AND id IN (SELECT id FROM other WHERE a = ? AND b IN ?)"),
            "sql was:\n{}",
            r.sql
        );
        assert!(matches!(
            r.where_binds.as_slice(),
            [Value::F64(_), Value::Str(a), Value::StrArray(b)] if a == "a" && b == &["b"]
        ));
    }

    #[test]
    fn search_wraps_text_columns_in_if_null() {
        let f = Filter::search(vec![TestCol::Id, TestCol::Tags], "x".to_string()).unwrap();
        let sql = f.to_sql();
        assert!(sql.contains("ifNull(id, '')"), "sql was:\n{sql}");
        assert!(sql.contains("arrayStringConcat(tags,"), "sql was:\n{sql}");
    }

    #[test]
    fn in_u64_renders_in() {
        let f = Filter::in_u64(TestCol::Count, vec![1, 2]).unwrap();
        assert_eq!(f.to_sql(), "count IN ?");
    }

    #[test]
    fn in_u64_rejects_non_u64_column() {
        let Err(msg) = Filter::in_u64(TestCol::Id, vec![1]) else {
            panic!("expected an error for a Str column");
        };
        assert_eq!(msg, "column id expects U64, got Str");
    }

    #[test]
    fn in_str_renders_in() {
        let f = Filter::in_str(TestCol::Id, vec!["a".to_string(), "b".to_string()]).unwrap();
        assert_eq!(f.to_sql(), "id IN ?");
    }

    #[test]
    fn in_str_rejects_non_str_column() {
        let Err(msg) = Filter::in_str(TestCol::Count, vec!["a".to_string()]) else {
            panic!("expected an error for a U64 column");
        };
        assert_eq!(msg, "column count expects Str, got U64");
    }

    #[test]
    fn contains_renders_position_check() {
        let f = Filter::contains(TestCol::Id, "x".to_string(), false).unwrap();
        assert_eq!(f.to_sql(), "positionCaseInsensitiveUTF8(id, ?) > 0");
        let f = Filter::contains(TestCol::Id, "x".to_string(), true).unwrap();
        assert_eq!(f.to_sql(), "positionCaseInsensitiveUTF8(id, ?) = 0");
    }

    #[test]
    fn contains_rejects_non_str_column() {
        let Err(msg) = Filter::contains(TestCol::Score, "x".to_string(), false) else {
            panic!("expected an error for an F64 column");
        };
        assert_eq!(msg, "column score expects Str, got F64");
    }

    #[test]
    fn is_null_renders_and_binds_nothing() {
        assert_eq!(Filter::is_null(TestCol::Id, true).to_sql(), "id IS NULL");
        assert_eq!(
            Filter::is_null(TestCol::Id, false).to_sql(),
            "id IS NOT NULL"
        );
        let r = spec(vec![Filter::is_null(TestCol::Id, true)], vec![]).render();
        assert!(r.where_binds.is_empty());
    }

    #[test]
    fn binds_match_placeholders_when_mixing_is_null() {
        let r = spec(
            vec![
                Filter::is_null(TestCol::Id, false),
                Filter::new(TestCol::Score, Op::Gt, Value::F64(1.0)).unwrap(),
            ],
            vec![],
        )
        .render();
        assert!(
            r.sql.contains("id IS NOT NULL AND score > ?"),
            "sql was:\n{}",
            r.sql
        );
        assert!(matches!(r.where_binds.as_slice(), [Value::F64(_)]));
    }
}
