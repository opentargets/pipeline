//! ClickHouse connector.

use clickhouse::{Client, RowOwned, RowRead, error::Result, query::Query as ChQuery, sql::Bind};
use serde::{
    Deserialize, Deserializer,
    de::{DeserializeOwned, IntoDeserializer},
};

use crate::{config::Config, server::metric_utils};

/// A ClickHouse client wrapper.
#[derive(Clone)]
pub struct ClickHouse(Client);

impl ClickHouse {
    /// Creates a new ClickHouse client from the given config.
    pub fn new(config: &Config) -> Self {
        let client = Client::default()
            .with_url(&config.clickhouse_url)
            .with_database(config.data_namespace())
            // We have to disable validation until clickhouse-rs adds named tuple support,
            // see: https://github.com/ClickHouse/clickhouse-rs/issues/351
            // Once support is added, check out all comments labelled with CHRSNAMEDTUPLE
            // because those require actions.
            .with_validation(false)
            .with_setting("wait_end_of_query", "1")
            .with_setting(
                "max_execution_time",
                config.clickhouse_max_execution_time.as_secs().to_string(),
            )
            .with_setting("cancel_http_readonly_queries_on_client_close", "1");
        tracing::info!(
            "clickhouse client initialized with url: {}",
            config.clickhouse_url
        );
        Self(client)
    }

    /// Returns the ClickHouse client.
    #[must_use]
    pub fn client(&self) -> &Client { &self.0 }

    /// Start a query. `?fields` expands to the row's columns, `?` binds a value,
    /// `sql::Identifier` binds table names from config.
    #[must_use]
    pub fn query(&self, sql: &str) -> Query {
        metric_utils::db_queries("clickhouse".to_string());
        Query::new(self.0.query(sql))
    }

    /// Start a query without counting it in the query metric.
    #[must_use]
    pub(crate) fn query_uncounted(&self, sql: &str) -> Query { Query::new(self.0.query(sql)) }

    /// Readiness probe.
    ///
    /// # Errors
    /// This function will return an error if the database is unreachable or unresponsive.
    pub async fn health(&self) -> Result<()> { self.0.query("SELECT 1").execute().await }
}

/// A ClickHouse query. With the `shape-check` feature, each fetch records its SQL and row type
/// for [`crate::datasource::shape`].
pub struct Query {
    inner: ChQuery,
    #[cfg_attr(
        not(feature = "shape-check"),
        expect(dead_code, reason = "read by the shape check")
    )]
    positional: bool,
}

impl Query {
    const fn new(inner: ChQuery) -> Self {
        Self {
            inner,
            positional: false,
        }
    }

    /// Marks the result columns as read by position only: their names are the SQL's (a batch
    /// template's `query_id`), not the row's fields, so the shape check skips them.
    #[must_use]
    pub fn positional(self) -> Self {
        Self {
            positional: true,
            ..self
        }
    }

    /// Binds `value` to the next `?`.
    #[must_use]
    pub fn bind(self, value: impl Bind) -> Self {
        Self {
            inner: self.inner.bind(value),
            ..self
        }
    }

    /// Executes the query and collects its rows.
    ///
    /// # Errors
    /// The query or the decoding of a row fails.
    pub async fn fetch_all<T>(self) -> Result<Vec<T>>
    where
        T: RowOwned + RowRead,
    {
        #[cfg(feature = "shape-check")]
        super::shape::record::<T>(&self.inner, !self.positional);
        self.inner.fetch_all().await
    }

    /// Executes the query and returns its first row, if any.
    ///
    /// # Errors
    /// The query or the decoding of the row fails.
    pub async fn fetch_optional<T>(self) -> Result<Option<T>>
    where
        T: RowOwned + RowRead,
    {
        #[cfg(feature = "shape-check")]
        super::shape::record::<T>(&self.inner, !self.positional);
        self.inner.fetch_optional().await
    }
}

/// Decode a 0/1 `UInt8` flag column as a `bool`, any value but 0 as `true`.
///
/// # Errors
/// If the column cannot be read as a `UInt8`.
pub fn flag<'de, D>(d: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(u8::deserialize(d)? != 0)
}

/// Decode a `Nullable(UInt8)` flag column as an `Option<bool>`, as [`flag`] does.
///
/// # Errors
/// If the column cannot be read as a `Nullable(UInt8)`.
pub fn optional_flag<'de, D>(d: D) -> Result<Option<bool>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<u8>::deserialize(d)?.map(|v| v != 0))
}

/// Decode a ClickHouse `String` column into a serde enum by name.
///
/// # Errors
/// This function will return an error if the string does not match any variant of the enum.
pub fn from_string<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    let s = String::deserialize(d)?;
    enum_by_name(s)
}

/// Decodes `s` as the enum variant it names. While the shape check traces a row type, a name the
/// trace made up decodes as the first variant, so the rest of the row is traced too.
///
/// # Errors
/// `s` names no variant of `T`.
pub(crate) fn enum_by_name<T, E>(s: String) -> Result<T, E>
where
    T: DeserializeOwned,
    E: serde::de::Error,
{
    let decoded = T::deserialize(s.into_deserializer());
    #[cfg(feature = "shape-check")]
    if decoded.is_err() && super::shape::tracing() {
        return T::deserialize(serde::de::value::U32Deserializer::<E>::new(0));
    }
    decoded
}

/// Decode a ClickHouse `String` column into `Option<T>`, mapping `""` to `None`.
///
/// # Errors
/// This function will return an error if the string does not match any variant of the enum.
pub fn from_nullable_string_opt<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    match Option::<String>::deserialize(d)? {
        None => Ok(None),
        Some(s) if s.is_empty() => Ok(None),
        Some(s) => enum_by_name(s).map(Some),
    }
}
