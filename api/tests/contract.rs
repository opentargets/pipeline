//! Contract tests: the API against the served views and indices pos creates, for this build's
//! product.
//!
//! The test bed is pos's own: `pos-ddl --create --product P --rows N`, the ClickHouse SQL of
//! every served view with fixture rows and its dictionaries, and `pos-ddl --indices --product P`,
//! the OpenSearch indices. `make contract-api` writes both and runs this test.
//!
//! - `API_CONTRACT_SQL`, `API_CONTRACT_INDICES`: the two files. Without them the test skips, unless
//!   `API_CONTRACT_REQUIRE=1`.
//! - `API_CONTRACT_CLICKHOUSE`, `API_CONTRACT_OPENSEARCH`: the servers, by default on localhost.
//!   The test replaces the database `<product>9901` and the indices `<product>9901_*`.
//!
//! Every query in `tests/contract/queries/<product>` runs. Its GraphQL errors are compared with
//! `tests/contract/known_errors/<product>.txt`: a new error fails the test, and so does a listed
//! one that no longer happens. `API_CONTRACT_BLESS=1` rewrites the file.
//!
//! With the `shape-check` feature, each SQL the queries fetched is `DESCRIBE`d and compared with
//! the Rust row type decoding it (`platform_api::datasource::shape`); its problems join the list
//! as `shape: ` lines. Each Rust enum decoded by number is compared with the view column it reads
//! (`platform_api::datasource::enum_check`), as `enum: ` lines.
//!
//! `queries_against_release` runs the same queries, read-only, against a loaded release:
//! `API_CONTRACT_RELEASE` (e.g. `27.03`) names it, `API_CONTRACT_VARIABLES` (a JSON object)
//! replaces the fixture ids with the release's. It writes nothing; any error fails it. Without
//! `API_CONTRACT_RELEASE` it skips.

use std::{
    collections::BTreeSet,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

use async_graphql::{PathSegment, Request, Variables};
use figment::{
    Figment,
    providers::{Format, Toml},
};
use platform_api::{
    AppState,
    config::Config,
    product::{CurrentProduct, Product},
};

const CONTRACT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/contract");
/// The release of the test namespace, `<product>9901`: one no real release has.
const RELEASE: &str = "99.01";

fn product() -> String { <CurrentProduct as Product>::NAME.to_string() }

fn env(name: &str) -> Option<String> { std::env::var(name).ok().filter(|v| !v.is_empty()) }

fn config(release: &str, clickhouse: &str, opensearch: &str) -> Config {
    let toml = format!(
        "data_release = {release:?}\nclickhouse_url = {clickhouse:?}\nopensearch_url = {opensearch:?}\n\
         max_depth = 64\nmax_complexity = 1_000_000_000\n"
    );
    Figment::from(Toml::string(&toml))
        .extract()
        .expect("contract test config")
}

/// Runs one statement on ClickHouse over HTTP: the statements carry `?` in literals, which the
/// client would take for bind markers.
async fn clickhouse(http: &reqwest::Client, url: &str, database: Option<&str>, sql: &str) {
    let mut request = http.post(url).body(sql.to_string());
    if let Some(database) = database {
        request = request.query(&[("database", database)]);
    }
    let response = request
        .send()
        .await
        .unwrap_or_else(|e| panic!("{url}: {e}"));
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        let head: String = sql.chars().take(200).collect();
        panic!("ClickHouse {status} on `{head}`: {body}");
    }
}

/// The names and types of the columns `sql` returns.
#[cfg(feature = "shape-check")]
async fn describe(
    http: &reqwest::Client,
    url: &str,
    database: &str,
    sql: &str,
) -> Result<Vec<(String, String)>, String> {
    let response = http
        .post(url)
        .query(&[("database", database), ("print_pretty_type_names", "0")])
        .body(format!("DESCRIBE ({sql}) FORMAT TabSeparated"))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let ok = response.status().is_success();
    let body = response.text().await.map_err(|e| e.to_string())?;
    if !ok {
        return Err(normalise(&body));
    }
    Ok(body
        .lines()
        .filter_map(|line| {
            let mut cols = line.split('\t');
            Some((unescape(cols.next()?), unescape(cols.next()?)))
        })
        .collect())
}

/// Undoes `TabSeparated` escaping.
#[cfg(feature = "shape-check")]
fn unescape(s: &str) -> String { s.replace("\\'", "'").replace("\\\\", "\\") }

/// The shape problems of every fetch the queries made, one line each.
#[cfg(feature = "shape-check")]
async fn shape_errors(http: &reqwest::Client, url: &str, database: &str) -> BTreeSet<String> {
    let mut errors = BTreeSet::new();
    for fetch in platform_api::datasource::shape::fetches() {
        let rust = fetch.rust.trim_start_matches("platform_api::");
        let problems = match describe(http, url, database, &fetch.sql).await {
            Ok(columns) => platform_api::datasource::shape::compare(&columns, &fetch)
                .unwrap_or_else(|e| vec![e]),
            Err(e) => vec![format!("DESCRIBE failed: {e}")],
        };
        errors.extend(problems.into_iter().map(|p| format!("shape: {rust}: {p}")));
    }
    errors
}

/// The differences between each Rust enum and the view column it decodes, one line each.
#[cfg(feature = "shape-check")]
async fn enum_errors(http: &reqwest::Client, url: &str, database: &str) -> BTreeSet<String> {
    use platform_api::datasource::enum_check::{bindings, mismatches, parse_enum_type};
    let mut errors = BTreeSet::new();
    for b in bindings() {
        let sql = format!("SELECT {} FROM {}", b.expr, b.table);
        let problems = match describe(http, url, database, &sql).await {
            Ok(columns) => match columns.first().map(|(_, t)| parse_enum_type(t)) {
                Some(Ok(values)) => mismatches(&(b.variants)(), &values),
                Some(Err(e)) => vec![e],
                None => vec!["DESCRIBE returned no column".to_owned()],
            },
            Err(e) => vec![format!("DESCRIBE failed: {e}")],
        };
        errors.extend(
            problems
                .into_iter()
                .map(|p| format!("enum: {} {}.{}: {p}", b.rust, b.table, b.expr)),
        );
    }
    errors
}

/// Replaces the namespace's database with pos's served views.
async fn load_clickhouse(http: &reqwest::Client, url: &str, namespace: &str, sql: &Path) {
    let text = fs::read_to_string(sql).unwrap_or_else(|e| panic!("{}: {e}", sql.display()));
    clickhouse(
        http,
        url,
        None,
        &format!("DROP DATABASE IF EXISTS `{namespace}` SYNC"),
    )
    .await;
    clickhouse(http, url, None, &format!("CREATE DATABASE `{namespace}`")).await;
    for statement in text.split(";\n").map(str::trim).filter(|s| !s.is_empty()) {
        clickhouse(http, url, Some(namespace), statement).await;
    }
}

/// Replaces the namespace's indices with pos's, empty.
async fn load_opensearch(http: &reqwest::Client, url: &str, namespace: &str, indices: &Path) {
    let text = fs::read_to_string(indices).unwrap_or_else(|e| panic!("{}: {e}", indices.display()));
    let bodies: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", indices.display()));
    let url = url.trim_end_matches('/');
    for (name, body) in bodies {
        let index = format!("{url}/{namespace}_{name}");
        http.delete(&index)
            .send()
            .await
            .unwrap_or_else(|e| panic!("{index}: {e}"));
        let response = http
            .put(&index)
            .json(&body)
            .send()
            .await
            .unwrap_or_else(|e| panic!("{index}: {e}"));
        let status = response.status();
        assert!(
            status.is_success(),
            "create {index}: {status} {}",
            response.text().await.unwrap_or_default()
        );
    }
}

fn queries() -> Vec<PathBuf> {
    let dir = Path::new(CONTRACT).join("queries").join(product());
    let mut found: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "graphql"))
        .collect();
    found.sort();
    found
}

/// The query and the variables of its `# variables: {...}` first line, with `overrides` replacing
/// the ones it names.
fn request(path: &Path, overrides: &serde_json::Map<String, serde_json::Value>) -> Request {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let variables = text
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("# variables:"))
        .map(|json| {
            serde_json::from_str(json)
                .unwrap_or_else(|e| panic!("{}: bad variables line: {e}", path.display()))
        });
    let request = Request::new(text.clone());
    match variables {
        Some(serde_json::Value::Object(mut vars)) => {
            for (k, v) in overrides {
                if vars.contains_key(k) {
                    vars.insert(k.clone(), v.clone());
                }
            }
            request.variables(Variables::from_json(serde_json::Value::Object(vars)))
        }
        Some(json) => request.variables(Variables::from_json(json)),
        None => request,
    }
}

/// Each GraphQL error of a response, as `<file>: <path>: <message>`.
fn response_errors(name: &str, response: &async_graphql::Response) -> Vec<String> {
    response
        .errors
        .iter()
        .map(|error| {
            let at: Vec<String> = error
                .path
                .iter()
                .map(|s| match s {
                    PathSegment::Field(f) => f.clone(),
                    PathSegment::Index(i) => i.to_string(),
                })
                .collect();
            format!("{name}: {}: {}", at.join("."), normalise(&error.message))
        })
        .collect()
}

/// An error message cut to what identifies it: its first line, before ClickHouse's echo of the
/// query, its suggestions and its server version.
fn normalise(message: &str) -> String {
    let first = message.lines().next().unwrap_or_default();
    let cut = [" in scope ", ". Maybe you meant", " (version "]
        .iter()
        .filter_map(|marker| first.find(marker))
        .min()
        .map_or(first, |i| &first[..i]);
    cut.trim().to_string()
}

fn known_errors_path() -> PathBuf {
    Path::new(CONTRACT)
        .join("known_errors")
        .join(format!("{}.txt", product()))
}

fn known_errors() -> BTreeSet<String> {
    fs::read_to_string(known_errors_path())
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect()
}

#[tokio::test]
async fn queries_against_pos_views() {
    let (Some(sql), Some(indices)) = (env("API_CONTRACT_SQL"), env("API_CONTRACT_INDICES")) else {
        assert!(
            env("API_CONTRACT_REQUIRE").as_deref() != Some("1"),
            "API_CONTRACT_REQUIRE=1 but API_CONTRACT_SQL or API_CONTRACT_INDICES is unset"
        );
        eprintln!("skipped: set API_CONTRACT_SQL and API_CONTRACT_INDICES (make contract-api)");
        return;
    };
    let clickhouse_url = env("API_CONTRACT_CLICKHOUSE").unwrap_or("http://localhost:8123".into());
    let opensearch_url = env("API_CONTRACT_OPENSEARCH").unwrap_or("http://localhost:9200".into());
    let config = config(RELEASE, &clickhouse_url, &opensearch_url);
    let namespace = config.data_namespace();

    let http = reqwest::Client::new();
    load_clickhouse(&http, &clickhouse_url, &namespace, Path::new(&sql)).await;
    load_opensearch(&http, &opensearch_url, &namespace, Path::new(&indices)).await;

    let state = AppState::new(config);
    let files = queries();
    assert!(
        !files.is_empty(),
        "no queries in tests/contract/queries/{}",
        product()
    );
    let mut errors = BTreeSet::new();
    for path in &files {
        let response = state
            .api
            .execute(request(path, &serde_json::Map::new()))
            .await;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        errors.extend(response_errors(&name, &response));
    }

    #[cfg(feature = "shape-check")]
    errors.extend(shape_errors(&http, &clickhouse_url, &namespace).await);
    #[cfg(feature = "shape-check")]
    errors.extend(enum_errors(&http, &clickhouse_url, &namespace).await);

    if env("API_CONTRACT_BLESS").as_deref() == Some("1") {
        if cfg!(not(feature = "shape-check")) {
            errors.extend(
                known_errors()
                    .into_iter()
                    .filter(|e| e.starts_with("shape: ") || e.starts_with("enum: ")),
            );
        }
        let path = known_errors_path();
        fs::create_dir_all(path.parent().expect("known_errors dir")).expect("known_errors dir");
        let header =
            "# GraphQL errors the contract test expects; remove a line when its error is fixed.\n";
        let body = errors.iter().fold(String::new(), |mut out, e| {
            let _ = writeln!(out, "{e}");
            out
        });
        fs::write(&path, format!("{header}{body}")).expect("write known errors");
        eprintln!("wrote {} errors to {}", errors.len(), path.display());
        return;
    }

    let mut known = known_errors();
    if cfg!(not(feature = "shape-check")) {
        known.retain(|e| !e.starts_with("shape: ") && !e.starts_with("enum: "));
    }
    let new: Vec<&String> = errors.difference(&known).collect();
    let fixed: Vec<&String> = known.difference(&errors).collect();
    let mut report = String::new();
    if !new.is_empty() {
        let _ = writeln!(report, "{} new errors:", new.len());
        for e in &new {
            let _ = writeln!(report, "  {e}");
        }
    }
    if !fixed.is_empty() {
        let _ = writeln!(
            report,
            "{} listed errors no longer happen; remove them from {}:",
            fixed.len(),
            known_errors_path().display()
        );
        for e in &fixed {
            let _ = writeln!(report, "  {e}");
        }
    }
    assert!(
        report.is_empty(),
        "{report}({} queries, {} errors, {} known; API_CONTRACT_BLESS=1 rewrites the list)",
        files.len(),
        errors.len(),
        known.len()
    );
}

#[tokio::test]
async fn queries_against_release() {
    let Some(release) = env("API_CONTRACT_RELEASE") else {
        eprintln!("skipped: set API_CONTRACT_RELEASE to run against a loaded release");
        return;
    };
    let overrides: serde_json::Map<String, serde_json::Value> = env("API_CONTRACT_VARIABLES")
        .map(|json| serde_json::from_str(&json).expect("API_CONTRACT_VARIABLES: a JSON object"))
        .unwrap_or_default();
    let clickhouse_url = env("API_CONTRACT_CLICKHOUSE").unwrap_or("http://localhost:8123".into());
    let opensearch_url = env("API_CONTRACT_OPENSEARCH").unwrap_or("http://localhost:9200".into());
    let config = config(&release, &clickhouse_url, &opensearch_url);
    #[cfg(feature = "shape-check")]
    let namespace = config.data_namespace();

    let state = AppState::new(config);
    let mut errors = BTreeSet::new();
    for path in queries() {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let start = std::time::Instant::now();
        let response = state.api.execute(request(&path, &overrides)).await;
        let data = response.data.to_string().len();
        eprintln!(
            "{name}: {:.1} s, {data} bytes, {} errors",
            start.elapsed().as_secs_f64(),
            response.errors.len()
        );
        errors.extend(response_errors(&name, &response));
    }

    #[cfg(feature = "shape-check")]
    {
        let http = reqwest::Client::new();
        errors.extend(shape_errors(&http, &clickhouse_url, &namespace).await);
        errors.extend(enum_errors(&http, &clickhouse_url, &namespace).await);
    }

    let report = errors.iter().fold(String::new(), |mut out, e| {
        let _ = writeln!(out, "  {e}");
        out
    });
    assert!(
        errors.is_empty(),
        "{} errors against release {release}:\n{report}",
        errors.len()
    );
}
