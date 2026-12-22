use std::collections::HashMap;

use async_graphql::{
    ComplexObject, Context, Enum, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use serde::Deserialize;

use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        biosample::{Biosample, load_biosample_by_id},
        label::Label,
    },
    query::paginate::{Page, Paged},
};

// ---- models ----

/// Resource a baseline expression measurement comes from.
#[derive(
    Debug,
    Clone,
    Copy,
    Eq,
    PartialEq,
    Enum,
    serde_repr::Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum BaselineExpressionDatasource {
    /// Database of Immune Cell Expression.
    #[graphql(name = "DICE")]
    #[strum(serialize = "DICE")]
    Dice = 1,
    /// PRIDE proteomics database.
    #[graphql(name = "PRIDE")]
    #[strum(serialize = "PRIDE")]
    Pride = 2,
    /// Genotype-Tissue Expression project.
    #[graphql(name = "gtex")]
    #[strum(serialize = "gtex")]
    Gtex = 3,
    /// Tabula Sapiens single-cell atlas.
    #[graphql(name = "tabula_sapiens")]
    #[strum(serialize = "tabula_sapiens")]
    TabulaSapiens = 4,
}

/// Kind of assay behind a baseline expression measurement. Served as its name, which is not a
/// GraphQL name.
#[derive(
    Debug,
    Clone,
    Copy,
    Eq,
    PartialEq,
    serde_repr::Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum BaselineExpressionDatatype {
    #[strum(serialize = "bulk rna-seq")]
    BulkRnaSeq = 1,
    #[strum(serialize = "mass-spectrometry proteomics")]
    MassSpectrometryProteomics = 2,
    #[strum(serialize = "scrna-seq")]
    ScRnaSeq = 3,
}

/// Aggregated expression data generated from RNA-seq and mass spectrometry proteomic data.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct BaselineExpression {
    /// Unique identifier for the target.
    target_id: String,
    /// Target identifier from the source.
    target_from_source_id: Option<String>,
    #[graphql(skip)]
    tissue_biosample_id: Option<String>,
    #[graphql(skip)]
    tissue_biosample_parent_id: Option<String>,
    /// Cell type reported by study.
    tissue_biosample_from_source: Option<String>,
    #[graphql(skip)]
    celltype_biosample_id: Option<String>,
    #[graphql(skip)]
    celltype_biosample_parent_id: Option<String>,
    /// Tissue or cell type reported by study.
    celltype_biosample_from_source: Option<String>,
    /// Minimum value of expression.
    min: Option<f64>,
    /// First quantile of expression.
    q1: Option<f64>,
    /// Median value of expression.
    median: Option<f64>,
    /// Third quantile of expression.
    q3: Option<f64>,
    /// Maximum value of expression.
    max: Option<f64>,
    /// Proportion of biosamples, within the dataset, that display median expression above a
    /// threshold.
    distribution_score: f64,
    /// Measure of how specific expression is to a biosample.
    specificity_score: Option<f64>,
    /// Origin of expression data.
    datasource_id: BaselineExpressionDatasource,
    /// Type of expression data.
    datatype_id: Label<BaselineExpressionDatatype>,
    /// Unit for the target expression.
    unit: String,
    /// Quality control flags or notes for baseline expression.
    quality_controls: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, SimpleObject, Eq, PartialEq, Hash)]
#[serde(rename_all = "camelCase")]
pub struct Key {
    target_id: String,
    index: u32,
    size: u32,
}

#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct BaselineExpressionRow {
    key: usize,
    baseline_expressions: Paged<BaselineExpression>,
}

// ---- loaders ----

#[derive(From)]
pub struct BaselineExpressionLoader {
    ch: ClickHouse,
}

impl Loader<(String, Page)> for BaselineExpressionLoader {
    type Value = Paged<BaselineExpression>;
    type Error = async_graphql::Error;

    async fn load(
        &self,
        keys: &[(String, Page)],
    ) -> Result<HashMap<(String, Page), Self::Value>, Self::Error> {
        let base_query = "
        WITH (?) as q_targetIds,
        ? as q_offset,
        ? as q_limit,
        CAST(? AS UInt64) AS query_id,
        filtered AS (
            -- In `BaselineExpression`'s field order.
            SELECT
                targetId,
                targetFromSourceId,
                tissueBiosampleId,
                tissueBiosampleParentId,
                tissueBiosampleFromSource,
                celltypeBiosampleId,
                celltypeBiosampleParentId,
                celltypeBiosampleFromSource,
                min,
                q1,
                median,
                q3,
                max,
                distribution_score AS distributionScore,
                specificity_score AS specificityScore,
                datasourceId,
                datatypeId,
                unit,
                qualityControls
            FROM baseline_expression_view
            WHERE targetId IN q_targetIds
        ),
        (
            SELECT count()
            FROM filtered
        ) as count,
        paged AS (
            SELECT *
            FROM filtered
            LIMIT q_limit OFFSET q_offset
        )
        SELECT
            query_id,
            tuple(
                CAST(count AS UInt64),
                groupArray(tuple(*)) as rows
            )
        FROM paged
        GROUP BY query_id";

        let queries: Vec<String> = keys.iter().map(|_| base_query.to_string()).collect();

        let full_query = keys.iter().enumerate().fold(
            self.ch.query(&queries.join(" UNION ALL ")).positional(),
            |acc: crate::datasource::clickhouse::Query, (i, key)| {
                acc.bind(&key.0)
                    .bind(key.1.index * key.1.size)
                    .bind(key.1.size)
                    .bind(i as u64)
            },
        );

        let result = full_query.fetch_all::<BaselineExpressionRow>().await?;
        let results_with_keys = result
            .iter()
            .map(|res| (keys[res.key].clone(), res.baseline_expressions.clone()))
            .collect();

        Ok(results_with_keys)
    }
}

/// Loads Baseline Expressions by the target id from the database.
///
/// # Returns
/// A `Paged` of `BaselineExpression` objects corresponding to the given target IDs.
/// # Errors
/// Returns an error if the Baseline Expression could not be loaded.
pub async fn load_baseline_expression_by_target(
    ctx: &Context<'_>,
    id: String,
    page: Page,
) -> async_graphql::Result<Paged<BaselineExpression>> {
    Ok(ctx
        .data_unchecked::<DataLoader<BaselineExpressionLoader>>()
        .load_one((id, page))
        .await?
        .unwrap_or_default())
}

#[ComplexObject]
impl BaselineExpression {
    /// Tissue biosample reported by study.
    async fn tissue_biosample(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<Biosample>> {
        match self.tissue_biosample_id.as_ref() {
            Some(id) => Ok(load_biosample_by_id(ctx, id.clone()).await?),
            None => Ok(None),
        }
    }

    /// Tissue biosample parent reported by study.
    async fn tissue_biosample_parent(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<Biosample>> {
        match self.tissue_biosample_parent_id.as_ref() {
            Some(id) => Ok(load_biosample_by_id(ctx, id.clone()).await?),
            None => Ok(None),
        }
    }

    /// Cell type biosample reported by study.
    async fn celltype_biosample(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<Biosample>> {
        match self.celltype_biosample_id.as_ref() {
            Some(id) => Ok(load_biosample_by_id(ctx, id.clone()).await?),
            None => Ok(None),
        }
    }

    /// Cell type biosample parent reported by study.
    async fn celltype_biosample_parent(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<Biosample>> {
        match self.celltype_biosample_parent_id.as_ref() {
            Some(id) => Ok(load_biosample_by_id(ctx, id.clone()).await?),
            None => Ok(None),
        }
    }
}
