//! The evidence a variant supports, one paged field per datasource with a `variantId`: EVA, EVA
//! somatic and UniProt variants.
//!
//! Each counts and pages its datasource's rows by score, highest first, with the same row type and
//! page join as that datasource's disease/target view. ClickHouse reads them by the table's
//! `by_variant` projection.

use std::collections::HashMap;

use async_graphql::{
    Context, Error, Object, Result,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use serde::Deserialize;

use super::{eva, eva_somatic, uniprot_variants};
use crate::{
    datasource::clickhouse::ClickHouse,
    query::{
        paginate::{Page, Paged, page_complexity},
        sort::SortDirection,
        sql::{Column, Filter, Op, OrderBy, PageSpec, Table, Value, ValueKind, build, columns},
    },
};

// The columns every datasource's rows are filtered and sorted on.
columns!(ByVariantCol {
    Id        => "id"        : Str,
    Score     => "score"     : F64,
    VariantId => "variantId" : Str,
});

/// A page of one variant's evidence.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct QueryParams {
    variant_id: String,
    index: u32,
    size: u32,
}

impl QueryParams {
    fn to_spec<T: Table<Col = ByVariantCol>>(&self) -> Result<PageSpec<T>> {
        Ok(PageSpec {
            filters: vec![
                Filter::new(
                    ByVariantCol::VariantId,
                    Op::Eq,
                    Value::Str(self.variant_id.clone()),
                )
                .map_err(Error::new)?,
            ],
            // Not exposed: always by score, highest first. `TIE_BREAKER` follows.
            order_by: OrderBy::each(&[ByVariantCol::Score], SortDirection::Descending),
            offset: u64::from(self.index) * u64::from(self.size),
            limit: u64::from(self.size),
        })
    }
}

/// A datasource's by-variant index, its row source and its loader.
macro_rules! by_variant {
    (
        $table:ident,
        $rows:path,
        $columns:expr,
        $page:expr,
        $row:ty,
        $batch:ident,
        $loader:ident,
        $load:ident
    ) => {
        /// The datasource's rows.
        pub struct $table;

        impl Table for $table {
            type Col = ByVariantCol;
            const NAME: &'static str = $rows;
            const TIE_BREAKER: &'static str = "id";
            const PAGE_JOIN: Option<&'static str> = $page;
            const COLUMNS: &'static [&'static str] = $columns;
        }

        /// One row of the batched query: the page of results for `keys[key]`.
        #[derive(Debug, Clone, Row, Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct $batch {
            key: usize,
            evidences: Paged<$row>,
        }

        #[derive(From)]
        pub struct $loader {
            ch: ClickHouse,
        }

        impl Loader<QueryParams> for $loader {
            type Value = Paged<$row>;
            type Error = Error;

            async fn load(
                &self,
                keys: &[QueryParams],
            ) -> Result<HashMap<QueryParams, Self::Value>> {
                let rendered = keys
                    .iter()
                    .map(|k| k.to_spec::<$table>().map(|spec| spec.render()))
                    .collect::<Result<Vec<_>>>()?;
                let rows = build(&self.ch, &rendered).fetch_all::<$batch>().await?;
                Ok(rows
                    .into_iter()
                    .map(|row| (keys[row.key].clone(), row.evidences))
                    .collect())
            }
        }

        async fn $load(ctx: &Context<'_>, key: QueryParams) -> Result<Paged<$row>> {
            Ok(ctx
                .data_unchecked::<DataLoader<$loader>>()
                .load_one(key)
                .await?
                .unwrap_or_default())
        }
    };
}

by_variant!(
    EvaByVariant,
    eva::ROW_SQL,
    &[],
    Some(eva::PAGE_SQL),
    eva::EvidenceEva,
    EvaBatchRow,
    EvaByVariantLoader,
    load_eva
);
by_variant!(
    EvaSomaticByVariant,
    eva_somatic::ROW_SQL,
    &[],
    Some(eva_somatic::PAGE_SQL),
    eva_somatic::EvidenceEvaSomatic,
    EvaSomaticBatchRow,
    EvaSomaticByVariantLoader,
    load_eva_somatic
);
by_variant!(
    UniprotVariantsByVariant,
    uniprot_variants::TABLE,
    <uniprot_variants::EvidenceUniprotVariants as Row>::COLUMN_NAMES,
    None,
    uniprot_variants::EvidenceUniprotVariants,
    UniprotVariantsBatchRow,
    UniprotVariantsByVariantLoader,
    load_uniprot_variants
);

/// Paged evidence tables for one variant, one field per datasource with variant evidence.
pub struct VariantEvidenceViews {
    variant_id: String,
}

impl VariantEvidenceViews {
    #[must_use]
    pub fn new(variant_id: String) -> Self { Self { variant_id } }

    fn key(&self, page: Page) -> QueryParams {
        QueryParams {
            variant_id: self.variant_id.clone(),
            index: page.index,
            size: page.size,
        }
    }
}

#[Object]
impl VariantEvidenceViews {
    /// `ClinVar` (EVA) germline evidence for the variant, by score, highest first.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn eva(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the evidence.")] page: Page,
    ) -> Result<Paged<eva::EvidenceEva>> {
        load_eva(ctx, self.key(page)).await
    }

    /// `ClinVar` somatic (EVA somatic) evidence for the variant, by score, highest first.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn eva_somatic(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the evidence.")] page: Page,
    ) -> Result<Paged<eva_somatic::EvidenceEvaSomatic>> {
        load_eva_somatic(ctx, self.key(page)).await
    }

    /// UniProt curated variant evidence for the variant, by score, highest first.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn uniprot_variants(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the evidence.")] page: Page,
    ) -> Result<Paged<uniprot_variants::EvidenceUniprotVariants>> {
        load_uniprot_variants(ctx, self.key(page)).await
    }
}
