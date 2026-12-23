"""Evidence post-processing in polars: harmonisation through scoring and direction of effect.

Polars port of the removed pyspark `Evidence`. `Evidence`'s methods each return a
new `Evidence`, so a caller can chain the full sequence -- `validate_diseases` ->
`validate_target` -> `assign_datasource` -> `assign_evidence_identifier` ->
`validate_uniqueness` -> `resolve_publication_date` ->
`resolve_evidence_date` -> `calculate_evidence_score` -> `assign_direction_on_trait` ->
`assign_direction_on_target` -> `hash_long_variant_identifiers` -> `split()` -- exactly
as the removed pyspark post-processing step chained the pyspark class. The shared recipe
(`postprocess`) stops at `calculate_evidence_score`; the steps after it belong to the datasources
that use them.

`calculate_evidence_score`, `assign_direction_on_trait` and `assign_direction_on_target` take a
`pl.Expr | None`; each datasource module supplies its own.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import polars as pl
import polars.selectors as cs
import polars_hash as plh
from ot_datamodels.vocabularies import Datasource, Datatype, EvidenceQualityControl

from pts.schemas.evidence import evidence_schema
from pts.transformers.evidence.utils.hashing import render_for_hash
from pts.transformers.utils.dates import usable_date
from pts.transformers.utils.disease_mapping.mapping import temporary_prefix
from pts.transformers.utils.quality_flags import ValidationResult, flag_rows, valid_rows
from pts.transformers.utils.variant import VARIANT_HASH_LENGTH, hash_long_variant_ids

QC_COLUMN = 'qualityControls'

#: Columns considered when dating evidence, in `resolve_evidence_date` -- mirrors pyspark's
#: `Evidence.EVIDENCE_DATE_COLUMNS`.
DATE_COLUMNS = ['publicationDate', 'curationDate', 'studyStartDate', 'releaseDate', 'evidenceDate']


def _harmonise_expr(expr: pl.Expr, source_dtype: Any, target_dtype: Any) -> pl.Expr:
    """Cast one column/field expression from `source_dtype` to `target_dtype`.

    Mirrors the removed pyspark `cast_column_to_target_type`: a `List(Struct)` is
    recast element-by-element, a `Struct` is rebuilt in the target's field order (a field the
    target has but the source lacks becomes null, a field the source has but the target lacks is
    dropped), and anything else is a plain non-strict cast -- spark's cast yields null on an
    unconvertible value rather than raising, so `strict=False` mirrors that instead of erroring
    the whole pipeline over one bad value.

    `source_dtype`/`target_dtype` are typed `Any` rather than `pl.DataType`: polars' own stubs
    return `DataTypeClass | DataType` from `.inner`/`.dtype` (a dtype can be an uninstantiated
    class, e.g. bare `pl.Int64` vs `pl.Int64()`), and the only public spelling of that union
    lives in the private `polars._typing` module -- not worth importing a private module over.
    """
    if isinstance(source_dtype, pl.List) and isinstance(target_dtype, pl.List):
        source_inner, target_inner = source_dtype.inner, target_dtype.inner
        if isinstance(target_inner, pl.Struct):
            return expr.list.eval(_harmonise_expr(pl.element(), source_inner, target_inner))
        return expr.list.eval(pl.element().cast(target_inner, strict=False))

    if isinstance(source_dtype, pl.Struct) and isinstance(target_dtype, pl.Struct):
        source_fields = {f.name: f.dtype for f in source_dtype.fields}
        field_exprs = [
            _harmonise_expr(expr.struct.field(f.name), source_fields[f.name], f.dtype).alias(f.name)
            if f.name in source_fields
            else pl.lit(None, dtype=f.dtype).alias(f.name)
            for f in target_dtype.fields
        ]
        return pl.struct(field_exprs)

    return expr.cast(target_dtype, strict=False)


def _harmonise_to_schema(lf: pl.LazyFrame, target_schema: dict[str, pl.DataType]) -> pl.LazyFrame:
    """Cast every column present in both `lf` and `target_schema` to its schema type.

    A column absent from `target_schema` is left alone -- spark's `harmonise_to_schema` only
    logs a warning for it, it never drops or adds top-level columns. Adding a schema field the
    frame lacks only happens one level down, inside a struct (`_harmonise_expr`).
    """
    schema = lf.collect_schema()
    casts = [
        _harmonise_expr(pl.col(name), source_dtype, target_schema[name]).alias(name)
        for name, source_dtype in schema.items()
        if name in target_schema and source_dtype != target_schema[name]
    ]
    return lf.with_columns(casts) if casts else lf


def _join_matching_spark_order(lf: pl.LazyFrame, other: pl.LazyFrame, on: str, how: Literal['left']) -> pl.LazyFrame:
    """`lf.join(other, on=on, how=how)`, with spark's `on=<str>` join column order restored.

    Measured (task-9-report.md): spark's `.join(other, on=<str>, how=...)` moves the join key
    column to the FRONT of the result -- `[key] + [left minus key] + [right minus key]`. Polars'
    `.join` instead leaves the left frame's column order untouched and appends right-only columns
    at the end. The two diverge on every one of the 10 staged evidence inputs (none has its join
    key already first), and it is not cosmetic: `validate_uniqueness`'s survivor-selecting content
    hash is built by iterating whatever column order the frame is actually in when it runs, and
    spark's hash input order is `self.df.columns` at the equivalent point.

    `how` is typed `Literal['left']`, the only strategy either caller uses today, rather than
    polars' own `JoinStrategy` -- that alias lives in the private `polars._typing` module (same
    situation as `_harmonise_expr`'s `source_dtype`/`target_dtype`, see that function's docstring).
    """
    left_columns = lf.collect_schema().names()
    right_only = [c for c in other.collect_schema().names() if c != on]
    joined = lf.join(other, on=on, how=how, maintain_order='left_right')
    return joined.select(on, *[c for c in left_columns if c != on], *right_only)


def _require_id_column(schema_names: list[str], method_name: str) -> None:
    """Raise clearly if `id` is missing, mirroring the removed pyspark `@required_columns(['id'])`.

    Neither `validate_uniqueness` nor `resolve_publication_date` ported that decorator; without
    this, a missing `id` leaked a raw, unhelpful `ColumnNotFoundError` from deep inside the
    `.over('id', ...)` / `.select('id', ...)` machinery instead of naming the actual problem.
    """
    if 'id' not in schema_names:
        msg = f"Column 'id' required by '{method_name}' is missing. Available columns: {schema_names}"
        raise ValueError(msg)


@dataclass
class Evidence:
    """A lazy evidence frame carrying a quality-control column, harmonised to `evidence_schema`."""

    lf: pl.LazyFrame

    def __post_init__(self) -> None:
        if QC_COLUMN not in self.lf.collect_schema().names():
            self.lf = self.lf.with_columns(pl.lit([], dtype=pl.List(pl.String)).alias(QC_COLUMN))
        self.lf = _harmonise_to_schema(self.lf, evidence_schema)

    def validate_diseases(self, disease_lut: pl.DataFrame) -> Evidence:
        """Resolve `diseaseFromSourceMappedId` to `diseaseId`, flagging unmapped rows.

        Args:
            disease_lut: processed disease look-up table (`diseaseFromSourceMappedId`, `diseaseId`).

        Returns:
            Evidence with `diseaseId` joined in, and `EvidenceQualityControl.INVALID_DISEASE` set for
            evidence without a match.
        """
        joined = _join_matching_spark_order(self.lf, disease_lut.lazy(), on='diseaseFromSourceMappedId', how='left')
        return Evidence(joined.pipe(flag_rows, pl.col('diseaseId').is_null(), EvidenceQualityControl.INVALID_DISEASE))

    def validate_target(self, target_lut: pl.DataFrame, invalid_biotypes: list[str] | None = None) -> Evidence:
        """Resolve `targetFromSourceId` to `targetId`, flagging unmapped or invalid-biotype rows.

        Args:
            target_lut: processed target look-up table (`targetId`, `biotype`, `targetFromSourceId`).
            invalid_biotypes: biotypes whose evidence should be flagged `EvidenceQualityControl.INVALID_BIOTYPE`.
                No flag is added when omitted or empty.

        Returns:
            Evidence with `targetId` joined in and `biotype` dropped.
        """
        joined = _join_matching_spark_order(
            self.lf,
            target_lut.lazy().select('targetId', 'biotype', 'targetFromSourceId'),
            on='targetFromSourceId',
            how='left',
        ).pipe(flag_rows, pl.col('targetId').is_null(), EvidenceQualityControl.INVALID_TARGET)
        if invalid_biotypes:
            excluded = pl.col('biotype').is_in(invalid_biotypes)
            joined = flag_rows(joined, excluded, EvidenceQualityControl.INVALID_BIOTYPE)
        return Evidence(joined.drop('biotype'))

    def assign_datasource(self, datasource_id: Datasource, datatype_id: Datatype) -> Evidence:
        """Write `datasourceId` and `datatypeId` from their vocabularies.

        A value other than the one expected becomes null, which fails the output's validation, so evidence
        of another source is neither relabelled nor dropped.

        Args:
            datasource_id: the datasource of the evidence.
            datatype_id: the datatype of the evidence.

        Returns:
            Evidence with both columns holding the given values, or null.
        """
        return Evidence(
            self.lf.with_columns(
                pl.when(pl.col(name) == pl.lit(value)).then(pl.lit(value)).alias(name)
                for name, value in (('datasourceId', datasource_id), ('datatypeId', datatype_id))
            )
        )

    def assign_evidence_identifier(self, unique_fields: list[str]) -> Evidence:
        """Assign an `id` column, sha1 of the source-specific fields joined by U+0001.

        Args:
            unique_fields: column names that define evidence uniqueness for this datasource.
                A name absent from the frame is silently skipped, mirroring the pyspark
                `if col in self.df.columns` guard -- not every `unique_fields` entry in
                config.yaml is present on every datasource.

        Returns:
            Evidence with a new `id` column.
        """
        schema = self.lf.collect_schema()
        present = [f for f in unique_fields if f in schema.names()]
        parts = [render_for_hash(f, schema[f]).fill_null('null') for f in present]
        # `pl.concat_str([])` raises; spark's `concat_ws` over no columns yields `''`.
        id_input = pl.concat_str(parts, separator='\x01') if parts else pl.lit('')
        return Evidence(
            self.lf.with_columns(id_input.alias('_id_input'))
            .with_columns(plh.col('_id_input').nchash.sha1().alias('id'))
            .drop('_id_input')
        )

    def validate_uniqueness(self) -> Evidence:
        """Flag every row but one within each `id`, ordered by a content hash.

        The hash input follows spark's:

        * `id` is included in the hash. Spark iterates `self.df.columns`, which by this point
          already includes `id` (added by `assign_evidence_identifier`); an earlier version of
          this method excluded it, reasoning it was constant within the `over('id', ...)`
          partition being ranked and so could not affect which row wins. That reasoning is FALSE
          -- measured over 2,000 two-row same-`id` partitions, excluding `id` changed the
          survivor in 962 of them (48.1%, a coin flip): sha256 ordering is not preserved under a
          constant infix. So the rule is: whatever goes into the hash, keep it stable.
        * Column ORDER matches spark's `self.df.columns` at the equivalent point.
          `validate_diseases`/`validate_target` restore spark's `on=<str>` join-key-to-front
          ordering (`_join_matching_spark_order`) so `schema.names()` below iterates in that same
          order. That ordering also reaches the published parquet, so it is now load-bearing for
          the output's column order regardless of its spark provenance.

        The digests match spark's on JDK 17, the release's JVM, whose `Double.toString` renders the
        doubles, except for a row carrying one of the doubles above `2**63` that java 17 does not
        render shortest (see `java_double_to_string`).

        Returns:
            Evidence with `EvidenceQualityControl.DUPLICATED` set on every row but the survivor within
            each `id`.

        Raises:
            ValueError: if `id` is missing.
        """
        schema = self.lf.collect_schema()
        _require_id_column(schema.names(), 'validate_uniqueness')
        parts = [render_for_hash(c, schema[c]).fill_null('null') for c in schema.names()]
        # spark's concat_ws separator is U+0001
        content = pl.concat_str(parts, separator='\x01') if parts else pl.lit('')
        return Evidence(
            self.lf.with_columns(content.alias('_content'))
            .with_columns(plh.col('_content').chash.sha2_256().alias('_content_hash'))
            .with_columns(pl.int_range(pl.len()).over('id', order_by='_content_hash').alias('_rank'))
            .pipe(flag_rows, pl.col('_rank') != 0, EvidenceQualityControl.DUPLICATED)
            .drop('_rank', '_content', '_content_hash')
        )

    def resolve_publication_date(self, publication_lut: pl.DataFrame) -> Evidence:
        """Date evidence by the earliest publication date among its `literature` references.

        `id` is a mandatory column for this to run; the presence of `literature` is not -- self
        is returned unchanged if the column is absent.

        Args:
            publication_lut: look-up table of `publicationId` -> `publicationDate`
                (`pts.transformers.evidence.utils.luts.build_publication_lut`).

        Returns:
            Evidence with a new `publicationDate` column when `literature` is present.

        Raises:
            ValueError: if `id` is missing.
        """
        schema_names = self.lf.collect_schema().names()
        _require_id_column(schema_names, 'resolve_publication_date')
        if 'literature' not in schema_names:
            return self
        dated = (
            self.lf.select('id', pl.col('literature').alias('_lit'))
            .explode('_lit')
            # Spark's `trim` strips the ASCII space only; polars' no-argument `str.strip_chars()`
            # also strips tab/newline/non-breaking-space, which could map two distinct
            # publication ids onto the same lookup key (measured, task-9-report.md).
            .select('id', pl.col('_lit').str.strip_chars(' ').str.to_uppercase().alias('publicationId'))
            .unique()
            .join(publication_lut.lazy(), on='publicationId', how='inner')
            .group_by('id')
            .agg(pl.col('publicationDate').min())
        )
        return Evidence(_join_matching_spark_order(self.lf, dated, on='id', how='left'))

    def resolve_evidence_date(self, this_year: int | None = None) -> Evidence:
        """Assign `evidenceDate` as the earliest usable date of the present `DATE_COLUMNS`.

        A malformed or impossible date, or one too far in the future (`usable_date`), is not used; its own
        column keeps it. `evidenceDate` is always added, even when none of `DATE_COLUMNS` are present.

        Args:
            this_year: the current year, by default today's.

        Returns:
            Evidence with a new `evidenceDate` column, and `EvidenceQualityControl.INVALID_DATE` set where it is null.
        """
        this_year = this_year or dt.datetime.now(tz=dt.UTC).year
        present = [c for c in DATE_COLUMNS if c in self.lf.collect_schema().names()]
        usable = [usable_date(pl.col(c), this_year) for c in present]
        # `pl.min_horizontal` ignores nulls
        expression = pl.min_horizontal(usable) if usable else pl.lit(None, dtype=pl.String)
        return Evidence(
            self.lf.with_columns(expression.alias('evidenceDate')).pipe(
                flag_rows, pl.col('evidenceDate').is_null(), EvidenceQualityControl.INVALID_DATE
            )
        )

    def calculate_evidence_score(self, score_expression: pl.Expr) -> Evidence:
        """Assign `score` from a datasource-specific expression, flagging out-of-range values.

        Unlike `assign_direction_on_trait`/`assign_direction_on_target`, `None` is not accepted:
        every datasource has a score.

        Args:
            score_expression: the datasource's score expression.

        Returns:
            Evidence with a new `score` column, and `EvidenceQualityControl.NO_VALID_SCORE` set where it
            is missing or outside `[0, 1]`.

        Raises:
            ValueError: if `score_expression` is `None`.
        """
        if score_expression is None:
            msg = 'calculate_evidence_score requires a score_expression -- every datasource has one'
            raise ValueError(msg)
        # Non-strict: spark's cast yields null on an unconvertible value rather than raising.
        score = score_expression.cast(pl.Float64, strict=False)
        return Evidence(
            self.lf.with_columns(score.alias('score')).pipe(
                flag_rows,
                pl.col('score').is_null() | (pl.col('score') < 0) | (pl.col('score') > 1),
                EvidenceQualityControl.NO_VALID_SCORE,
            )
        )

    def assign_direction_on_trait(self, direction_expression: pl.Expr | None) -> Evidence:
        """Assign `directionOnTrait` from a datasource-specific expression.

        Args:
            direction_expression: the datasource's `direction_on_trait` expression, or `None` to
                leave evidence unchanged.

        Returns:
            Evidence with a new `directionOnTrait` column when an expression is given.
        """
        if direction_expression is None:
            return self
        return Evidence(self.lf.with_columns(direction_expression.alias('directionOnTrait')))

    def assign_direction_on_target(
        self, direction_expression: pl.Expr | None, target_lut: pl.DataFrame | None
    ) -> Evidence:
        """Assign `directionOnTarget` from a datasource-specific expression.

        Args:
            direction_expression: the datasource's `direction_on_target` expression, or `None` to
                leave evidence unchanged.
            target_lut: when given, joined in on `targetId` to provide `TSorOncogene` for
                expressions that need it (e.g. `cancer_gene_census`).

        Returns:
            Evidence with a new `directionOnTarget` column when an expression is given, and
            `actionType`/`TSorOncogene` dropped (present on some datasources' raw evidence, or
            joined in here, but not part of the published schema).
        """
        if direction_expression is None:
            return self
        lf = self.lf
        if target_lut is not None:
            lf = _join_matching_spark_order(
                lf, target_lut.lazy().select('targetId', 'TSorOncogene').unique(), on='targetId', how='left'
            )
        return Evidence(
            lf.with_columns(direction_expression.alias('directionOnTarget')).drop(
                'actionType', 'TSorOncogene', strict=False
            )
        )

    def hash_long_variant_identifiers(self) -> Evidence:
        """Hash `variantId` values at least `VARIANT_HASH_LENGTH` characters long.

        Self is returned unchanged if `variantId` is absent.

        Returns:
            Evidence with long `variantId` values replaced by an `OTVAR_...` hash.
        """
        if 'variantId' not in self.lf.collect_schema().names():
            return self
        return Evidence(
            self.lf.with_columns(
                hash_long_variant_ids(pl.col('variantId'), threshold=VARIANT_HASH_LENGTH).alias('variantId')
            )
        )

    def resolve_variant_ids(self, variants: pl.LazyFrame, *, deletions_by_rsid: bool = False) -> Evidence:
        """Null each `variantId` the variant index does not have, so that every one left references a variant.

        With `deletions_by_rsid`, a deletion the source writes with `-` as alternate allele, as UniProt does,
        is first looked up by `variantRsId` instead: it takes the one variant of the index with that rsId, on
        its chromosome, that deletes as many bases. The index writes deletions left-normalised with an anchor
        base, so neither their position nor their alleles follow from the source's. Run it after
        `hash_long_variant_identifiers`, as the index hashes long ids too. Self is returned unchanged if
        `variantId` is absent.

        Args:
            variants: the variant index, with `variantId` and, for `deletions_by_rsid`, `chromosome`,
                `referenceAllele`, `alternateAllele` and `rsIds`.
            deletions_by_rsid: look `-` deletions up by `variantRsId`.

        Returns:
            Evidence with the `variantId` values the index lacks resolved or nulled.
        """
        names = self.lf.collect_schema().names()
        if 'variantId' not in names:
            return self
        prefix = temporary_prefix(names)
        known, chromosome, deleted, rescued = (f'{prefix}{n}' for n in ('known', 'chromosome', 'deleted', 'rescued'))
        index_ids = variants.select('variantId').unique().with_columns(pl.lit(value=True).alias(known))
        lf = self.lf.join(index_ids, on='variantId', how='left', maintain_order='left')
        resolved = pl.when(pl.col(known)).then(pl.col('variantId'))
        if deletions_by_rsid:
            parts = pl.col('variantId').str.extract_groups(r'^([^_]+)_\d+_([ACGTN]+)_-$')
            deletions = (
                variants
                .filter(pl.col('alternateAllele').str.len_chars() < pl.col('referenceAllele').str.len_chars())
                .select(
                    pl.col('rsIds').alias('variantRsId'),
                    # an Enum in the variant index
                    pl.col('chromosome').cast(pl.String).alias(chromosome),
                    (pl.col('referenceAllele').str.len_chars() - pl.col('alternateAllele').str.len_chars())
                    .cast(pl.UInt32)
                    .alias(deleted),
                    pl.col('variantId').alias(rescued),
                )
                .explode('variantRsId')
                .drop_nulls('variantRsId')
                .group_by('variantRsId', chromosome, deleted)
                .agg(pl.col(rescued).unique())
                .filter(pl.col(rescued).list.len() == 1)
                .with_columns(pl.col(rescued).list.first())
            )
            lf = lf.with_columns(
                parts.struct.field('1').alias(chromosome),
                parts.struct.field('2').str.len_chars().cast(pl.UInt32).alias(deleted),
            ).join(deletions, on=['variantRsId', chromosome, deleted], how='left', maintain_order='left')
            resolved = resolved.otherwise(pl.col(rescued))
        return Evidence(lf.with_columns(resolved.alias('variantId')).drop(cs.starts_with(prefix)))

    def split(self, invalid_flags: Sequence[EvidenceQualityControl]) -> ValidationResult[pl.LazyFrame]:
        """Split into the evidence with none of `invalid_flags` and the rest; other flags are informational."""
        return valid_rows(self.lf, invalid_flags)
