"""Genetic correlation between GWAS studies, by LD score regression.

Three tasks, run in order by the `gwas_catalog_genetic_correlation` staging DAG:

1. `representatives.representatives`: one study per disease and LD ancestry, chosen among those
   with a heritability estimate. Polars, on the driver.
2. `pts.pyspark.genetic_correlation_munge`: each representative's summary statistics aligned to
   its ancestry's LD score panel, once, as one parquet file per study. One Spark task per study.
3. `pts.pyspark.genetic_correlation_pairs`: each study's heritability, fitted once, then
   `ldsc.genetic_correlation_given_heritability` over every pair of representatives within an
   ancestry. One Spark task per few studies, then one per tile of pairs.

The work of steps 2 and 3 is `munge.munge_one`, `pairs.run_heritability` and `pairs.run_tile`;
Spark only distributes it. A run given the previous run's output reuses its munged studies,
heritabilities and pairs where nothing changed (`previous`).
"""
