from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl

from pts.transformers.expression.harmonise_dice import harmonise_dice
from pts.transformers.expression.harmonise_gtex import harmonise_gtex
from pts.transformers.expression.harmonise_pride import harmonise_pride


def test_harmonise_dice_merges_versions_and_outer_genes(tmp_path: Path) -> None:
    dice_dir = tmp_path / 'dice'
    dice_dir.mkdir()
    (dice_dir / 'NK_TPM.csv').write_text(
        'Feature_name,Transcript_Length(bp),Additional_annotations,0,1\n'
        ' ENSG1.1 ,100,foo,1.0,2.0\n'
        'ENSG1.2,100,foo,3.0,4.0\n'
        'ENSG2.1,200,bar,5.0,6.0\n'
    )
    (dice_dir / 'TH1_TPM.csv').write_text(
        'Feature_name,Transcript_Length(bp),Additional_annotations,0\nENSG1.1,100,foo,10.0\nENSG3.4,300,baz,7.0\n'
    )
    mapping_path = tmp_path / 'DICE_ontology_mapping.txt'
    mapping_path.write_text('full_name\tcelltype\tontology_id\nNK cell\tNK\tCL_0000623\nTH1 cell\tTH1\tCL_0000545\n')

    dest = tmp_path / 'out_dice'
    harmonise_dice(
        source={'dice_directory': str(dice_dir), 'mapping_path': str(mapping_path)},
        destination={'baseline_expression': str(dest)},
    )

    df = pl.read_parquet(dest / 'parquet' / '*.parquet').sort('targetId', 'donorId')
    assert df.height == 9  # 3 genes x (2 NK + 1 TH1 samples)
    nk_ensg1 = df.filter((pl.col('targetId') == 'ENSG1') & (pl.col('donorId') == 'NK-0')).item(0, 'expression')
    assert nk_ensg1 == 4.0  # 1.0 + 3.0 summed across ENSG1.1 and ENSG1.2
    nk_ensg3 = df.filter((pl.col('targetId') == 'ENSG3') & (pl.col('donorId') == 'NK-0')).item(0, 'expression')
    assert nk_ensg3 is None  # outer join null for missing gene in NK
    assert set(df.get_column('celltypeBiosampleId').to_list()) == {'CL_0000623', 'CL_0000545'}


def test_harmonise_pride_parses_sdrf_uniprot_and_nulls(tmp_path: Path) -> None:
    pride_dir = tmp_path / 'pride'
    proj = pride_dir / 'PXD000561'
    proj.mkdir(parents=True)

    (proj / 'PXD000561_OpenTargets_ppb.txt').write_text(
        'ENSG\tGene Symbol\tProtein IDs\tPXD000561-Sample-1\tPXD000561-Sample-2\tPXD000561-Sample-Unmapped\n'
        'ENSG1\tG1\tsp|Q9NQ94-2|G1_HUMAN\t100.5\t\t999.0\n'
        '<NA>\tG2\tP12345\t\t50.0\t1.0\n'
    )
    sdrf = [
        {
            'experimentId': 'PXD000561',
            'experimentalDesigns': [
                {
                    'assayId': 'PXD000561-Sample-1',
                    'tissue': 'Adrenal gland',
                    'individual': 1,
                    'sex': 'not available',
                    'age': 'not available',
                },
                {
                    'assayId': 'PXD000561-Sample-1',  # duplicate technical replicate -> dropped
                    'tissue': 'Bone marrow',
                    'individual': 99,
                    'sex': 'male',
                    'age': '40',
                },
                {
                    'assayId': 'PXD000561-Sample-2',
                    'tissue': 'Adrenal gland',
                    'individual': 2,
                    'sex': 'female',
                    'age': '55',
                },
                {
                    'assayId': 'PXD000561-Sample-Unmapped',
                    'tissue': 'Unknown tissue',
                    'individual': 3,
                    'sex': 'male',
                    'age': '20',
                },
            ],
        }
    ]
    (proj / 'PXD000561_OpenTargets_sdrf.json').write_text(json.dumps(sdrf))

    mapping_path = tmp_path / 'tissue-complete_mapping.tsv'
    mapping_path.write_text('BiosampleId\tPXD000561\tCount\nUBERON_0002369\tAdrenal gland\t1\n')

    dest = tmp_path / 'out_pride'
    harmonise_pride(
        source={'pride_directory': str(pride_dir), 'tissue_ontology_mapping_path': str(mapping_path)},
        destination={'baseline_expression': str(dest)},
        settings={'pride_codes': ['PXD000561']},
    )

    df = pl.read_parquet(dest / 'parquet' / '*.parquet').sort('targetId', 'donorId')
    assert df.height == 4  # 2 proteins x 2 mapped samples (Sample-Unmapped dropped)
    assert df.get_column('targetId').to_list() == ['P12345', 'P12345', 'Q9NQ94', 'Q9NQ94']
    assert df.filter(pl.col('donorId') == 'PXD000561-1').get_column('sex').to_list() == [None, None]
    assert df.filter(pl.col('donorId') == 'PXD000561-2').get_column('sex').to_list() == ['female', 'female']


def test_harmonise_gtex_streams_disjoint_batches_and_metadata(tmp_path: Path) -> None:
    gct_path = tmp_path / 'gene_tpm.gct.gz'
    gct_content = (
        '#1.2\n'
        '4\t3\n'
        'Name\tDescription\tGTEX-1117F-0005-SM-A\tGTEX-1117F-0006-SM-B\tGTEX-111CU-0001-SM-C\n'
        'ENSG000001.5\tG1\t1.0\t2.0\t3.0\n'
        'ENSG000002.1_PAR_Y\tPAR\t9.0\t9.0\t9.0\n'
        'ENSG000003.2\tG3\t4.0\t5.0\t6.0\n'
        'ENSG000004.7\tG4\t7.0\t8.0\t9.0\n'
    )
    with gzip.open(gct_path, 'wt') as f:
        f.write(gct_content)

    sample_meta = tmp_path / 'sample_attributes.txt'
    sample_meta.write_text(
        'SAMPID\tSMTSD\tSMUBRID\n'
        'GTEX-1117F-0005-SM-A\tBrain - Cerebellum\tUBERON:0002037\n'
        'GTEX-1117F-0006-SM-B\tBrain - Cerebellar Hemisphere\tUBERON:0002037\n'
        'GTEX-111CU-0001-SM-C\tCells - Cultured fibroblasts\tEFO:0002009\n'
    )
    subj_meta = tmp_path / 'subject_phenotypes.txt'
    subj_meta.write_text('SUBJID\tSEX\tAGE\nGTEX-1117F\t1\t60-69\nGTEX-111CU\t2\t50-59\n')

    dest = tmp_path / 'out_gtex'
    harmonise_gtex(
        source={
            'gtex_source_data_path': str(gct_path),
            'sample_metadata_path': str(sample_meta),
            'subject_metadata_path': str(subj_meta),
        },
        destination={'baseline_expression': str(dest)},
        settings={'gene_batch_size': 2},
    )

    parts = sorted((dest / 'parquet').glob('*.parquet'))
    assert len(parts) == 2
    df = pl.read_parquet(parts).sort('targetId', 'sampleId')
    assert df.height == 9  # 3 surviving genes (PAR_Y dropped) x 3 samples
    assert sorted(df.get_column('targetId').unique().to_list()) == ['ENSG000001', 'ENSG000003', 'ENSG000004']
    assert set(df.get_column('tissueBiosampleId').to_list()) == {'UBERON_0002037', 'EFO_0002009'}
    assert set(df.get_column('sex').to_list()) == {'M', 'F'}
