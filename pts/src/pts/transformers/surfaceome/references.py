"""The evidence behind UniProt and HPA locations, which the target dataset does not keep.

* UniProt: each location of a ``SUBCELLULAR LOCATION`` comment carries evidence in braces, an ECO code and
  often a source, e.g. ``Cell membrane {ECO:0000269|PubMed:32381043}``. The target step strips them, so this
  reads the same flat file again and keeps them, one row per location and evidence.
* HPA: each main or additional location has a reliability (Enhanced, Supported, Approved or Uncertain), given
  in the subcellular location file as one list of locations per level.

Locations are matched to the target dataset's by their text with whitespace collapsed, since the target step
strips braces line by line and leaves a space where one was (``Membrane ; Single-pass ...``).
"""

from __future__ import annotations

import gzip
import io
import re
import zipfile
from collections.abc import Iterator

import polars as pl
from otter.storage.synchronous.handle import StorageHandle

BRACES = re.compile(r'\{([^}]*)\}')
MODIFIER = re.compile(r'^\[([^\]]+)\]:\s*(.+)$', re.DOTALL)
HPA_RELIABILITY = ('Enhanced', 'Supported', 'Approved', 'Uncertain')
"""HPA's reliability levels, most reliable first."""
HPA_SOURCES = {'Main location': 'HPA_main', 'Additional location': 'HPA_additional'}
"""The HPA location columns a reliability is given for, and their source in the target dataset."""
UNIPROT_EVIDENCE_SCHEMA = {
    'uniprotId': pl.String,
    'isoform': pl.String,
    'locationKey': pl.String,
    'evidenceCode': pl.String,
    'reference': pl.String,
}


def location_key(location: pl.Expr) -> pl.Expr:
    """A location's text with runs of whitespace as one space and no space before ``;`` or ``,``: its match key."""
    return location.str.replace_all(r'\s+', ' ').str.replace_all(r' ([;,])', '$1').str.strip_chars()


def _key(text: str) -> str:
    return re.sub(r' ([;,])', r'\1', re.sub(r'\s+', ' ', text)).strip()


def _evidences(text: str) -> list[tuple[str, str | None]]:
    """The (ECO code, source) pairs of the braces in ``text``; source is None for a bare code."""
    pairs = []
    for group in BRACES.findall(text):
        for item in group.split(','):
            code, _, source = item.strip().partition('|')
            if code:
                pairs.append((code.strip(), source.strip() or None))
    return pairs


def comment_locations(text: str) -> Iterator[tuple[str | None, str, list[tuple[str, str | None]]]]:
    """The locations of one ``SUBCELLULAR LOCATION`` comment: (isoform, location, evidences of the location).

    The comment is split into sentences at periods outside braces, up to its ``Note=``, as the target step
    splits it. A location's evidences are those before its first ``;`` (what follows is its topology).
    """
    placeholders: list[str] = []

    def hide(match: re.Match[str]) -> str:
        placeholders.append(match.group(0))
        return f'\x00{len(placeholders) - 1}\x00'

    def restore(part: str) -> str:
        return re.sub(r'\x00(\d+)\x00', lambda m: placeholders[int(m.group(1))], part)

    hidden = BRACES.sub(hide, text)
    for part in hidden.split('.'):
        part = part.strip()
        if not part:
            continue
        if part.startswith(('Note=', 'Note ')):
            break
        modifier = MODIFIER.match(part)
        isoform, body = (modifier.group(1).strip(), modifier.group(2)) if modifier else (None, part)
        location = BRACES.sub('', restore(body))
        yield isoform, _key(location), _evidences(restore(body.split(';')[0]))


def _entries(lines: Iterator[str]) -> Iterator[tuple[str, list[str]]]:
    """Each entry's primary accession and its ``SUBCELLULAR LOCATION`` comments, as one text each."""
    accession, comments, current = '', [], None
    for line in lines:
        code, content = line[:2], line[5:].strip()
        if line.startswith('//'):
            if current is not None:
                comments.append(current)
            if accession:
                yield accession, comments
            accession, comments, current = '', [], None
        elif code == 'AC' and not accession:
            accession = content.split(';')[0].strip()
        elif code == 'CC':
            if content.startswith(('-!- ', '-----')):
                if current is not None:
                    comments.append(current)
                current = (
                    content.removeprefix('-!- SUBCELLULAR LOCATION:').strip()
                    if content.startswith('-!- SUBCELLULAR LOCATION:')
                    else None
                )
            elif current is not None:
                current += ' ' + content
        elif current is not None:
            comments.append(current)
            current = None


def uniprot_location_evidence(lines: Iterator[str]) -> pl.DataFrame:
    """One row per UniProt location and evidence: ``UNIPROT_EVIDENCE_SCHEMA``; a location without one has none.

    ``reference`` is the evidence's source as UniProt gives it (``PubMed:32381043``, ``UniProtKB:P12345``).
    """
    rows = [
        (accession, isoform, location, code, source)
        for accession, comments in _entries(lines)
        for comment in comments
        for isoform, location, evidences in comment_locations(comment)
        for code, source in evidences
    ]
    return pl.DataFrame(rows, schema=UNIPROT_EVIDENCE_SCHEMA, orient='row').unique(maintain_order=True)


def read_uniprot_location_evidence(path: str) -> pl.DataFrame:
    """:py:func:`uniprot_location_evidence` of the UniProt flat file at ``path``, gzipped or not."""
    data, _ = StorageHandle(path).read()
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    return uniprot_location_evidence(iter(data.decode('utf-8', errors='replace').splitlines()))


def hpa_reliability(hpa: pl.DataFrame) -> pl.DataFrame:
    """The reliability of each HPA main and additional location.

    Returns ``targetId``, ``locationSource``, ``location`` and ``reliability``.

    Args:
        hpa: The HPA subcellular location table, every column as text.
    """
    levels = pl.concat([
        hpa.select(targetId='Gene', location=pl.col(level).str.split(';'), reliability=pl.lit(level)).explode(
            'location'
        )
        for level in HPA_RELIABILITY
    ]).filter(pl.col('location').is_not_null() & (pl.col('location') != ''))
    located = pl.concat([
        hpa.select(targetId='Gene', location=pl.col(column).str.split(';'), locationSource=pl.lit(source)).explode(
            'location'
        )
        for column, source in HPA_SOURCES.items()
    ]).filter(pl.col('location').is_not_null() & (pl.col('location') != ''))
    return located.join(levels, on=['targetId', 'location'], how='left').select(
        'targetId', 'locationSource', 'location', 'reliability'
    )


def read_hpa(path: str) -> pl.DataFrame:
    """The single TSV in the HPA subcellular location zip at ``path``, every column as text."""
    data, _ = StorageHandle(path).read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        (member,) = archive.namelist()
        content = archive.read(member)
    return pl.read_csv(content, separator='\t', has_header=True, quote_char=None, infer_schema=False)
