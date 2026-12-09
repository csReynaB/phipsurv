"""Read per-sample enrichment lists or complete per-sample numeric tables.

The contract matches phipml: a directory or SAMPLE_NAME<TAB>PATH manifest.
For numeric values every sample must contain the same peptide panel, so an
unmeasured peptide cannot silently become a zero or an absence call.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from phipsurv.io.data_handler import _read_table

if TYPE_CHECKING:
    from phipsurv.io.data_handler import Config


def _sample_paths(config: Config) -> list[tuple[str | None, Path]]:
    source = config.data_input
    if source.is_dir():
        paths = sorted({p.resolve() for pattern in config.sample_file_patterns
                        for p in source.glob(pattern) if p.is_file()})
        specs = [(None, p) for p in paths]
    else:
        if not source.is_file():
            raise FileNotFoundError(source)
        specs = []
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = [part.strip() for part in line.split("\t")]
            if not specs and fields in (["sample_name", "path"], ["sample", "path"]):
                continue
            if len(fields) not in (1, 2):
                raise ValueError("Manifest expects PATH or SAMPLE_NAME<TAB>PATH")
            sample, name = (None, fields[0]) if len(fields) == 1 else fields
            if not name or (len(fields) == 2 and not sample):
                raise ValueError("Empty sample or file path in manifest")
            path = Path(name).expanduser()
            specs.append((sample, (path if path.is_absolute() else source.parent / path).resolve()))
    if not specs:
        raise ValueError(f"No sample files found in {source}")
    if any(not p.is_file() for _, p in specs):
        raise FileNotFoundError("Manifest refers to a missing sample file")
    return specs


def read_sample_files(config: Config) -> pd.DataFrame:
    entries: dict[str, pd.Series] = {}
    for given_name, path in _sample_paths(config):
        if path.suffix.lower() not in {".csv", ".tsv", ".txt", ".xlsx", ".xls"}:
            raise ValueError(f"Unsupported sample-file extension: {path}")
        name = given_name
        if name is None:
            match = re.search(config.sample_name_regex, path.stem) if config.sample_name_regex else None
            if config.sample_name_regex and match is None:
                raise ValueError(f"Sample filename does not match regex: {path.name}")
            name = (match.group("sample") if "sample" in match.groupdict() else
                    match.group(1) if match.lastindex else match.group(0)) if match else path.stem
        if not name or name in entries:
            raise ValueError(f"Empty or duplicate sample name: {name!r}")
        table = _read_table(path)
        id_col = config.sample_file_peptide_column
        if id_col not in table:
            raise KeyError(f"Missing peptide ID column {id_col!r} in {path.name}")
        ids = table[id_col]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing or blank peptide ID in {path.name}")
        ids = ids.astype(str).str.strip()
        if ids.duplicated().any():
            raise ValueError(f"Duplicate peptide ID in {path.name}")
        value_col = config.sample_file_value_column
        if value_col is None:
            entries[name] = pd.Series(1, index=ids, dtype="uint8")
        else:
            if value_col not in table:
                raise KeyError(f"Missing numeric column {value_col!r} in {path.name}")
            values = pd.to_numeric(table[value_col], errors="coerce")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"Non-finite numeric values in {path.name}")
            entries[name] = pd.Series(values.to_numpy(dtype=float), index=ids)
    out = pd.DataFrame.from_dict(entries, orient="index")
    out.index.name = config.col_sample_name
    out = out.reindex(sorted(out.columns), axis=1)
    if config.sample_file_value_column is None:
        return out.fillna(0).astype("uint8")
    if out.isna().any().any():
        raise ValueError("Numeric sample files have unequal peptide panels; supply a complete panel for each sample")
    return out.astype(float)
