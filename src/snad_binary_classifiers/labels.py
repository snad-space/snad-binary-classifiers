import csv
import json
from importlib.resources import files

import numpy as np

DATA = files(__package__) / "data"
AKB = DATA / "akb_objects.json"
BTS = DATA / "sne_sn_clf_metadata.csv"
SN_TAGS = {"SNIa", "SN", "SLSN", "CCSN"}
SKIP_TAG_SETS = (
    {"Galaxy"},
    {"Galaxy", "uncertain"},
    {"interaction"},
    {"1-point"},
    {"LSB", "uncertain"},
    {"M_dwarf_flare", "uncertain"},
    {"VAR", "uncertain"},
)


def read_akb(path=AKB):
    with path.open(encoding="utf-8") as file:
        return {row["oid"]: set(row["tags"]) for row in json.load(file)}


def read_bts(path=BTS):
    with path.open(encoding="utf-8") as file:
        return {int(row["OID"]) for row in csv.DictReader(file)}


def rb_labels(akb):
    """Map eligible AKB objects to 0 (artefact) or 1 (real)."""
    labels = {}
    for oid, tags in akb.items():
        if tags in SKIP_TAG_SETS or tags & {"STAR", "Asteroid", "Comet"}:
            continue
        if {"artefact", "uncertain"} <= tags:
            continue
        labels[oid] = int("artefact" not in tags)
    return labels


def matching_rows(oids, selected):
    """Limit temporary arrays when matching against the full DR23 catalogue."""
    selected = np.array(list(selected), dtype=np.uint64)
    step = 1_000_000
    return np.concatenate(
        [
            start + np.flatnonzero(np.isin(oids[start : start + step], selected))
            for start in range(0, len(oids), step)
        ]
    )


def rb_sample(oids, akb):
    labels = rb_labels(akb)
    rows = matching_rows(oids, labels)
    return rows, np.array([labels[oid] for oid in oids[rows]], dtype=int)


def sn_sample(oids, akb, bts):
    """Use vetted BTS positives, non-SN AKB objects and 10,000 field objects."""
    matched = matching_rows(oids, akb.keys() | bts)
    known = oids[matched]
    positives = matched[np.isin(known, list(bts))]
    eligible = {oid for oid in rb_labels(akb) if not akb[oid] & SN_TAGS} - bts
    negatives = matched[np.isin(known, list(eligible))]

    # Sample without allocating a permutation of the whole survey.
    size = 10_000 + len(matched)
    if len(oids) < size:
        raise ValueError("SN training needs 10,000 objects outside AKB and BTS")
    draw = np.random.default_rng(42).choice(len(oids), size, replace=False)
    field = draw[~np.isin(draw, matched)][:10_000]
    rows = np.concatenate((positives, negatives, np.sort(field)))
    return rows, (np.arange(len(rows)) < len(positives)).astype(int)
