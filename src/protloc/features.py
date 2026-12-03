"""Silver -> gold: sequence features from native Spark expressions (no UDFs).

Feature groups (53 total)
- Global amino-acid composition (20)
- N-terminal composition, first 30 residues (20): signal peptides and
  mitochondrial/chloroplast transit peptides live here.
- Physicochemical summaries (9): log length, GRAVY hydropathy (whole and
  N-terminal), net charge (whole and N-terminal), aromaticity, N-terminal
  basic / acidic / Ser+Thr content.
- C-terminal signals (2): peroxisomal PTS1 tripeptide, ER-retention KDEL/HDEL.
- Transmembrane helices (2): Kyte-Doolittle average over 19-residue sliding
  windows (Kyte & Doolittle 1982). `tm_segments` counts separate stretches
  with window average > 1.6 after the first 35 residues (so a signal peptide
  is not counted as a TM helix); `max_hydro_window` is the highest window.
"""

from __future__ import annotations

from functools import reduce

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .cleaning import STANDARD_AA

N_TERM = 30
TM_WINDOW = 19
TM_THRESHOLD = 1.6
TM_SKIP = 35  # ignore windows starting in the signal-peptide region

# Kyte-Doolittle hydropathy
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def _count(col: F.Column, aa: str) -> F.Column:
    return F.length(col) - F.length(F.regexp_replace(col, aa, ""))


def _weighted_sum(counts: dict[str, F.Column], weights: dict[str, float]) -> F.Column:
    return reduce(lambda a, b: a + b, [counts[a] * F.lit(w) for a, w in weights.items()])


def _with_hydropathy_windows(df: DataFrame) -> DataFrame:
    """Add `_win`: array of mean KD hydropathy for every 19-residue window.

    Built with higher-order functions (transform/slice/aggregate), so it runs in
    the JVM / Photon with no Python UDF. The per-residue array is materialised
    as its own column first so each window does not recompute it.
    """
    seq = F.col("sequence")
    kd_map = F.create_map(*[x for aa, v in KD.items() for x in (F.lit(aa), F.lit(v))])
    positions = F.sequence(F.lit(1), F.length(seq))
    df = df.withColumn("_kd", F.transform(positions, lambda i: kd_map[seq.substr(i, F.lit(1))]))
    n_win = F.greatest(F.size("_kd") - (TM_WINDOW - 1), F.lit(1))
    window_mean = lambda i: F.aggregate(  # noqa: E731
        F.slice("_kd", i, TM_WINDOW), F.lit(0.0), lambda acc, x: acc + x
    ) / F.lit(float(TM_WINDOW))
    return df.withColumn("_win", F.transform(F.sequence(F.lit(1), n_win), window_mean))


def _tm_segments(win: F.Column) -> F.Column:
    """Number of separate runs of windows above the threshold, after TM_SKIP."""
    starts = F.filter(
        F.sequence(F.lit(2), F.greatest(F.size(win), F.lit(2))),
        lambda i: (i > TM_SKIP)
        & (F.element_at(win, i) > TM_THRESHOLD)
        & (F.element_at(win, i - 1) <= TM_THRESHOLD),
    )
    return F.size(starts).cast("double")


def add_features(silver: DataFrame) -> DataFrame:
    silver = _with_hydropathy_windows(silver)
    seq = F.col("sequence")
    nterm = F.substring(seq, 1, N_TERM)
    L = F.length(seq).cast("double")
    Ln = F.length(nterm).cast("double")

    g = {aa: _count(seq, aa) for aa in STANDARD_AA}
    n = {aa: _count(nterm, aa) for aa in STANDARD_AA}

    cols = {}
    for aa in STANDARD_AA:
        cols[f"aac_{aa}"] = g[aa] / L
        cols[f"nterm_{aa}"] = n[aa] / Ln

    cols["log_len"] = F.log1p(L)
    cols["gravy"] = _weighted_sum(g, KD) / L
    cols["nterm_gravy"] = _weighted_sum(n, KD) / Ln
    cols["net_charge"] = ((g["K"] + g["R"]) - (g["D"] + g["E"])) / L
    cols["nterm_net_charge"] = ((n["K"] + n["R"]) - (n["D"] + n["E"])) / Ln
    cols["aromaticity"] = (g["F"] + g["W"] + g["Y"]) / L
    cols["nterm_basic"] = (n["K"] + n["R"]) / Ln
    cols["nterm_acidic"] = (n["D"] + n["E"]) / Ln
    cols["nterm_hydroxyl"] = (n["S"] + n["T"]) / Ln  # enriched in transit peptides
    cols["pts1"] = seq.rlike(r"[SAC][KRH][LM]$").cast("double")
    cols["er_retention"] = seq.rlike(r"[KH]DEL$").cast("double")
    cols["tm_segments"] = _tm_segments(F.col("_win"))
    cols["max_hydro_window"] = F.array_max("_win")

    return silver.select("accession", "label", "seq_len", *[c.alias(k) for k, c in cols.items()])


def feature_columns(df: DataFrame) -> list[str]:
    skip = {"accession", "label", "seq_len", "label_idx", "weight", "split"}
    return [c for c in df.columns if c not in skip]


def add_split(gold: DataFrame, test_frac: float = 0.2, seed: int = 42) -> DataFrame:
    """Deterministic random train/test assignment from a hash of the accession.

    Reproducible across runs and engines (unlike randomSplit, whose result can
    change with partitioning). Note: this is not a homology-aware split; see the
    README for why that matters.
    """
    h = F.abs(F.xxhash64(F.col("accession"), F.lit(seed))) % 10_000
    return gold.withColumn(
        "split", F.when(h < int(test_frac * 10_000), F.lit("test")).otherwise(F.lit("train"))
    )
