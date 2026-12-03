"""Silver -> gold: sequence features from native Spark expressions (no UDFs).

Feature groups (52 total)
- Global amino-acid composition (20)
- N-terminal composition, first 30 residues (20): signal peptides and
  mitochondrial/chloroplast transit peptides live here.
- Physicochemical summaries (9): log length, GRAVY hydropathy (whole and
  N-terminal), net charge (whole and N-terminal), aromaticity, N-terminal
  basic / acidic / Ser+Thr content.
- C-terminal signals (2): peroxisomal PTS1 tripeptide, ER-retention KDEL/HDEL.
- Hydrophobic stretch count proxy (1): runs of >= 18 hydrophobic residues,
  a rough transmembrane-helix detector.
"""

from __future__ import annotations

from functools import reduce

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .cleaning import STANDARD_AA

N_TERM = 30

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


def add_features(silver: DataFrame) -> DataFrame:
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
    # Number of >=18-residue hydrophobic runs (crude TM-helix count)
    hydrophobic_runs = F.regexp_replace(seq, r"[AILMFVWC]{18,}", "#")
    cols["tm_runs"] = _count(hydrophobic_runs, "#").cast("double")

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
