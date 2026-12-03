"""Bronze -> silver: standardise UniProt columns, clean sequences, parse location labels.

Everything here is built from native Spark SQL expressions (no Python UDFs), so it
runs on Databricks serverless / Spark Connect and stays fast on large tables.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# Accepted input names -> standard column name. Covers both the raw UniProt TSV
# headers and the header-sanitised names written to the bronze Delta table.
UNIPROT_COLUMNS = {
    "Entry": "accession", "entry": "accession",
    "Entry Name": "entry_name",
    "Organism": "organism",
    "Length": "length",
    "Sequence": "sequence",
    "Subcellular location [CC]": "location_cc", "subcellular_location_cc": "location_cc",
}

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

# Label name -> case-insensitive regex matched against the cleaned location text.
# Word boundaries keep e.g. "Cytoplasmic vesicle" from counting as "Cytoplasm".
LOCATION_RULES: dict[str, str] = {
    "nucleus": r"(?i)\bnucle(us|olus|oplasm)\b",
    "cytoplasm": r"(?i)\b(cytoplasm|cytosol)\b",
    "secreted": r"(?i)\bsecreted\b",
    "mitochondrion": r"(?i)\bmitochondri",
    "cell_membrane": r"(?i)\b(cell|plasma) membrane\b",
    "endoplasmic_reticulum": r"(?i)\bendoplasmic reticulum\b",
    "golgi": r"(?i)\bgolgi\b",
    "lysosome_vacuole": r"(?i)\b(lysosom|vacuol)",
    "peroxisome": r"(?i)\bperoxisom",
    "plastid": r"(?i)\b(plastid|chloroplast)",
}


def standardize_columns(raw: DataFrame) -> DataFrame:
    """Rename UniProt TSV headers to snake_case and cast types."""
    df = raw
    for src, dst in UNIPROT_COLUMNS.items():
        if src in df.columns:
            df = df.withColumnRenamed(src, dst)
    missing = sorted({c for c in UNIPROT_COLUMNS.values() if c not in df.columns})
    if missing:
        raise ValueError(f"Input is missing UniProt columns: {missing}")
    return df.withColumn("length", F.col("length").cast("int"))


def clean_location_text(col: F.Column) -> F.Column:
    """Strip the UniProt CC boilerplate down to the location terms.

    'SUBCELLULAR LOCATION: [Isoform 1]: Nucleus {ECO:...}. Note=Moves to ...'
      -> 'Nucleus.'
    Only the first (canonical) statement is kept: text after the first
    '[Isoform' block for a *second* isoform is dropped, and free-text Notes are
    removed because they mention locations the protein only visits.
    """
    c = F.regexp_replace(col, r"SUBCELLULAR LOCATION:\s*", "")
    c = F.regexp_replace(c, r"\{[^}]*\}", "")  # evidence codes
    c = F.regexp_replace(c, r"^\s*\[Isoform [^\]]+\]:\s*", "")  # leading isoform tag
    c = F.regexp_replace(c, r"\[Isoform [^\]]+\]:.*$", "")  # other isoforms
    c = F.regexp_replace(c, r"Note=.*$", "")  # free-text notes
    c = F.regexp_replace(c, r"\s+", " ")
    return F.trim(c)


def location_labels(clean_col: F.Column) -> F.Column:
    """Array of every location class mentioned in the cleaned text."""
    hits = [F.when(clean_col.rlike(rx), F.lit(name)) for name, rx in LOCATION_RULES.items()]
    return F.filter(F.array(*hits), lambda x: x.isNotNull())


def has_location(df: DataFrame) -> DataFrame:
    """Step 1: keep entries that have a subcellular-location comment at all."""
    return df.filter(F.col("location_cc").isNotNull() & (F.trim("location_cc") != ""))


def clean_sequences(df: DataFrame, min_len: int = 50, max_len: int = 2000) -> DataFrame:
    """Step 2: normalise sequences; keep the 20 standard amino acids only
    (drops X/B/Z/U/O) and lengths in [min_len, max_len]."""
    return (
        df.withColumn("sequence", F.upper(F.regexp_replace("sequence", r"\s+", "")))
        .withColumn("seq_len", F.length("sequence"))
        .filter(F.col("sequence").rlike(rf"^[{STANDARD_AA}]+$"))
        .filter(F.col("seq_len").between(min_len, max_len))
    )


def assign_single_label(df: DataFrame) -> DataFrame:
    """Step 3: parse the location comment; keep proteins whose canonical form maps
    to exactly one class (multi-location proteins are ambiguous for a
    single-label classifier)."""
    return (
        df.withColumn("location_clean", clean_location_text(F.col("location_cc")))
        .withColumn("labels", location_labels(F.col("location_clean")))
        .filter(F.size("labels") == 1)
        .withColumn("label", F.col("labels")[0])
    )


def deduplicate(df: DataFrame) -> DataFrame:
    """Step 4: one row per unique sequence; drop sequences whose copies disagree
    on the label."""
    w = Window.partitionBy("sequence")
    return (
        df.withColumn("n_labels_for_seq", F.size(F.collect_set("label").over(w)))
        .filter(F.col("n_labels_for_seq") == 1)
        .withColumn("rk", F.row_number().over(w.orderBy("accession")))
        .filter(F.col("rk") == 1)
    )


def cleaning_stages(bronze: DataFrame, min_len: int = 50, max_len: int = 2000) -> list[tuple[str, DataFrame]]:
    """Every intermediate DataFrame, for a data-quality funnel report."""
    s0 = standardize_columns(bronze)
    s1 = has_location(s0)
    s2 = clean_sequences(s1, min_len, max_len)
    s3 = assign_single_label(s2)
    s4 = deduplicate(s3)
    return [
        ("bronze rows", s0),
        ("has location comment", s1),
        ("standard AAs, length ok", s2),
        ("exactly one location class", s3),
        ("unique, label-consistent sequence", s4),
    ]


def to_silver(bronze: DataFrame, min_len: int = 50, max_len: int = 2000) -> DataFrame:
    """Clean bronze rows into one row per unique sequence with a single label."""
    df = cleaning_stages(bronze, min_len, max_len)[-1][1]
    return df.select(
        "accession",
        "entry_name",
        "organism",
        "sequence",
        "seq_len",
        "location_clean",
        "label",
    )


def drop_rare_labels(silver: DataFrame, min_count: int = 500) -> DataFrame:
    """Remove classes with fewer than `min_count` proteins."""
    keep = (
        silver.groupBy("label")
        .count()
        .filter(F.col("count") >= min_count)
        .select("label")
    )
    return silver.join(keep, "label", "inner")
