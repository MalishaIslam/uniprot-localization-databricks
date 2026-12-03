import pytest
from conftest import seq
from pyspark.sql import functions as F

from protloc.cleaning import clean_location_text, drop_rare_labels, location_labels, to_silver

COLS = ["Entry", "Entry Name", "Organism", "Length", "Sequence", "Subcellular location [CC]"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("SUBCELLULAR LOCATION: Nucleus {ECO:0000269|PubMed:123}.", "Nucleus ."),
        ("SUBCELLULAR LOCATION: Secreted {ECO:0000250}. Note=Found in cytoplasm under stress.",
         "Secreted ."),
        ("SUBCELLULAR LOCATION: [Isoform 1]: Nucleus {ECO:1}. [Isoform 2]: Cytoplasm {ECO:2}.",
         "Nucleus ."),
        ("SUBCELLULAR LOCATION: Cell membrane {ECO:1}; Single-pass type I membrane protein {ECO:1}.",
         "Cell membrane ; Single-pass type I membrane protein ."),
    ],
)
def test_clean_location_text(spark, raw, expected):
    out = spark.createDataFrame([(raw,)], ["x"]).select(clean_location_text(F.col("x"))).first()[0]
    assert out == expected


@pytest.mark.parametrize(
    "text, labels",
    [
        ("Nucleus.", ["nucleus"]),
        ("Nucleus, nucleolus.", ["nucleus"]),
        ("Cytoplasm. Nucleus.", ["nucleus", "cytoplasm"]),
        ("Cytoplasmic vesicle membrane.", []),  # not 'cytoplasm'
        ("Cell membrane; Multi-pass membrane protein.", ["cell_membrane"]),
        ("Mitochondrion matrix.", ["mitochondrion"]),
        ("Endoplasmic reticulum membrane.", ["endoplasmic_reticulum"]),
        ("Golgi apparatus, trans-Golgi network.", ["golgi"]),
        ("Lysosome lumen.", ["lysosome_vacuole"]),
        ("Vacuole membrane.", ["lysosome_vacuole"]),
        ("Peroxisome matrix.", ["peroxisome"]),
        ("Plastid, chloroplast stroma.", ["plastid"]),
        ("Secreted, extracellular space.", ["secreted"]),
    ],
)
def test_location_labels(spark, text, labels):
    out = spark.createDataFrame([(text,)], ["x"]).select(location_labels(F.col("x"))).first()[0]
    assert sorted(out) == sorted(labels)


def test_to_silver_rules(spark):
    nuc = "SUBCELLULAR LOCATION: Nucleus {ECO:1}."
    sec = "SUBCELLULAR LOCATION: Secreted {ECO:1}."
    rows = [
        ("P1", "A_HUMAN", "Homo sapiens", "60", seq("MKTAYIAKQR"), nuc),          # keep
        ("P2", "B_HUMAN", "Homo sapiens", "60", seq("MKTAYIAKQR"), nuc),          # dup, same label -> collapse
        ("P3", "C_HUMAN", "Homo sapiens", "60", seq("MSTXLLAVVG"), nuc),          # X residue -> drop
        ("P4", "D_HUMAN", "Homo sapiens", "20", seq("MLLAVVGSTR", 20), nuc),      # too short -> drop
        ("P5", "E_HUMAN", "Homo sapiens", "60", seq("MGGSWLLAVA"),                # two compartments -> drop
         "SUBCELLULAR LOCATION: Nucleus {ECO:1}. Cytoplasm {ECO:1}."),
        ("P6", "F_HUMAN", "Homo sapiens", "60", seq("MPPLRVWAAA"), sec),          # conflicting dup
        ("P7", "G_HUMAN", "Homo sapiens", "60", seq("MPPLRVWAAA"), nuc),          # conflicting dup
        ("P8", "H_HUMAN", "Homo sapiens", "60", seq("mlrrsplivv"), sec),          # lower-case -> keep
        ("P9", "I_HUMAN", "Homo sapiens", "60", seq("MAAAAKKKKE"), None),         # no location -> drop
    ]
    silver = to_silver(spark.createDataFrame(rows, COLS))
    got = {r["accession"]: r["label"] for r in silver.collect()}
    assert got == {"P1": "nucleus", "P8": "secreted"}
    assert silver.filter(F.col("sequence").rlike("[a-z]")).count() == 0


def test_drop_rare_labels(spark):
    df = spark.createDataFrame([("a", "x")] * 3 + [("b", "y")], ["accession", "label"])
    assert {r["label"] for r in drop_rare_labels(df, min_count=2).collect()} == {"x"}
