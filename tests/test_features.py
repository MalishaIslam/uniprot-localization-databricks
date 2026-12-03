import pytest

from protloc.cleaning import STANDARD_AA
from protloc.features import KD, add_features, add_split, feature_columns


def _features(spark, sequence):
    df = spark.createDataFrame([("P1", "nucleus", len(sequence), sequence)],
                               ["accession", "label", "seq_len", "sequence"])
    return add_features(df).first().asDict()


def test_feature_count(spark):
    df = spark.createDataFrame([("P1", "nucleus", 60, "M" * 60)], ["accession", "label", "seq_len", "sequence"])
    assert len(feature_columns(add_features(df))) == 52


def test_composition_and_gravy_match_python(spark):
    s = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQ"
    f = _features(spark, s)
    assert sum(f[f"aac_{a}"] for a in STANDARD_AA) == pytest.approx(1.0)
    assert f["aac_K"] == pytest.approx(s.count("K") / len(s))
    assert f["gravy"] == pytest.approx(sum(KD[a] for a in s) / len(s))
    nt = s[:30]
    assert f["nterm_gravy"] == pytest.approx(sum(KD[a] for a in nt) / 30)
    assert f["net_charge"] == pytest.approx(
        (s.count("K") + s.count("R") - s.count("D") - s.count("E")) / len(s))


def test_targeting_motifs(spark):
    assert _features(spark, "M" + "G" * 60 + "SKL")["pts1"] == 1.0
    assert _features(spark, "M" + "G" * 60 + "SKA")["pts1"] == 0.0
    assert _features(spark, "M" + "G" * 60 + "KDEL")["er_retention"] == 1.0
    two_tm = "M" + "G" * 10 + "L" * 20 + "G" * 10 + "V" * 19 + "G" * 10
    assert _features(spark, two_tm)["tm_runs"] == 2.0
    assert _features(spark, "M" + "G" * 10 + "L" * 17 + "G" * 10)["tm_runs"] == 0.0


def test_split_is_deterministic(spark):
    df = spark.createDataFrame([(f"P{i}", "x") for i in range(5000)], ["accession", "label"])
    a = {r["accession"]: r["split"] for r in add_split(df).collect()}
    b = {r["accession"]: r["split"] for r in add_split(df.repartition(7)).collect()}
    assert a == b
    frac = sum(v == "test" for v in a.values()) / len(a)
    assert 0.17 < frac < 0.23
