import numpy as np
import pytest

from protloc.features import add_features, add_split
from protloc.modeling import metrics_from_confusion, train


def test_metrics_from_confusion():
    cm = np.array([[8, 2], [1, 9]])
    m, per = metrics_from_confusion(cm, ["a", "b"])
    assert m["accuracy"] == pytest.approx(17 / 20)
    p_a, r_a = 8 / 9, 8 / 10
    p_b, r_b = 9 / 11, 9 / 10
    f_a, f_b = 2 * p_a * r_a / (p_a + r_a), 2 * p_b * r_b / (p_b + r_b)
    assert m["macro_f1"] == pytest.approx((f_a + f_b) / 2)
    assert m["balanced_accuracy"] == pytest.approx((r_a + r_b) / 2)
    assert list(per.label) == ["a", "b"]


@pytest.fixture(scope="module")
def toy_gold(spark):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        if i % 2:  # 'secreted': hydrophobic N-terminus
            s = "M" + "".join(rng.choice(list("LLLAVIF"), 20)) + "".join(rng.choice(list("GSTNQDEKR"), 80))
            lab = "secreted"
        else:      # 'nucleus': basic, polar
            s = "M" + "".join(rng.choice(list("KKRRSPGNQDE"), 100))
            lab = "nucleus"
        rows.append((f"P{i}", lab, len(s), s))
    df = spark.createDataFrame(rows, ["accession", "label", "seq_len", "sequence"])
    return add_split(add_features(df))


@pytest.mark.parametrize("engine", ["spark", "sklearn"])
@pytest.mark.parametrize("model", ["logistic_regression", "random_forest"])
def test_train_separable_toy(toy_gold, engine, model):
    res = train(toy_gold, model, engine=engine)
    assert res.labels == ["nucleus", "secreted"]
    assert res.metrics["accuracy"] > 0.95
    assert res.confusion.values.sum() == toy_gold.filter("split = 'test'").count()
