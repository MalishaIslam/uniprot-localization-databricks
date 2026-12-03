"""Gold -> model: train and evaluate with Spark ML (default) or scikit-learn.

Spark ML keeps training distributed and is the point of the project. The
scikit-learn path exists because older Databricks serverless environments did
not run every pyspark.ml estimator over Spark Connect; the gold table is small
enough (~100k rows x 52 features) to pull to the driver if needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .features import feature_columns


@dataclass
class Result:
    model_name: str
    engine: str
    labels: list[str]
    confusion: pd.DataFrame  # rows = true, cols = predicted
    metrics: dict[str, float] = field(default_factory=dict)
    per_class: pd.DataFrame | None = None
    model: object | None = None


def metrics_from_confusion(cm: np.ndarray, labels: list[str]) -> tuple[dict, pd.DataFrame]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    per_class = pd.DataFrame(
        {"label": labels, "support": support.astype(int), "precision": precision,
         "recall": recall, "f1": f1}
    )
    metrics = {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
    }
    return metrics, per_class


def class_weights(train: DataFrame) -> dict[str, float]:
    """Inverse-frequency weights so rare compartments are not ignored."""
    counts = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}
    total, k = sum(counts.values()), len(counts)
    return {lab: total / (k * c) for lab, c in counts.items()}


def _with_weights(df: DataFrame, weights: dict[str, float]) -> DataFrame:
    mapping = F.create_map(*[x for kv in weights.items() for x in (F.lit(kv[0]), F.lit(kv[1]))])
    return df.withColumn("weight", mapping[F.col("label")])


# --------------------------------------------------------------------------- Spark ML
def train_spark(gold: DataFrame, model_name: str = "random_forest", seed: int = 42) -> Result:
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler

    feats = feature_columns(gold)
    train = gold.filter(F.col("split") == "train")
    test = gold.filter(F.col("split") == "test")
    train = _with_weights(train, class_weights(train))

    indexer = StringIndexer(inputCol="label", outputCol="label_idx", stringOrderType="alphabetAsc")
    assembler = VectorAssembler(inputCols=feats, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features")

    if model_name == "logistic_regression":
        clf = LogisticRegression(
            featuresCol="features", labelCol="label_idx", weightCol="weight",
            family="multinomial", maxIter=200, regParam=1e-3, elasticNetParam=0.0,
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            featuresCol="features", labelCol="label_idx", weightCol="weight",
            numTrees=100, maxDepth=12, featureSubsetStrategy="sqrt", seed=seed,
        )
    else:
        raise ValueError(model_name)

    model = Pipeline(stages=[indexer, assembler, scaler, clf]).fit(train)
    labels = list(model.stages[0].labels)

    pred = model.transform(test)
    pairs = pred.groupBy("label_idx", "prediction").count().toPandas()
    k = len(labels)
    cm = np.zeros((k, k), dtype=int)
    for r in pairs.itertuples(index=False):
        cm[int(r.label_idx), int(r.prediction)] = int(r.count)

    metrics, per_class = metrics_from_confusion(cm, labels)
    return Result(model_name, "spark", labels, pd.DataFrame(cm, index=labels, columns=labels),
                  metrics, per_class, model)


# ----------------------------------------------------------------- scikit-learn
def train_sklearn(gold: DataFrame, model_name: str = "random_forest", seed: int = 42) -> Result:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = feature_columns(gold)
    pdf = gold.select("label", "split", *feats).toPandas()
    tr, te = pdf[pdf.split == "train"], pdf[pdf.split == "test"]
    labels = sorted(tr.label.unique())

    if model_name == "logistic_regression":
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced"))
    elif model_name == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                     class_weight="balanced", random_state=seed)
    else:
        raise ValueError(model_name)

    clf.fit(tr[feats], tr.label)
    cm = confusion_matrix(te.label, clf.predict(te[feats]), labels=labels)
    metrics, per_class = metrics_from_confusion(cm, labels)
    return Result(model_name, "sklearn", labels, pd.DataFrame(cm, index=labels, columns=labels),
                  metrics, per_class, clf)


def train(gold: DataFrame, model_name: str, engine: str = "spark", seed: int = 42) -> Result:
    if engine == "spark":
        return train_spark(gold, model_name, seed)
    if engine == "sklearn":
        return train_sklearn(gold, model_name, seed)
    raise ValueError(engine)
