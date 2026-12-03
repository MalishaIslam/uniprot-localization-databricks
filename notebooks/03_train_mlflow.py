# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Train & track with MLflow
# MAGIC
# MAGIC Trains a class-weighted multinomial logistic regression and a random forest
# MAGIC with **Spark ML**, logs params, metrics, per-class scores and the confusion
# MAGIC matrix to **MLflow**, and saves the best pipeline to the UC volume.
# MAGIC
# MAGIC `engine = sklearn` is a fallback: if your serverless environment version rejects a
# MAGIC `pyspark.ml` estimator, switch the widget (or raise the environment version in the
# MAGIC notebook's *Environment* panel) and rerun.

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

import json

import matplotlib.pyplot as plt
import mlflow
from pyspark.sql import functions as F

from protloc.features import feature_columns
from protloc.modeling import train

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "protloc")
dbutils.widgets.dropdown("engine", "spark", ["spark", "sklearn"])
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENGINE = dbutils.widgets.get("engine")

GOLD = f"{CATALOG}.{SCHEMA}.gold_features"
MODEL_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/raw/models"

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/protloc-subcellular-location")

gold = spark.table(GOLD)
test = gold.filter("split = 'test'")
n_test = test.count()
majority = test.groupBy("label").count().orderBy(F.desc("count")).first()
baseline_acc = majority["count"] / n_test
print(f"majority-class baseline ({majority['label']}): accuracy = {baseline_acc:.3f}")

# COMMAND ----------


def plot_confusion(cm_df, title):
    norm = cm_df.div(cm_df.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(norm)), norm.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(norm)), norm.index)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(norm)):
        for j in range(len(norm)):
            v = norm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    return fig


results = []
for model_name in ["logistic_regression", "random_forest"]:
    with mlflow.start_run(run_name=f"{model_name}-{ENGINE}"):
        res = train(gold, model_name, engine=ENGINE)
        mlflow.log_params({
            "model": model_name, "engine": ENGINE, "n_features": len(feature_columns(gold)),
            "n_test": n_test, "classes": ",".join(res.labels), "class_weighting": "inverse_frequency",
        })
        mlflow.log_metrics({**res.metrics, "baseline_majority_accuracy": baseline_acc})
        mlflow.log_table(res.per_class, "per_class_metrics.json")
        mlflow.log_figure(plot_confusion(res.confusion, f"{model_name} ({ENGINE})"), "confusion_matrix.png")
        results.append(res)
        print(model_name, json.dumps({k: round(v, 3) for k, v in res.metrics.items()}))

# COMMAND ----------

import pandas as pd

summary = pd.DataFrame([{"model": r.model_name, "engine": r.engine, **r.metrics} for r in results])
display(summary.round(3))

best = max(results, key=lambda r: r.metrics["macro_f1"])
display(best.per_class.round(3))

# COMMAND ----------

# Persist the best model next to the raw data
if best.engine == "spark":
    path = f"{MODEL_DIR}/{best.model_name}_spark"
    best.model.write().overwrite().save(path)
else:
    import joblib

    os.makedirs(MODEL_DIR, exist_ok=True)
    path = f"{MODEL_DIR}/{best.model_name}_sklearn.joblib"
    joblib.dump(best.model, path)
print("saved best model ->", path)

# COMMAND ----------

# MAGIC %md ### Feature importance (random forest)

# COMMAND ----------

rf = next(r for r in results if r.model_name == "random_forest")
feats = feature_columns(gold)
importances = (
    rf.model.stages[-1].featureImportances.toArray() if rf.engine == "spark"
    else rf.model.feature_importances_
)
display(
    pd.DataFrame({"feature": feats, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(15)
    .round(4)
)
