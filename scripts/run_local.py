"""Run the whole bronze -> silver -> gold -> model pipeline on a laptop.

Same src/ code as the Databricks notebooks; Parquet replaces Delta and
MLflow logs to ./mlruns.

    python scripts/run_local.py data/uniprot_sprot_eukaryota.tsv.gz --engine spark
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from protloc.cleaning import cleaning_stages, drop_rare_labels, to_silver  # noqa: E402
from protloc.features import add_features, add_split  # noqa: E402
from protloc.modeling import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("--out", default="local_output")
    ap.add_argument("--engine", default="spark", choices=["spark", "sklearn"])
    ap.add_argument("--min-class-count", type=int, default=500)
    ap.add_argument("--mlflow", action="store_true", help="log runs to ./mlruns")
    a = ap.parse_args()

    spark = (SparkSession.builder.master("local[*]").appName("protloc")
             .config("spark.driver.memory", "4g").config("spark.ui.enabled", "false")
             .config("spark.sql.ansi.enabled", "true").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    raw = spark.read.option("sep", "\t").option("header", True).option("quote", "").csv(a.tsv)
    bronze = raw.select(*[F.col(f"`{c}`").alias(c.lower().replace(" ", "_").replace("[", "").replace("]", ""))
                          for c in raw.columns])
    bronze.write.mode("overwrite").parquet(f"{a.out}/bronze")
    bronze = spark.read.parquet(f"{a.out}/bronze")

    print("\nData-quality funnel")
    prev = None
    for name, df in cleaning_stages(bronze):
        n = df.count()
        print(f"  {name:<36} {n:>9,}" + (f"  ({100 * n / prev:5.1f}% of previous)" if prev else ""))
        prev = n

    silver = drop_rare_labels(to_silver(bronze), a.min_class_count)
    silver.write.mode("overwrite").parquet(f"{a.out}/silver")
    silver = spark.read.parquet(f"{a.out}/silver")
    print("\nSilver class counts")
    for r in silver.groupBy("label").count().orderBy(F.desc("count")).collect():
        print(f"  {r['label']:<24} {r['count']:>7,}")

    gold = add_split(add_features(silver))
    gold.write.mode("overwrite").parquet(f"{a.out}/gold")
    gold = spark.read.parquet(f"{a.out}/gold")

    test = gold.filter("split = 'test'")
    top = test.groupBy("label").count().orderBy(F.desc("count")).first()
    print(f"\nMajority-class baseline accuracy: {top['count'] / test.count():.3f}")

    summary = {}
    for model_name in ["logistic_regression", "random_forest"]:
        res = train(gold, model_name, engine=a.engine)
        summary[model_name] = {k: round(v, 3) for k, v in res.metrics.items()}
        print(f"\n{model_name} ({a.engine}): {json.dumps(summary[model_name])}")
        print(res.per_class.round(3).to_string(index=False))
        if a.mlflow:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # newer MLflow gates ./mlruns
            import mlflow
            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
            mlflow.set_experiment("protloc-local")
            with mlflow.start_run(run_name=f"{model_name}-{a.engine}"):
                mlflow.log_params({"model": model_name, "engine": a.engine})
                mlflow.log_metrics(res.metrics)

    with open(f"{a.out}/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    spark.stop()


if __name__ == "__main__":
    main()
