# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Features → gold
# MAGIC
# MAGIC 53 sequence features computed with native Spark SQL expressions
# MAGIC (`src/protloc/features.py`): global and N-terminal amino-acid composition,
# MAGIC hydropathy, charge, C-terminal targeting motifs (PTS1, KDEL) and a sliding-window
# MAGIC transmembrane-helix count. Adds a deterministic train/test split column.

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

from pyspark.sql import functions as F

from protloc.features import add_features, add_split, feature_columns

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "protloc")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

SILVER = f"{CATALOG}.{SCHEMA}.silver_proteins"
GOLD = f"{CATALOG}.{SCHEMA}.gold_features"

# COMMAND ----------

gold = add_split(add_features(spark.table(SILVER)), test_frac=0.2, seed=42)
gold.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(GOLD)

gold = spark.table(GOLD)
feats = feature_columns(gold)
print(f"gold rows: {gold.count():,} | features: {len(feats)}")
display(gold.groupBy("split", "label").count().orderBy("label", "split"))

# COMMAND ----------

# MAGIC %md ### Do the features make biological sense?
# MAGIC Secreted proteins should have a hydrophobic N-terminus (signal peptide);
# MAGIC mitochondrial ones a basic, Ser/Thr-rich N-terminus; peroxisomal ones the PTS1 motif.

# COMMAND ----------

display(
    gold.groupBy("label").agg(
        F.round(F.avg("nterm_gravy"), 2).alias("nterm_gravy"),
        F.round(F.avg("nterm_basic"), 3).alias("nterm_basic"),
        F.round(F.avg("nterm_hydroxyl"), 3).alias("nterm_ser_thr"),
        F.round(F.avg("pts1"), 3).alias("pts1_rate"),
        F.round(F.avg("er_retention"), 3).alias("kdel_rate"),
        F.round(F.avg("tm_segments"), 2).alias("tm_segments"),
        F.round(F.avg("max_hydro_window"), 2).alias("max_hydro_window"),
        F.count("*").alias("n"),
    ).orderBy("label")
)
