# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Clean → silver
# MAGIC
# MAGIC Turns raw UniProt rows into one row per unique protein sequence with a single,
# MAGIC unambiguous location label. All logic lives in `src/protloc/cleaning.py`
# MAGIC (unit-tested, no Python UDFs, runs on serverless).
# MAGIC
# MAGIC | Step | Rule |
# MAGIC |---|---|
# MAGIC | Location present | drop entries with no subcellular-location comment |
# MAGIC | Sequence QC | only the 20 standard amino acids; 50 ≤ length ≤ 2000 |
# MAGIC | Label parsing | strip evidence codes, notes and non-canonical isoforms; map to 10 compartments by regex; keep proteins with exactly one |
# MAGIC | Dedup | one row per identical sequence; drop sequences whose copies disagree |
# MAGIC | Rare classes | drop compartments with fewer than `min_class_count` proteins |

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

from pyspark.sql import functions as F

from protloc.cleaning import cleaning_stages, drop_rare_labels, to_silver

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "protloc")
dbutils.widgets.text("min_class_count", "500")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MIN_CLASS = int(dbutils.widgets.get("min_class_count"))

BRONZE = f"{CATALOG}.{SCHEMA}.bronze_uniprot"
SILVER = f"{CATALOG}.{SCHEMA}.silver_proteins"

bronze = spark.table(BRONZE)

# COMMAND ----------

# MAGIC %md ### Data-quality funnel

# COMMAND ----------

import pandas as pd

funnel = pd.DataFrame(
    [(name, df.count()) for name, df in cleaning_stages(bronze)],
    columns=["stage", "rows"],
)
funnel["kept_vs_prev_%"] = (100 * funnel["rows"] / funnel["rows"].shift(1)).round(1)
display(funnel)

# COMMAND ----------

silver = drop_rare_labels(to_silver(bronze), min_count=MIN_CLASS)
silver.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(SILVER)

silver = spark.table(SILVER)
print(f"silver rows: {silver.count():,}")
display(silver.groupBy("label").count().orderBy(F.desc("count")))

# COMMAND ----------

# MAGIC %md ### Spot-check the label parser

# COMMAND ----------

display(silver.select("accession", "organism", "label", "location_clean").sample(0.001, seed=1).limit(20))
