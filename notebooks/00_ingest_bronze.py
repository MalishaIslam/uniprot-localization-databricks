# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Ingest UniProt Swiss-Prot → bronze
# MAGIC
# MAGIC Downloads reviewed **eukaryotic** Swiss-Prot entries from the UniProt REST API
# MAGIC (accession, name, organism, length, sequence, subcellular-location comment) into a
# MAGIC Unity Catalog volume, then loads the raw TSV as-is into a Delta **bronze** table.
# MAGIC
# MAGIC If outbound access to `rest.uniprot.org` is blocked in your workspace (Free Edition
# MAGIC only allows a list of trusted domains), the cell prints how to upload the file by hand.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "protloc")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")

RAW_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/raw"
RAW_FILE = f"{RAW_DIR}/uniprot_sprot_eukaryota.tsv.gz"
BRONZE = f"{CATALOG}.{SCHEMA}.bronze_uniprot"

# Reviewed (Swiss-Prot), Eukaryota (taxonomy 2759)
UNIPROT_URL = (
    "https://rest.uniprot.org/uniprotkb/stream"
    "?compressed=true&format=tsv"
    "&fields=accession,id,organism_name,length,sequence,cc_subcellular_location"
    "&query=%28reviewed%3Atrue%29%20AND%20%28taxonomy_id%3A2759%29"
)

# COMMAND ----------

import gzip
import os
import shutil

import requests


def unwrap_double_gzip(path: str) -> None:
    """If the .gz contains another .gz (HTTP transfer compression saved on top of
    UniProt's own gzip), remove the outer layer in place."""
    with gzip.open(path, "rb") as f:
        inner_is_gzip = f.read(2) == b"\x1f\x8b"
    if inner_is_gzip:
        tmp = "/tmp/inner.tsv.gz"
        with gzip.open(path, "rb") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        shutil.copy(tmp, path)
        print("Removed an extra gzip layer")


if os.path.exists(RAW_FILE):
    print(f"Already downloaded: {RAW_FILE} ({os.path.getsize(RAW_FILE) / 1e6:.1f} MB)")
else:
    try:
        tmp = "/tmp/uniprot.tsv.gz"
        with requests.get(UNIPROT_URL, stream=True, timeout=600) as r:
            r.raise_for_status()
            r.raw.decode_content = True  # undo transfer compression, keep the .gz file itself
            with open(tmp, "wb") as f:
                shutil.copyfileobj(r.raw, f, length=1 << 20)
        shutil.copy(tmp, RAW_FILE)
        print(f"Downloaded {os.path.getsize(RAW_FILE) / 1e6:.1f} MB -> {RAW_FILE}")
    except Exception as e:  # noqa: BLE001
        print(f"Automatic download failed: {e!r}\n")
        print("Manual fallback (2 minutes):")
        print(f"  1. Open this URL in your browser; it downloads a .tsv.gz file:\n     {UNIPROT_URL}")
        print(f"  2. Catalog Explorer > {CATALOG} > {SCHEMA} > Volumes > raw > Upload to this volume")
        print(f"  3. Rename it to {os.path.basename(RAW_FILE)} (or upload with that name) and rerun.")
        raise

# Sanity check before Spark touches it (also repairs a file saved by an older version of this cell)
unwrap_double_gzip(RAW_FILE)
with gzip.open(RAW_FILE, "rt") as f:
    header = f.readline().rstrip("\n")
print("header:", header.split("\t"))
assert header.startswith("Entry\t"), "File is not a UniProt TSV; delete it from the volume and rerun"

# COMMAND ----------

from pyspark.sql import functions as F

from_tsv = (
    spark.read.option("sep", "\t")
    .option("header", True)
    .option("quote", "")  # UniProt TSV is unquoted; free text may contain '"'
    .csv(RAW_FILE)
)

# Bronze = raw values, untouched; only headers are renamed (Delta rejects spaces in names)
bronze = from_tsv.select(
    *[F.col(f"`{c}`").alias(c.lower().replace(" ", "_").replace("[", "").replace("]", ""))
      for c in from_tsv.columns],
    F.col("_metadata.file_path").alias("_source_file"),
    F.current_timestamp().alias("_ingested_at"),
)

bronze.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(BRONZE)

display(spark.sql(f"SELECT COUNT(*) AS rows FROM {BRONZE}"))
display(spark.table(BRONZE).limit(5))
