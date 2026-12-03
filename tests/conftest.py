import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession

    s = (
        SparkSession.builder.master("local[2]")
        .appName("protloc-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.ansi.enabled", "true")  # match Databricks serverless default
        .getOrCreate()
    )
    yield s
    s.stop()


def seq(core: str, n: int = 60) -> str:
    """Repeat `core` to at least n residues."""
    return (core * (n // len(core) + 1))[:n]
