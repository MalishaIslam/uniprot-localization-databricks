# Protein subcellular location from sequence · PySpark on Databricks

![tests](https://github.com/Malisha Islam Tapotee/uniprot-localization-databricks/actions/workflows/tests.yml/badge.svg)

An end-to-end data pipeline on **Databricks** (Unity Catalog, Delta Lake, MLflow) that takes
the ~200k reviewed eukaryotic proteins in **UniProt Swiss-Prot**, cleans them with
**PySpark**, engineers biologically motivated sequence features, and trains a
**Spark ML** classifier that predicts where in the cell a protein lives
(nucleus, mitochondrion, secreted, …) from its amino-acid sequence alone.

```mermaid
flowchart LR
    A[UniProt REST API<br/>Swiss-Prot, Eukaryota] -->|00_ingest| B[(bronze_uniprot<br/>raw TSV in Delta)]
    B -->|01_clean<br/>sequence QC, label parsing, dedup| C[(silver_proteins)]
    C -->|02_features<br/>53 Spark SQL features| D[(gold_features)]
    D -->|03_train<br/>Spark ML + MLflow| E[LogReg / Random Forest<br/>metrics, confusion matrix]
```

## What's in it

| Stage | Notebook | What happens |
|---|---|---|
| Bronze | `00_ingest_bronze` | Streams Swiss-Prot (accession, organism, sequence, location comment) into a UC volume; loads it unchanged into Delta with source-file and ingest-time columns. |
| Silver | `01_clean_silver` | Keeps only the 20 standard amino acids and lengths 50–2000; parses UniProt's free-text location comment (evidence codes, notes, isoforms) into 10 compartments with regex; keeps single-location proteins; deduplicates identical sequences and drops ones with conflicting labels. Prints a data-quality funnel. |
| Gold | `02_features_gold` | 53 features from native Spark SQL expressions (no Python UDFs): global and N-terminal amino-acid composition, Kyte-Doolittle hydropathy, charge, PTS1 / KDEL C-terminal motifs, and a sliding-window (19-residue Kyte-Doolittle) transmembrane-helix count. Deterministic hash-based train/test split. |
| Model | `03_train_mlflow` | Class-weighted multinomial logistic regression and random forest in Spark ML; logs params, accuracy / macro-F1 / balanced accuracy, per-class scores and the confusion matrix to MLflow; saves the best pipeline. |

All transformation logic lives in `src/protloc/` and is unit-tested with local Spark
(`tests/`, run in GitHub Actions); the notebooks only handle I/O and display.

### Why these features

Cells route proteins using short signals, mostly at the ends of the sequence:

- **Secreted / ER / lysosomal** proteins start with a hydrophobic signal peptide → `nterm_gravy`.
- **Mitochondrial** proteins start with a positively charged, Ser/Thr-rich transit peptide → `nterm_basic`, `nterm_net_charge`, `nterm_hydroxyl`.
- **Chloroplast** transit peptides are Ser/Thr-rich → `nterm_S`, `nterm_T`.
- **Peroxisomal** proteins often end in `SKL`-like PTS1 → `pts1`; **ER-resident** ones in `KDEL` → `er_retention`.
- **Membrane** proteins contain ~20-residue hydrophobic helices → `tm_segments`, `max_hydro_window`.

## Run it on Databricks (Free Edition works)

1. Sign up for [Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition).
2. **Workspace → Create → Git folder**, paste this repo's URL.
3. Open `notebooks/00_ingest_bronze` and attach **Serverless** compute. Run the notebooks in order: `00 → 01 → 02 → 03`.
   Defaults write to `workspace.protloc.*`; change the `catalog` / `schema` widgets if needed.
4. If `00` can't reach `rest.uniprot.org` (Free Edition only allows some outbound domains), it
   prints the download URL: open it in a browser, then upload the `.tsv.gz` to the `raw` volume
   in Catalog Explorer and rerun the notebook.
5. If `03` fails on a `pyspark.ml` estimator (older serverless environment), set the notebook's
   *Environment* version to the latest, or switch the `engine` widget to `sklearn`.
6. Results appear in **Experiments → protloc-subcellular-location**.

## Run it locally

```bash
pip install -r requirements-dev.txt          # needs Java 17+
pytest -q                                    # unit tests

# end-to-end on the real file (download the URL printed by notebook 00), or on synthetic data:
python scripts/make_synthetic_uniprot.py data/synthetic.tsv.gz
python scripts/run_local.py data/synthetic.tsv.gz --engine spark
```

The synthetic file mimics UniProt's TSV format and location text, so it exercises every
cleaning rule, but **its metrics mean nothing biologically**; it exists only as a smoke test.

## Results

UniProt Swiss-Prot, reviewed Eukaryota (downloaded December 2026): 201,181 entries in,
**110,621 proteins** in 10 compartments after cleaning, **21,944** in the held-out test set (20 %).
Trained on Databricks Free Edition serverless compute with Spark ML.

| Model | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| Always predict "nucleus" (majority class) | 0.214 | 0.035 | 0.100 |
| Logistic regression, class-weighted | 0.553 | 0.450 | 0.492 |
| **Random forest, class-weighted** | **0.710** | **0.654** | **0.648** |

Macro-F1 is the headline metric because classes are imbalanced (23,586 nuclear vs 763 peroxisomal
proteins) and it weights every compartment equally. The random forest beats logistic regression by
0.20 macro-F1: location depends on feature *combinations* (a hydrophobic N-terminus means
"secreted" without membrane helices but "membrane" with them), which a linear model cannot express.

![Random forest confusion matrix](docs/images/confusion_matrix_rf.png)

Most errors are between compartments that biology makes similar: cytoplasm ↔ nucleus (both soluble,
no targeting signal, many proteins shuttle), mitochondrion ↔ plastid (similar N-terminal transit
peptides) and ER ↔ Golgi (neighbours in the secretory pathway).

### Data-quality funnel (notebook 01)

| Stage | Proteins | Kept vs previous |
|---|---|---|
| Bronze: all reviewed eukaryotic entries | 201,181 | |
| Has a subcellular-location comment | 167,089 | 83.1 % |
| Only standard amino acids, length 50–2000 | 156,404 | 93.6 % |
| Exactly one compartment | 115,364 | 73.8 % |
| Unique sequence, consistent label | 110,621 | 95.9 % |

### The features capture real biology (notebook 02)

![Mean feature value per compartment](docs/images/feature_biology.png)

Membrane proteins average 4.84 predicted transmembrane segments vs 0.18 for nuclear proteins;
secreted proteins have the most hydrophobic N-terminus (signal peptide) yet 0.06 TM segments,
because the first 35 residues are excluded from the TM count; 34.5 % of peroxisomal proteins end in
a PTS1 motif vs ≤ 0.4 % in every other compartment.

### Experiment tracking (notebook 03)

![MLflow runs](docs/images/mlflow_runs.png)

## Limitations

- **Random split, not homology-aware.** Similar proteins (orthologues) can land in both train and test,
  which inflates scores. The fix is to cluster sequences (e.g. MMseqs2 at 30 % identity) and split by cluster.
- **Single-label only.** Proteins in more than one compartment are dropped, but many real proteins move.
- **Hand-made features.** Protein language model embeddings (ESM-2) beat composition features by a wide
  margin. This project is about the data pipeline, not about competing with DeepLoc.

## Repo layout

```
notebooks/          Databricks notebooks (source format), run in order 00 → 03
src/protloc/        cleaning.py · features.py · modeling.py
tests/              pytest + local Spark
scripts/            run_local.py · make_synthetic_uniprot.py
```

Data: [UniProt](https://www.uniprot.org) (CC BY 4.0).
