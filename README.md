# Bank Customer Churn Analysis

A Big Data Analysis project (NOVA IMS, 2026/27) that uses Apache Spark on Databricks to understand and predict customer churn in a retail bank, segment the customer base, analyse customer and transaction networks, and score newly arriving customers with Spark Structured Streaming.

## Project Overview

Losing a customer costs more than keeping one, and a retention offer only helps if it arrives before the customer leaves. This project builds an end-to-end analytical pipeline around one question: which customers are most likely to leave the bank, and what should the retention team do about it?

The work follows the full data-science workflow: data ingestion with quality control, cleaning and feature engineering, exploratory analysis, model training and selection, a held-out final evaluation, customer segmentation, graph analysis, and a streaming simulation that applies the saved models to new arrivals. The project is an academic prototype: it has not been deployed in a real banking environment, and every result below comes from the final executed notebooks.

## Datasets

Two CSV files, kept in `data/raw/`:

| File | Size | Contents |
| --- | --- | --- |
| `churn.csv` | 10,000 customers × 14 columns | Customer attributes — demographics, balance, number of products, activity, salary — and the binary label `Exited`. Around 20.4% of customers have left. |
| `bank_transactions.csv` | 1,000 transfers × 14 columns | One hour of transfers between 1,971 account IDs (`ACCxxxxx`), with amounts, types, status and a fraud flag. |

**Key limitation:** the two datasets cannot be directly linked. The transaction account IDs have no overlap with the 10,000 customer IDs, so the transaction data supports only standalone network analysis, never churn-linked insights. Both datasets are also single historical snapshots, so every pattern found is an association, not a cause.

## Project Structure

```text
spark-databricks-analytics/
├── data/
│   └── raw/                          # the two source CSV files
│       ├── churn.csv
│       └── bank_transactions.csv
├── notebooks/
│   ├── GX_00_setup.ipynb             # storage setup and raw data verification
│   ├── GX_01_ingestion.ipynb         # bronze layer and data quality checks
│   ├── GX_02_data_engineering.ipynb  # silver/gold layers, features, split, speed test
│   ├── GX_03_eda_sparksql.ipynb      # exploratory analysis (training customers only)
│   ├── GX_04_modelling.ipynb         # model training, tuning, selection, threshold
│   ├── GX_05_test.ipynb              # final evaluation on the held-out test set
│   ├── GX_06_segmentation.ipynb      # KMeans customer segments
│   ├── GX_07_graph_analysis.ipynb    # GraphFrames networks (runs outside Databricks)
│   └── GX_08_streaming.ipynb         # Structured Streaming scoring simulation
├── src/                              # shared code imported by every notebook
│   ├── config.py                     # single source of truth: paths, tables, seed, split
│   ├── schemas.py                    # raw CSV schemas
│   ├── ingest.py                     # raw files → bronze tables
│   ├── cleaning.py                   # bronze → silver cleaning rules
│   ├── features.py                   # gold features and customer groupings
│   ├── quality.py                    # reusable data quality checks
│   ├── ml.py                         # split, preprocessing, make_pipeline, churn_metrics
│   ├── segments.py                   # segment pipeline and KMeans helpers
│   ├── graph.py                      # LSH look-alike search and network inputs
│   └── utils.py                      # timer and synthetic data for the speed test
├── Project Handout.pdf
└── README.md
```

The feature bands, the train/validation/test split and the quality gates are defined once in `src/` and reused everywhere, so every phase works with exactly the same customers and features.

## Analytical Workflow

1. **GX_00 — Setup.** Creates the `workspace.churn` schema and the Unity Catalog volumes for raw data and saved models, and verifies the row counts of the two uploaded CSVs.
2. **GX_01 — Ingestion.** Loads both files into bronze Delta tables with ingestion metadata, and runs reusable data-quality checks (sizes, types, ranges, allowed values, rates) whose results are stored in the `quality_report` table.
3. **GX_02 — Data engineering.** Builds the silver tables (dropping identifiers and personal data, fixing types, parsing timestamps and coordinates), the gold feature table `gold_churn_features` with engineered columns (age and balance bands, engagement score, balance-to-salary ratio), and the fixed stratified split: 7,000 training, 1,499 validation and 1,501 test customers. It closes with a 100× scalability test (1,000,000 rows) and a partition-pruning demonstration.
4. **GX_03 — Exploratory analysis.** Spark SQL and the DataFrame API on the training customers only; chi-square tests, Cramér's V and correlations (MLlib) measure how strong each association is.
5. **GX_04 — Modelling.** Trains and compares logistic regression, Random Forest, Gradient-Boosted Trees and a multilayer perceptron, tuning GBT and MLP by grid search with cross-validation. AUC-PR is the headline metric, because with ~20% churn a model that predicts nobody leaves is already 79.6% accurate. The chosen model is the MLP with layers [16, 16, 2] (validation AUC-PR 0.674), and its operating threshold is frozen at 0.35, the best churn-F1 cut on validation. The fitted pipeline and its settings are saved to the models volume.
6. **GX_05 — Testing.** Opens the test set once, at the very end, and evaluates the frozen model without any new decisions. Test AUC-PR 0.679, precision 0.620, recall 0.592 at threshold 0.35 — essentially the validation numbers, so the model generalises.
7. **GX_06 — Segmentation.** KMeans (k = 5, ten seeds, k tried from 2 to 8) on age, balance, number of products and activity defines five business segments; the segment model and the per-customer `customer_segments` table are saved for the phases that follow.
8. **GX_07 — Graph analysis.** Outside Databricks. Part A links the 7,000 training customers by profile similarity (LSH) and examines islands, communities and leaver triangles; Part B applies the same tools to the transfer network.
9. **GX_08 — Streaming.** Simulates new customers arriving as small CSV files and scores them in micro-batches with a single Spark Structured Streaming query that reuses the saved churn and segmentation models, appending every customer exactly once to the `churn_alerts` Delta table and summarising the alerts for the retention team.

## Technologies Used

- **Apache Spark / PySpark** — distributed data processing, analysis and machine learning
- **Databricks** — notebooks, serverless compute and Delta Lake tables in **Unity Catalog** (bronze/silver/gold medallion layout)
- **Spark SQL** — exploratory queries and alert summaries
- **Spark MLlib** — preprocessing pipeline, four classifiers, chi-square tests, correlations, KMeans
- **GraphFrames** — connected components, label propagation, motif searches and triangle counts
- **Spark Structured Streaming** — file-source streaming with checkpoints, writing to a Delta table
- Python (pandas, matplotlib) for charts and local work; Git and GitHub for version control

## Setup and Execution

**Databricks notebooks (GX_00–GX_06, GX_08).** Any Databricks workspace with serverless compute (this project used Databricks Free Edition, Spark 4.2). The notebooks import the `src/` package from the repository root, so the repo must be cloned or uploaded with `notebooks/` alongside `src/` and `data/`. Spark ML needs a scratch volume for temporary files; the modelling and testing notebooks create it and set `SPARKML_TEMP_DFS_PATH` themselves.

**Data.** Upload `data/raw/churn.csv` and `data/raw/bank_transactions.csv` to the Unity Catalog volume `/Volumes/workspace/churn/raw`, which GX_00 creates. Ingestion fails loudly if the row counts differ from the expected 10,000 and 1,000.

**Execution order.** The notebooks build on each other and must run in sequence:

```text
GX_00 → GX_01 → GX_02 → GX_03 → GX_04 → GX_05 → GX_06 → GX_07 → GX_08
```

GX_07 needs only `data/raw` and `src/`, so it can run at any point after the code is pushed; GX_08 needs the models saved by GX_04 and GX_06.

**GX_07 — outside Databricks.** GraphFrames 0.12.3 is built for Spark 4.1, and its algorithms need a Spark plug-in that Databricks serverless compute does not allow. The notebook therefore runs locally or on Google Colab with `pyspark==4.1.2` and `graphframes-py==0.12.3` (Java 17 or newer; on Windows also `winutils.exe` and `HADOOP_HOME`). Its first cell sets up Colab automatically. It reads the same raw CSVs from `data/raw`, rebuilds the customers and the fixed split with the shared `src/` code, asserts that the results match the Databricks run, and writes no files.

## Key Findings

All numbers come from the final executed notebooks.

- **Who leaves.** Product count is the strongest characteristic (Cramér's V 0.387): churn runs at 7.5% for two-product customers, 27.7% for one, and 83–100% for three or four. Age is next (0.357), with churn rising from 7.8% at ages 18–30 to 57.0% at 51–60. Germany churns at 31.7%, roughly twice France (16.3%) and Spain (17.2%), and inactive customers over 50 leave at 86–88%.
- **The model.** On the 1,501 test customers, AUC-PR is 0.679 and AUC-ROC 0.858 against a 0.204 random-ranking floor, and every metric matches its validation value, so the model generalises rather than memorises. At the frozen threshold of 0.35 it flags 292 customers (about 19% of the book) and catches 181 of the 306 leavers (59%); the twenty riskiest customers all score above 0.99 and every one is a genuine leaver.
- **Segments.** Inactive savers and older customers are 36% of the book but 54% of leavers (28% and 37% churn), and nine in ten inactive older customers leave. The suggested actions: a reactivation offer tied to savings for inactive savers (Germany first), an alert when an older customer turns inactive, and low-cost digital outreach for the active segments.
- **Network.** Similar customers leave together: validation churn climbs from 5.4% when none of a customer's look-alikes left to 64.1% when at least half did. The network also flags 263 customers with unusual profiles (fewer than ten look-alikes), who churn at 56–74%, and 13 hot communities totalling 351 customers at around 68% churn. The transaction network — one hour, 1,971 mostly single-transfer accounts — is too sparse for conclusions: no hubs, no round trips; it demonstrates the method only.
- **Streaming.** Scoring through Structured Streaming reproduces the batch scores exactly (largest probability difference 0.00e+00), and the checkpoint guarantees that every arriving customer is scored exactly once.

## Limitations

- The two datasets share no key, so transaction behaviour cannot inform churn prediction; the transaction analysis is standalone.
- Both datasets are one-off snapshots: associations are not causes, and there is no time dimension against which to validate an offer.
- The 0.35 threshold maximises churn F1, not the bank's economics — no retention costs were available. At this threshold roughly two in five contacted customers would have stayed anyway, and 41% of leavers are missed.
- Gender is kept as a feature (removing it had no measurable effect on validation AUC-PR); per-group fairness metrics were not computed, so unequal treatment between groups cannot be ruled out.
- The segmentation and graph analyses use reproducibility devices fitted on 7,000 rows (single-partition layout, approximate LSH matching) that trade some scale and recall for determinism.
- The streaming phase is a simulation: customers arrive as CSV files in a folder, not a live event stream, and the query runs on demand rather than as an always-on production job.
- The prototype has not been deployed in a real banking environment.
