# Heart Disease ML Pipeline

**Course project · Python · Spark MLlib · Kafka · Streamlit**

This project follows tabular data from ingestion to a comparison of a linear support vector classifier and a random forest. The dashboard reads the exported metrics, so you can inspect the results without starting Spark or Kafka.

## Explore the project

| Stage | What the code does |
| --- | --- |
| [Ingestion](kafka/etl_pipeline.py) | Tries to read the Kafka topic `heart_data` and falls back to the local CSV on a read exception. |
| [Preparation](kafka/etl_pipeline.py) | Drops rows containing nulls, checks for missing values and writes Parquet files. |
| [Training and evaluation](spark/spark_models.py) | Assembles features, splits rows using a fixed seed and evaluates LinearSVC and a 20-tree random forest. |
| [Dashboard](dashboard/dashboard_app.py) | Reads CSV exports to display model scores, feature importance and a simulated noise scenario. |

## Run the dashboard

From the repository root, in a Python environment, run

```sh
python3 -m pip install -r requirements.txt
python3 -m streamlit run dashboard/dashboard_app.py
```

The existing outputs include [clean-data scores](models/benchmark_results_clean.csv), [feature importance](models/feature_importance.csv) and [simulated noise scenarios](models/benchmark_results_noise.csv).

## Reading the results

- The saved validation rows have blank accuracy fields. Check split sizes and class counts before drawing conclusions from the test scores.
- The noise chart applies fixed score reductions for the 5%, 15% and 30% scenarios. Measuring robustness would require perturbing held-out examples and running inference again.
- The live prediction panel illustrates how the interface responds to two inputs. It calculates a simple score from age and cholesterol. It does not call the trained classifier and has no clinical use.

<details>
<summary><b>Developer notes for running the training scripts</b></summary>

The training flow requires PySpark and a compatible Java runtime in addition to the dashboard dependencies. The scripts expect a working copy at `~/heart_pipeline`. The Kafka path also requires a compatible Spark Kafka connector and a broker. Verify that the input includes a numeric `target` and feature columns before training, particularly if using Kafka, whose raw messages require decoding.

Run only in a scratch copy when experimenting. The scripts overwrite generated Parquet files, CSV exports and the saved model.

```sh
python3 kafka/etl_pipeline.py
python3 spark/spark_models.py
```

</details>

[More projects by Jana Mufti](https://github.com/jana12334d)
