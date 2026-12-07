# MLlib Classification Experimentation

Data Processing with Spark

Amisha Chirote

## About

In this activity I built a classification model on the HIGGS dataset using Spark MLlib in Google Colab. I tuned the model, compared results, and checked Spark resource use with the Spark UI.

## Files

- `HIGGS_Spark_Project.ipynb` : full notebook (code and outputs)
- `HIGGS_MLlib_Report_Amisha_Chirote.docx` : written report with screenshots
- `run_log.txt` : log of my timing runs
- `spark-logs.zip` : Spark event logs from the run
- `screenshots/` : Spark UI and notebook screenshots

## Dataset

HIGGS dataset from the UCI repository (11,000,000 rows, 1 label and 28 numeric features).
It is not included here because the file is 2.7 GB.

Download link: https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz

## What I did

1. Downloaded HIGGS, read it with a fixed schema and saved it as Parquet (16 partitions).
2. Joined the 28 features with VectorAssembler and scaled them with StandardScaler.
3. Split the data 80/20 (8,799,200 train rows and 2,200,800 test rows).
4. Trained Logistic Regression as the baseline on the full training data.
5. Tuned it with a Pipeline and CrossValidator (3 folds, AUC).
6. Trained Gradient-Boosted Trees on a 10% sample for comparison.
7. Tested caching, repeated the runs and checked the Spark UI.

## Results

| Model | Accuracy | F1 | AUC | Fit time |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.6423 | 0.6378 | 0.6851 | 104 s |
| Logistic Regression (tuned) | almost same as baseline | almost same | almost same | - |
| Gradient-Boosted Trees (10% sample) | 0.7061 | 0.7060 | 0.7795 | 218 s |

- Tuning grid: regParam 0.0, 0.01, 0.1 and elasticNetParam 0.0, 0.5 (on a 5% sample).
- The best setting was regParam 0.0, so tuning did not improve the model.
- Gradient-Boosted Trees gave the best result, even with less data.

## Spark settings and performance

- Spark: `local[2]`, driver memory 5g, shuffle partitions 16, event logging on.
- Caching test: 0.59 s without cache, 34.72 s to build the cache, 0.47 s from the cache.
- Repeated Logistic Regression fits: 87.88 s, 83.10 s and 88.02 s (mean 86.33 s, std 2.29 s), so it was stable.

## How to run

1. Open `HIGGS_Spark_Project.ipynb` in Google Colab.
2. Use Runtime > Run all. The first run takes several minutes because of the download and the Parquet conversion.
3. The ngrok cell asks for a token and is only needed to open the Spark UI. You can skip it if you do not need the Spark UI.

## Notes

- Because of limited Colab memory, Gradient-Boosted Trees used a 10% sample and tuning used a 5% sample.
- Timings change from run to run, so small differences can be noise.
