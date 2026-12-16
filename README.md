<p align="center">
  <img src="assets/hero.svg" alt="Clinical caseload SARIMA forecasting pipeline" width="100%">
</p>

<p align="center">
  <a href="https://github.com/DrCiroSmith/clinical-caseload-forecasting/actions/workflows/ci.yml"><img src="https://github.com/DrCiroSmith/clinical-caseload-forecasting/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white" alt="Docker Compose">
  <img src="https://img.shields.io/badge/MySQL-8.0-4479A1?logo=mysql&logoColor=white" alt="MySQL 8.0">
  <img src="https://img.shields.io/badge/statsmodels-SARIMA-darkgreen" alt="statsmodels SARIMA">
</p>

# Clinical Caseload Forecasting

I built this project to forecast weekly outpatient surgical volume with seasonal ARIMA models, inside a reproducible Docker Compose environment (Jupyter with Python 3.12, plus a MySQL 8.0 service). It generates 156 weeks of synthetic encounter data, tests stationarity, decomposes seasonality, and benchmarks a SARIMA model against three simple baselines on a 20 week holdout. All data in this repository is synthetic. There are no patient records.

<p align="center">
  <img src="assets/sarima_walk_forward.gif" alt="Walk-forward validation animation" width="100%">
</p>

## Why it matters

Weekly procedure volume in an outpatient surgery setting moves with seasons, holidays and slow growth. Planning staff, rooms and supplies needs a forecast with honest uncertainty, not a single number. This repository shows the full loop I use for that: generate or load the series, check its statistical properties, fit candidate models, and compare them on data the models never saw.

## What it does

1. **Synthetic data generation** (`scripts/generate_synthetic_clinical_data.py`): weekly counts for surgical procedures, routine procedures, preventive visits and emergency triage, with annual seasonality, a 2% yearly growth drift, holiday dips and Gaussian noise. Seeded, so every run is reproducible.
2. **Statistical benchmark** (`scripts/run_sarima_benchmark.py`): builds a 156 week series, runs the Augmented Dickey Fuller test, fits SARIMA(1,1,1)(1,0,0)[12] with statsmodels, and scores it against naive persistence, a 4 week moving average and a linear trend using RMSE, MAE and MAPE.
3. **Diagnostics and figures**: additive decomposition with a 52 week period, residual ACF, a 4 panel diagnostic figure, a walk forward animation and a machine readable report in `reports/sarima_benchmark_summary.json`.
4. **Containerized workspace** (`docker-compose.yml`): a Jupyter container with pandas, statsmodels, scikit learn, openpyxl and the MySQL connector, next to a MySQL 8.0 container for storing cleaned weekly tables.
5. **CI** (`.github/workflows/ci.yml`): GitHub Actions runs the benchmark and the test suite on every push and pull request.

## Architecture

```
synthetic generator (seeded)
        |
        v
weekly series (CSV in data/, ignored by git)
        |
        v
ADF test + 52 week decomposition
        |
        v
SARIMA vs baselines on a 20 week holdout
        |
        v
reports/*.json + assets/*.png, *.gif, *.svg

Docker Compose: jupyter (Python 3.12) <-> mysql (8.0)
Jupyter is published on 127.0.0.1:8888 only. MySQL is not published to the host.
```

## Results (20 week holdout)

<p align="center">
  <img src="assets/seasonal_decomposition_and_eval.png" alt="Decomposition and model comparison" width="100%">
</p>

| Model | Specification | RMSE | MAE | MAPE |
| :--- | :--- | :---: | :---: | :---: |
| Naive persistence | last observed value | 9.44 | 8.60 | 23.1% |
| Moving average | mean of last 4 weeks | 6.41 | 5.25 | 14.4% |
| Linear trend | first order fit | 10.10 | 9.32 | 24.9% |
| SARIMA | (1,1,1)(1,0,0)[12] | pending | pending | pending |

ADF statistic on the 136 training weeks: -3.195 (11 lags chosen by AIC), below the 5% critical value of about -2.89, so the series is stationary at the 5% level.

The baseline errors and the ADF statistic above were recomputed from the current code. The SARIMA row is filled in by the next run of `scripts/run_sarima_benchmark.py`, which also writes `reports/sarima_benchmark_summary.json` and the figures.

**How to read the comparison.** The seasonal term in the current SARIMA uses a 12 week period, while the data has a 52 week annual cycle, so the model is not set up to capture the yearly pattern. The 4 week moving average is a strong baseline on this holdout, and I report whichever model actually wins rather than tune the holdout until SARIMA does.

## Known limitations and next steps

- Model a 52 week season properly (seasonal period 52 or Fourier terms as exogenous regressors) and re-run the comparison.
- Add a loader that writes the weekly tables into MySQL with a defined schema. Today the MySQL service is provisioned, but loading data into it is a manual notebook step.
- Use rolling origin evaluation over several holdout windows instead of a single split.

## Run it

Requirements: Docker with Compose, and Python 3.10 or newer for the scripts.

```bash
git clone https://github.com/DrCiroSmith/clinical-caseload-forecasting.git
cd clinical-caseload-forecasting
cp .env.example .env            # then set your own passwords

pip install pytest statsmodels pandas numpy scipy matplotlib imageio pillow
python3 scripts/run_sarima_benchmark.py   # data, report and figures
pytest tests/ -v

docker compose up -d            # Jupyter at http://localhost:8888
```

More detail, including how to load your own spreadsheets and connect to MySQL from a notebook, is in [docs/USAGE.md](docs/USAGE.md).

## Tests

`tests/test_pipeline.py` checks the generator's schema, that the counts add up, that a fixed seed gives identical output, a CSV round trip, the Compose file, and the structure of the benchmark report.

## Repository layout

```
.github/workflows/ci.yml     CI: benchmark + tests
assets/                      figures written by the benchmark script
docker/Dockerfile            Jupyter image with the analysis libraries
docs/USAGE.md                step by step usage guide
notebooks/                   mounted into Jupyter
reports/                     benchmark metrics (JSON)
scripts/                     data generator and benchmark
tests/                       pytest suite
docker-compose.yml           jupyter + mysql services
.env.example                 configuration template
```

## Data privacy

- Everything here is synthetic. The generator never reads real records.
- `.gitignore` excludes `.env`, `data/`, spreadsheets, CSV files and the MySQL volume, so local data does not get committed by mistake.
- Jupyter is bound to localhost and MySQL has no published port.

## Author

Roi Castrellon, healthcare data engineering  
GitHub: [@DrCiroSmith](https://github.com/DrCiroSmith)

License: MIT
