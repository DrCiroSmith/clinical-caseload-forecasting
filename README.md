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
2. **Statistical benchmark** (`scripts/run_sarima_benchmark.py`): builds a 156 week series, runs the Augmented Dickey Fuller test, fits three seasonal models with statsmodels (SARIMA(0,1,1)(0,1,1)[52], a regression with ARIMA errors on 52 week Fourier terms plus a holiday flag, and the original SARIMA(1,1,1)(1,0,0)[12]), and scores them against naive persistence, a 4 week moving average and a linear trend using RMSE, MAE and MAPE.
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
seasonal models vs baselines on a 20 week holdout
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
| SARIMA, 12 week season | (1,1,1)(1,0,0)[12], AIC 738.3, BIC 749.5 | 7.56 | 6.50 | 17.7% |
| SARIMAX, 52 week Fourier | 3 Fourier pairs + holiday flag, ARMA(1,1) errors, constant and trend, AIC 726.0, BIC 761.0 | 3.10 | 2.50 | 6.8% |
| **SARIMA, 52 week season** | **(0,1,1)(0,1,1)[52], AIC 486.7, BIC 494.0** | **2.60** | **2.10** | **5.5%** |

ADF statistic on the 136 training weeks: -3.195 (p = 0.020), so the series is stationary at the 5% level.

All numbers above come from `scripts/run_sarima_benchmark.py` and are written to `reports/sarima_benchmark_summary.json` on every run.

**How I read these results.** The first version of this benchmark used a 12 week seasonal period on data with a 52 week annual cycle, and the 4 week moving average beat it. Refitting with a yearly season changes the result: SARIMA(0,1,1)(0,1,1)[52] has the lowest holdout error (RMSE 2.60 against 6.41 for the moving average), and the 52 week Fourier model is second (RMSE 3.10). Every reported model converged (the report records this per model), and the optimizer runs up to 1,000 iterations so the result does not depend on an early stop.

Caveats I want a reviewer to see:

- The Fourier model was chosen by training AIC across 24 candidates (1 to 4 Fourier pairs, with or without the holiday flag, three ARMA orders), never by holdout error. Repeat runs on GitHub Actions agree to within 0.01 RMSE.
- The holiday flag marks mid December to mid January, which is close to how the synthetic generator builds its holiday dip. On real data that flag would need to come from a real calendar, and the gain may be smaller.
- With 136 training weeks, the [52] model has under three full seasons. statsmodels warns that it has too few observations to estimate seasonal starting parameters, so treat its fit as fragile.
- AIC is not comparable across these rows, because seasonal differencing changes the sample the likelihood is computed on. Compare them on the holdout columns only.
- This is one 20 week split on synthetic data. It shows the pipeline works, not that the model would win on a real clinic's volume.

## Known limitations and next steps

- Add a loader that writes the weekly tables into MySQL with a defined schema. Today the MySQL service is provisioned, but loading data into it is a manual notebook step.
- Use rolling origin evaluation over several holdout windows instead of a single split, so the [52] result is tested on more than one window.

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
