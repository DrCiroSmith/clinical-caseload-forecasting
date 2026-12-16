#!/usr/bin/env python3
"""
Clinical Time-Series Benchmarking & Diagnostic Asset Generator.
Executes Augmented Dickey-Fuller stationarity tests, seasonal decomposition,
trains SARIMA vs Naive / Moving Average / Linear baselines on 36 months of synthetic surgical volume,
evaluates metrics (RMSE, MAE, MAPE, AIC), and produces publication-quality visual assets.
"""
import json
import math
import os
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.statespace.sarimax import SARIMAX

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
REPORTS_DIR = REPO_ROOT / "reports"
DATA_DIR = REPO_ROOT / "data"

for d in [ASSETS_DIR, REPORTS_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. SYNTHETIC 36-MONTH DATASET GENERATION
# ---------------------------------------------------------------------------
def generate_36m_clinical_data(num_weeks=156, seed=42):
    np.random.seed(seed)
    dates = pd.date_range(start="2023-01-01", periods=num_weeks, freq="W-MON")
    
    # 36 months of synthetic weekly surgical caseload
    # Components: baseline (45) + yearly seasonality (sinusoid) + mild 3% annual growth drift + holiday dips + noise
    t = np.arange(num_weeks)
    seasonality = 9.5 * np.sin(2 * np.pi * t / 52.0)
    drift = 1.0 + (0.03 * (t / 52.0))
    
    # Holiday dips around weeks 51-52 of each year
    holidays = np.isin(t % 52, [50, 51, 0, 1])
    holiday_penalty = np.where(holidays, -12.0, 0.0)
    
    noise = np.random.normal(0, 3.2, num_weeks)
    y = np.maximum(8.0, (45.0 + seasonality + holiday_penalty) * drift + noise)
    
    df = pd.DataFrame({
        "encounter_week": dates,
        "surgical_procedures": np.round(y).astype(int),
        "routine_procedures": np.round(y * 2.3 + np.random.normal(0, 5, num_weeks)).astype(int),
        "emergency_triage": np.round(y * 0.45 + np.random.normal(0, 2, num_weeks)).astype(int),
    })
    csv_path = DATA_DIR / "clinical_longitudinal_36m.csv"
    df.to_csv(csv_path, index=False)
    return df


# ---------------------------------------------------------------------------
# 1b. YEARLY SEASONALITY FEATURES (52 week period)
# ---------------------------------------------------------------------------
def holiday_flag(dates):
    """Calendar flag for weeks starting Dec 15 through Jan 14 (year end holidays)."""
    dates = pd.DatetimeIndex(dates)
    md = dates.month * 100 + dates.day
    return ((md >= 1215) | (md <= 114)).astype(float)


def fourier_terms(t, period=52.0, k_terms=2):
    cols = []
    for k in range(1, k_terms + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)


def build_exog(t, dates, k_terms, holiday):
    x = fourier_terms(np.asarray(t, dtype=float), 52.0, k_terms)
    if holiday:
        x = np.column_stack([x, holiday_flag(dates)])
    return x


# Candidate specs. The winner is chosen by AIC on the training weeks only,
# never by holdout error, so the holdout stays a fair test.
FOURIER_GRID = [
    (k, hol, order)
    for k in (1, 2, 3, 4)
    for hol in (False, True)
    for order in ((1, 0, 0), (1, 0, 1), (2, 0, 0))
]


def fit_fourier_model(y, t, dates, k_terms, holiday, order):
    model = SARIMAX(y, exog=build_exog(t, dates, k_terms, holiday), order=order, trend="ct")
    return model.fit(disp=False, maxiter=1000)


def select_fourier_spec(y, t, dates):
    best = None
    for k_terms, holiday, order in FOURIER_GRID:
        try:
            res = fit_fourier_model(y, t, dates, k_terms, holiday, order)
        except Exception as exc:  # keep going if one candidate fails to converge
            print(f"skip K={k_terms} holiday={holiday} order={order}: {exc}")
            continue
        if best is None or res.aic < best[0]:
            best = (res.aic, k_terms, holiday, order, res)
    return best


# ---------------------------------------------------------------------------
# 2. RUN STATISTICAL BENCHMARKS
# ---------------------------------------------------------------------------
def run_statistical_benchmark(df):
    series = df["surgical_procedures"].values.astype(float)
    n = len(series)
    train_n = n - 20
    train = series[:train_n]
    test = series[train_n:]
    
    # ADF Stationarity Test
    adf_result = adfuller(train)
    adf_stat, p_val = adf_result[0], adf_result[1]
    is_stationary = p_val < 0.05

    # Models Evaluation on 20-week holdout test
    # 1. Naive Persistence (y_hat = train[-1])
    naive_preds = np.full(20, train[-1])
    
    # 2. 4-Week Moving Average
    ma_val = np.mean(train[-4:])
    ma_preds = np.full(20, ma_val)
    
    # 3. Linear Regression Drift
    x_train = np.arange(train_n)
    poly = np.polyfit(x_train, train, 1)
    x_test = np.arange(train_n, n)
    linear_preds = np.polyval(poly, x_test)
    
    # 4. SARIMA Model: SARIMA(1,1,1)(1,0,0,12) for fast stable convergence
    sarima = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 0, 12),
                     enforce_stationarity=False, enforce_invertibility=False)
    sarima_fit = sarima.fit(disp=False, maxiter=1000)
    sarima_forecast_res = sarima_fit.get_forecast(steps=20)
    sarima_preds = sarima_forecast_res.predicted_mean
    sarima_ci = sarima_forecast_res.conf_int(alpha=0.05)

    # 5. Seasonal SARIMA at the true yearly period: (0,1,1)(0,1,1)[52]
    dates = pd.DatetimeIndex(df["encounter_week"])
    t_all = np.arange(n)
    airline = None
    try:
        airline_fit = SARIMAX(train, order=(0, 1, 1), seasonal_order=(0, 1, 1, 52)).fit(disp=False, maxiter=1000)
        airline = {
            "preds": np.asarray(airline_fit.get_forecast(steps=20).predicted_mean),
            "aic": float(airline_fit.aic), "bic": float(airline_fit.bic),
            "converged": bool(airline_fit.mle_retvals.get("converged", False)),
        }
    except Exception as exc:
        print(f"SARIMA(0,1,1)(0,1,1)[52] failed: {exc}")

    # 6. Regression with ARIMA errors: 52 week Fourier terms (+ optional holiday flag)
    _, k_best, hol_best, order_best, fourier_fit = select_fourier_spec(train, t_all[:train_n], dates[:train_n])
    fourier_fc = fourier_fit.get_forecast(
        steps=20, exog=build_exog(t_all[train_n:], dates[train_n:], k_best, hol_best))
    fourier_preds = np.asarray(fourier_fc.predicted_mean)
    fourier_ci = np.asarray(fourier_fc.conf_int(alpha=0.05))
    fourier_spec = {"fourier_pairs": k_best, "holiday_flag": bool(hol_best),
                    "arima_order": list(order_best), "trend": "constant + linear"}

    def calc_metrics(actual, pred):
        rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
        mae = float(np.mean(np.abs(actual - pred)))
        mape = float(np.mean(np.abs((actual - pred) / actual)) * 100.0)
        return {"rmse": round(rmse, 2), "mae": round(mae, 2), "mape_pct": round(mape, 2)}

    metrics = {
        "dataset": {
            "total_weeks": int(n),
            "months": 36,
            "train_weeks": int(train_n),
            "test_weeks": 20,
            "mean_weekly_caseload": round(float(np.mean(series)), 1),
            "std_weekly_caseload": round(float(np.std(series)), 1)
        },
        "stationarity_adf": {
            "adf_statistic": round(float(adf_stat), 4),
            "p_value": float(f"{p_val:.4e}"),
            "is_stationary": bool(is_stationary),
            "critical_values": {k: round(float(v), 2) for k, v in adf_result[4].items()}
        },
        "model_comparison": {
            "naive_persistence": calc_metrics(test, naive_preds),
            "moving_average_4w": calc_metrics(test, ma_preds),
            "linear_drift": calc_metrics(test, linear_preds),
            "sarima_1_1_1_12": {
                **calc_metrics(test, sarima_preds),
                "aic": round(float(sarima_fit.aic), 2),
                "bic": round(float(sarima_fit.bic), 2),
                "converged": bool(sarima_fit.mle_retvals.get("converged", False))
            },
            "sarimax_fourier_52": {
                **calc_metrics(test, fourier_preds),
                "aic": round(float(fourier_fit.aic), 2),
                "bic": round(float(fourier_fit.bic), 2),
                "spec": fourier_spec,
                "converged": bool(fourier_fit.mle_retvals.get("converged", False)),
                "selected_by": "lowest training AIC over %d candidates" % len(FOURIER_GRID)
            }
        }
    }
    if airline is not None:
        metrics["model_comparison"]["sarima_0_1_1_x_0_1_1_52"] = {
            **calc_metrics(test, airline["preds"]),
            "aic": round(airline["aic"], 2), "bic": round(airline["bic"], 2),
            "converged": airline["converged"]
        }
    ranked = sorted(metrics["model_comparison"].items(), key=lambda kv: kv[1]["rmse"])
    metrics["lowest_holdout_rmse"] = ranked[0][0]

    report_path = REPORTS_DIR / "sarima_benchmark_summary.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"✅ Generated benchmark report: {report_path}")
    return metrics, train, test, fourier_preds, fourier_ci, fourier_spec


# ---------------------------------------------------------------------------
# 3. VISUAL ASSET: HERO.SVG (1200 x 280)
# ---------------------------------------------------------------------------
def create_hero_svg(metrics):
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 280" width="1200" height="280">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0B1120"/>
      <stop offset="50%" stop-color="#0F172A"/>
      <stop offset="100%" stop-color="#020617"/>
    </linearGradient>
    <linearGradient id="cyanTeal" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#06B6D4"/>
      <stop offset="100%" stop-color="#14B8A6"/>
    </linearGradient>
    <linearGradient id="cardGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1E293B"/>
      <stop offset="100%" stop-color="#0F172A"/>
    </linearGradient>
  </defs>

  <rect width="1200" height="280" fill="url(#bg)"/>
  
  <g stroke="rgba(255,255,255,0.03)" stroke-width="1">
    <line x1="0" y1="70" x2="1200" y2="70"/>
    <line x1="0" y1="140" x2="1200" y2="140"/>
    <line x1="0" y1="210" x2="1200" y2="210"/>
    <line x1="300" y1="0" x2="300" y2="280"/>
    <line x1="600" y1="0" x2="600" y2="280"/>
    <line x1="900" y1="0" x2="900" y2="280"/>
  </g>

  <!-- Top Pill -->
  <g transform="translate(60, 36)">
    <rect width="360" height="26" rx="13" fill="rgba(6,182,212,0.12)" stroke="#06B6D4" stroke-width="1"/>
    <circle cx="16" cy="13" r="4" fill="#10B981"/>
    <text x="30" y="17" fill="#38BDF8" font-family="-apple-system, sans-serif" font-size="11" font-weight="700" letter-spacing="1.2">CONTAINERIZED HEALTHCARE DATA ENGINEERING</text>
  </g>

  <!-- Title -->
  <text x="60" y="104" fill="#F8FAFC" font-family="-apple-system, sans-serif" font-size="33" font-weight="800" letter-spacing="-0.5">
    Clinical Caseload <tspan fill="url(#cyanTeal)">SARIMA Forecasting Pipeline</tspan>
  </text>
  <text x="60" y="132" fill="#94A3B8" font-family="-apple-system, sans-serif" font-size="14" font-weight="400">
    Reproducible Multi-Container Setup | Python 3.12 | MySQL 8.0 | Docker Compose | statsmodels
  </text>

  <!-- Flow Pills -->
  <g transform="translate(60, 160)">
    <rect x="0" y="0" width="220" height="52" rx="8" fill="url(#cardGrad)" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
    <text x="16" y="22" fill="#64748B" font-family="monospace" font-size="10" font-weight="700">PIPELINE 01</text>
    <text x="16" y="40" fill="#E2E8F0" font-family="-apple-system, sans-serif" font-size="13" font-weight="600">Synthetic Data Generation</text>

    <path d="M 232 26 L 246 26 M 241 21 L 246 26 L 241 31" stroke="#06B6D4" stroke-width="1.8" fill="none"/>

    <rect x="258" y="0" width="220" height="52" rx="8" fill="url(#cardGrad)" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
    <text x="274" y="22" fill="#14B8A6" font-family="monospace" font-size="10" font-weight="700">PIPELINE 02</text>
    <text x="274" y="40" fill="#E2E8F0" font-family="-apple-system, sans-serif" font-size="13" font-weight="600">MySQL 8.0 Service (Compose)</text>

    <path d="M 490 26 L 504 26 M 499 21 L 504 26 L 499 31" stroke="#06B6D4" stroke-width="1.8" fill="none"/>

    <rect x="516" y="0" width="230" height="52" rx="8" fill="url(#cardGrad)" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
    <text x="532" y="22" fill="#38BDF8" font-family="monospace" font-size="10" font-weight="700">PIPELINE 03</text>
    <text x="532" y="40" fill="#E2E8F0" font-family="-apple-system, sans-serif" font-size="13" font-weight="600">SARIMA Time-Series</text>

    <path d="M 758 26 L 772 26 M 767 21 L 772 26 L 767 31" stroke="#06B6D4" stroke-width="1.8" fill="none"/>

    <rect x="784" y="0" width="230" height="52" rx="8" fill="url(#cardGrad)" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
    <text x="800" y="22" fill="#10B981" font-family="monospace" font-size="10" font-weight="700">PIPELINE 04</text>
    <text x="800" y="40" fill="#E2E8F0" font-family="-apple-system, sans-serif" font-size="13" font-weight="600">95% Forecast Intervals</text>
  </g>

  <!-- Bottom Badges -->
  <g transform="translate(60, 236)">
    <rect x="0" y="0" width="100" height="24" rx="4" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.1)"/>
    <text x="50" y="16" fill="#94A3B8" font-family="-apple-system, sans-serif" font-size="11" font-weight="500" text-anchor="middle">Docker Compose</text>

    <rect x="110" y="0" width="100" height="24" rx="4" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.1)"/>
    <text x="160" y="16" fill="#94A3B8" font-family="-apple-system, sans-serif" font-size="11" font-weight="500" text-anchor="middle">Python 3.12</text>

    <rect x="220" y="0" width="100" height="24" rx="4" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.1)"/>
    <text x="270" y="16" fill="#94A3B8" font-family="-apple-system, sans-serif" font-size="11" font-weight="500" text-anchor="middle">MySQL 8.0</text>

    <rect x="330" y="0" width="100" height="24" rx="4" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.1)"/>
    <text x="380" y="16" fill="#94A3B8" font-family="-apple-system, sans-serif" font-size="11" font-weight="500" text-anchor="middle">statsmodels</text>

    <rect x="440" y="0" width="170" height="24" rx="4" fill="rgba(16,185,129,0.1)" stroke="#10B981"/>
    <text x="525" y="16" fill="#34D399" font-family="-apple-system, sans-serif" font-size="11" font-weight="600" text-anchor="middle">52w SARIMAX RMSE: __SARIMA_RMSE__</text>
  </g>
</svg>"""
    sarima_rmse = metrics["model_comparison"]["sarimax_fourier_52"]["rmse"]
    svg_content = svg_content.replace("__SARIMA_RMSE__", f"{sarima_rmse:.2f}")
    (ASSETS_DIR / "hero.svg").write_text(svg_content, encoding="utf-8")
    print("✅ Created assets/hero.svg")


# ---------------------------------------------------------------------------
# 4. VISUAL ASSET: SEASONAL DECOMPOSITION & EVAL (300 DPI PNG)
# ---------------------------------------------------------------------------
def create_diagnostic_figure(series, train, test, sarima_preds, sarima_ci, metrics):
    spec = metrics["model_comparison"]["sarimax_fourier_52"]["spec"]
    model_label = "SARIMAX, %d Fourier pairs (52w)%s" % (spec["fourier_pairs"], " + holiday flag" if spec["holiday_flag"] else "")
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor="#0B1120")
    
    for row in axes:
        for ax in row:
            ax.set_facecolor("#0F172A")
            ax.grid(True, linestyle="--", alpha=0.15, color="#64748B")
            for spine in ax.spines.values():
                spine.set_color("#334155")
                spine.set_linewidth(1.0)

    # Panel 1: Observed vs SARIMA Fit + 20-week Forecast Cone
    ax1 = axes[0, 0]
    t_train = np.arange(len(train))
    t_test = np.arange(len(train), len(train) + len(test))
    
    ax1.plot(t_train, train, color="#94A3B8", linewidth=1.5, label="Historical Training Caseload (136 Weeks)")
    ax1.plot(t_test, test, color="#F8FAFC", linewidth=2.0, marker="o", markersize=3.5, label="Observed Test Holdout (20 Weeks)")
    ax1.plot(t_test, sarima_preds, color="#06B6D4", linewidth=2.2, label=model_label + " Forecast")
    
    # 95% Confidence Interval Band
    ci_lower = sarima_ci[:, 0]
    ci_upper = sarima_ci[:, 1]
    ax1.fill_between(t_test, ci_lower, ci_upper, color="#06B6D4", alpha=0.2, label="95% Confidence Forecast Cone")
    
    ax1.set_title("Panel A: Observed vs 52 Week Seasonal Forecast with 95% Interval", fontsize=12, fontweight="bold", color="#F8FAFC", pad=10)
    ax1.set_xlabel("Time (Weeks from 2023-01-01)", fontsize=10, color="#94A3B8")
    ax1.set_ylabel("Weekly Surgical Caseload", fontsize=10, color="#94A3B8")
    ax1.legend(loc="upper left", facecolor="#1E293B", edgecolor="#334155", fontsize=8.5)

    # Panel 2: Seasonal Decomposition (Trend + Seasonality)
    ax2 = axes[0, 1]
    decomp = seasonal_decompose(series, model="additive", period=52)
    t_all = np.arange(len(series))
    
    ax2.plot(t_all, decomp.trend, color="#38BDF8", linewidth=2.0, label="Trend")
    ax2.plot(t_all, decomp.seasonal + 45.0, color="#14B8A6", linewidth=1.5, linestyle="--", label="Annual Seasonal Waveform (+ Baseline 45)")
    
    ax2.set_title("Panel B: Additive Decomposition (Period = 52 Weeks)", fontsize=12, fontweight="bold", color="#F8FAFC", pad=10)
    ax2.set_xlabel("Time (Weeks)", fontsize=10, color="#94A3B8")
    ax2.set_ylabel("Extracted Signal Amplitude", fontsize=10, color="#94A3B8")
    ax2.legend(loc="upper left", facecolor="#1E293B", edgecolor="#334155", fontsize=8.5)

    # Panel 3: ACF Autocorrelation of Residuals
    ax3 = axes[1, 0]
    residuals = test - sarima_preds
    acf_vals = acf(residuals, nlags=15)
    lags = np.arange(len(acf_vals))
    
    ax3.bar(lags, acf_vals, color="#10B981", width=0.35, edgecolor="#334155")
    ax3.axhline(0, color="#64748B", linewidth=1.0)
    conf_bound = 1.96 / np.sqrt(len(residuals))
    ax3.axhline(conf_bound, color="#F59E0B", linestyle="--", alpha=0.7, label=f"95% White Noise Bound (±{conf_bound:.2f})")
    ax3.axhline(-conf_bound, color="#F59E0B", linestyle="--", alpha=0.7)
    
    ax3.set_title("Panel C: Residual Autocorrelation (White Noise Test)", fontsize=12, fontweight="bold", color="#F8FAFC", pad=10)
    ax3.set_xlabel("Lag (Weeks)", fontsize=10, color="#94A3B8")
    ax3.set_ylabel("ACF Correlation", fontsize=10, color="#94A3B8")
    ax3.set_ylim(-0.5, 1.1)
    ax3.legend(loc="upper right", facecolor="#1E293B", edgecolor="#334155", fontsize=8.5)

    # Panel 4: Model Comparison Bar Chart (RMSE & MAE)
    ax4 = axes[1, 1]
    m_dict = metrics["model_comparison"]
    keys = [("naive_persistence", "Naive"), ("moving_average_4w", "4-Week\nMA"), ("linear_drift", "Linear"),
            ("sarima_1_1_1_12", "SARIMA\n[12]"), ("sarima_0_1_1_x_0_1_1_52", "SARIMA\n[52]"),
            ("sarimax_fourier_52", "SARIMAX\nFourier 52")]
    keys = [(k, lab) for k, lab in keys if k in m_dict]
    models = [lab for _, lab in keys]
    rmse_vals = [m_dict[k]["rmse"] for k, _ in keys]
    mae_vals = [m_dict[k]["mae"] for k, _ in keys]
    
    x = np.arange(len(models))
    w = 0.35
    b1 = ax4.bar(x - w/2, rmse_vals, w, label="RMSE", color="#EF4444", edgecolor="#334155")
    b2 = ax4.bar(x + w/2, mae_vals, w, label="MAE", color="#10B981", edgecolor="#334155")
    
    for bar in b1:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#F8FAFC")
    for bar in b2:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#F8FAFC")
        
    ax4.set_xticks(x)
    ax4.set_xticklabels(models, fontsize=8.5, color="#94A3B8")
    ax4.set_title("Panel D: Model Performance Comparison (20-Week Test)", fontsize=12, fontweight="bold", color="#F8FAFC", pad=10)
    ax4.set_ylabel("Error Metric (Encounters)", fontsize=10, color="#94A3B8")
    ax4.legend(loc="upper right", facecolor="#1E293B", edgecolor="#334155", fontsize=9.0)
    ax4.set_ylim(0, max(rmse_vals) * 1.3)

    plt.tight_layout(pad=2.5)
    out_path = ASSETS_DIR / "seasonal_decomposition_and_eval.png"
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print("✅ Created assets/seasonal_decomposition_and_eval.png (300 DPI)")


# ---------------------------------------------------------------------------
# 5. VISUAL ASSET: SARIMA_WALK_FORWARD.GIF (< 3.5 MB, ~50 frames)
# ---------------------------------------------------------------------------
def create_sarima_walk_forward_gif(series, dates, spec):
    t_all = np.arange(len(series))
    dates = pd.DatetimeIndex(dates)
    frames = []
    # Walk-forward validation across the final 24 weeks
    start_train = 110
    end_train = 156
    step = 1
    
    window_indices = list(range(start_train, end_train, 2))
    
    for idx, split_pt in enumerate(window_indices):
        train_sub = series[:split_pt]
        future_actual = series[split_pt:split_pt + 8]
        
        # Fit quick model
        forecast_len = min(8, len(series) - split_pt)
        if forecast_len <= 0:
            break
        res = fit_fourier_model(train_sub, t_all[:split_pt], dates[:split_pt],
                                spec["fourier_pairs"], spec["holiday_flag"], tuple(spec["arima_order"]))
        fut = slice(split_pt, split_pt + forecast_len)
        fc_res = res.get_forecast(steps=forecast_len,
                                  exog=build_exog(t_all[fut], dates[fut], spec["fourier_pairs"], spec["holiday_flag"]))
        fc_mean = np.asarray(fc_res.predicted_mean)
        fc_ci = np.asarray(fc_res.conf_int(alpha=0.05))
        
        # Rolling RMSE on current step
        cur_err = np.sqrt(np.mean((future_actual[:forecast_len] - fc_mean) ** 2)) if forecast_len > 0 else 0
        
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0B1120")
        ax.set_facecolor("#0F172A")
        ax.grid(True, linestyle="--", alpha=0.15, color="#64748B")
        for spine in ax.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.0)
            
        t_hist = np.arange(split_pt)
        t_fore = np.arange(split_pt, split_pt + forecast_len)
        
        ax.plot(t_hist, train_sub, color="#94A3B8", linewidth=1.5, label="Observed History")
        ax.plot(t_fore, series[split_pt:split_pt + forecast_len], color="#F8FAFC", marker="o", markersize=4, label="True Future Admissions")
        ax.plot(t_fore, fc_mean, color="#06B6D4", linewidth=2.2, label="Walk-Forward 52 Week SARIMAX Forecast")
        ax.fill_between(t_fore, fc_ci[:, 0], fc_ci[:, 1], color="#06B6D4", alpha=0.25, label="95% Confidence Cone")
        
        # Annotation overlay box
        box_text = f"Expanding Train Window: {split_pt} Weeks\nForecast Horizon: {forecast_len} Weeks\nRolling Horizon RMSE: {cur_err:.2f}\nAIC: {res.aic:.1f}"
        ax.text(0.04, 0.88, box_text, transform=ax.transAxes, color="#F8FAFC", fontsize=9,
                fontfamily="monospace", va="top",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#06B6D4", alpha=0.9))

        ax.set_title("Walk-Forward Validation: Weekly Surgical Volume (Synthetic)", fontsize=11, fontweight="bold", color="#F8FAFC")
        ax.set_xlabel("Time (Weeks from 2023-01-01)", fontsize=9.5, color="#94A3B8")
        ax.set_ylabel("Weekly Surgical Caseload", fontsize=9.5, color="#94A3B8")
        ax.set_xlim(80, 160)
        ax.set_ylim(20, 75)
        ax.legend(loc="lower right", facecolor="#1E293B", edgecolor="#334155", fontsize=8.0)
        
        plt.tight_layout(pad=1.2)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        im = Image.fromarray(rgba).convert("P", palette=Image.Palette.ADAPTIVE)
        # Add 2 copies for smooth playback
        frames.append(im)
        frames.append(im)
        plt.close(fig)

    gif_path = ASSETS_DIR / "sarima_walk_forward.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=120,  # ~8 fps
        loop=0,
        optimize=True
    )
    size_mb = gif_path.stat().st_size / (1024 * 1024)
    print(f"✅ Created assets/sarima_walk_forward.gif ({len(frames)} frames, {size_mb:.2f} MB)")


# ---------------------------------------------------------------------------
# 6. VISUAL ASSET: SOCIAL PREVIEW (1280 x 640 PNG)
# ---------------------------------------------------------------------------
def create_social_preview(metrics):
    img = Image.new("RGB", (1280, 640), color="#0B1120")
    draw = ImageDraw.Draw(img)
    
    draw.rectangle([(20, 20), (1260, 620)], outline="#1E293B", width=2)
    draw.rectangle([(60, 60), (1220, 580)], fill="#0F172A", outline="#334155", width=1)
    
    draw.rectangle([(100, 100), (450, 134)], fill="#1E293B", outline="#06B6D4", width=1)
    draw.text((120, 110), "CONTAINERIZED HEALTHCARE DATA ENGINEERING", fill="#38BDF8")
    
    draw.text((100, 160), "Clinical Caseload SARIMA Forecasting Pipeline", fill="#F8FAFC")
    draw.text((100, 220), "Docker Compose | Python 3.12 | MySQL 8.0 | statsmodels | 156 weeks of synthetic data", fill="#94A3B8")
    
    draw.rectangle([(100, 290), (620, 520)], fill="#0B1120", outline="#1E293B", width=1)
    draw.text((130, 320), "TIME-SERIES METHODOLOGY", fill="#14B8A6")
    draw.text((130, 360), "- Augmented Dickey-Fuller Stationarity Test", fill="#E2E8F0")
    draw.text((130, 400), "- 52-Week Additive Seasonal Decomposition", fill="#E2E8F0")
    draw.text((130, 440), "- SARIMAX with 52 week Fourier terms vs baselines", fill="#E2E8F0")
    draw.text((130, 480), "- Residual ACF diagnostics on the holdout", fill="#E2E8F0")

    draw.rectangle([(660, 290), (1180, 520)], fill="#0B1120", outline="#10B981", width=1)
    draw.text((690, 320), "EMPIRICAL RESULTS (20-WEEK TEST)", fill="#10B981")
    m = metrics["model_comparison"]
    draw.text((690, 360), f"- 52w SARIMAX RMSE: {m['sarimax_fourier_52']['rmse']:.2f} (4-week MA {m['moving_average_4w']['rmse']:.2f}, naive {m['naive_persistence']['rmse']:.2f})", fill="#E2E8F0")
    draw.text((690, 400), f"- 52w SARIMAX MAE: {m['sarimax_fourier_52']['mae']:.2f} | MAPE: {m['sarimax_fourier_52']['mape_pct']:.1f}%", fill="#E2E8F0")
    draw.text((690, 440), "- 95% Confidence Shaded Forecast Cones", fill="#E2E8F0")
    draw.text((690, 480), "- Synthetic data only, no patient records", fill="#E2E8F0")

    draw.text((100, 550), "Roi Castrellon | github.com/DrCiroSmith/clinical-caseload-forecasting", fill="#64748B")

    preview_path = ASSETS_DIR / "social_preview.png"
    img.save(preview_path, quality=95)
    print("✅ Created assets/social_preview.png (1280x640)")


if __name__ == "__main__":
    df = generate_36m_clinical_data(num_weeks=156, seed=42)
    metrics, train, test, sarima_preds, sarima_ci, spec = run_statistical_benchmark(df)
    create_hero_svg(metrics)
    create_diagnostic_figure(df["surgical_procedures"].values.astype(float), train, test, sarima_preds, sarima_ci, metrics)
    create_sarima_walk_forward_gif(df["surgical_procedures"].values.astype(float), df["encounter_week"], spec)
    create_social_preview(metrics)
