"""Forecasting Turkish Airlines' monthly passengers: Holt, Winters and SARIMA.

Run:  python forecast.py

The three methods are written out step by step instead of calling a library, so
every formula can be followed. Units are thousand passengers.

Part 1  fits the models on 2013-2019 and forecasts January-April 2020
Part 2  hides 2019, fits on 2013-2018 and forecasts all of 2019 (hold-out test)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
N = 12  # months in a season


# ------------------------------------------------------------------ models
# Each model returns (one-step forecasts for the past, forecasts for the next h months).

def holt(y, params, h):
    """Holt's linear trend. Start: S2 = D2, G2 = D2 - D1."""
    alpha, beta = params
    fitted = np.full(len(y), np.nan)
    level, trend = y[1], y[1] - y[0]
    for t in range(2, len(y)):
        fitted[t] = level + trend
        new_level = alpha * y[t] + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return fitted, level + trend * np.arange(1, h + 1)


def winters_start(y):
    """Initial level, trend and seasonal factors from the first two years."""
    v1, v2 = y[:N].mean(), y[N:2 * N].mean()
    trend = (v2 - v1) / N
    level = v2 + trend * (N - 1) / 2
    offset = ((N + 1) / 2 - np.arange(1, N + 1)) * trend
    season = (y[:N] / (v1 - offset) + y[N:2 * N] / (v2 - offset)) / 2
    return level, trend, season * N / season.sum()


def winters(y, params, h):
    """Winters' multiplicative seasonal method. The first forecast is month 25."""
    alpha, beta, gamma = params
    level, trend, season = winters_start(y)
    season = season.copy()  # season[m] = latest factor of calendar month m
    fitted = np.full(len(y), np.nan)
    for t in range(2 * N, len(y)):
        m = t % N
        fitted[t] = (level + trend) * season[m]
        new_level = alpha * y[t] / season[m] + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
        season[m] = gamma * y[t] / level + (1 - gamma) * season[m]
    future = [(level + k * trend) * season[(len(y) + k - 1) % N] for k in range(1, h + 1)]
    return fitted, np.array(future)


def sarima(y, params, h):
    """ARIMA(0,1,1)(0,1,0)12:  Y(t) = Y(t-1) + Y(t-12) - Y(t-13) + theta * e(t-1)."""
    theta, = params
    fitted = np.full(len(y), np.nan)
    error = 0.0
    for t in range(N + 1, len(y)):
        fitted[t] = y[t - 1] + y[t - N] - y[t - N - 1] + theta * error
        error = y[t] - fitted[t]
    path = list(y)
    for k in range(h):
        path.append(path[-1] + path[-N] - path[-N - 1] + (theta * error if k == 0 else 0))
    return fitted, np.array(path[len(y):])


def seasonal_naive(y, params, h):
    """Benchmark: the same month of last year."""
    fitted = np.full(len(y), np.nan)
    fitted[N:] = y[:-N]
    return fitted, np.array([y[len(y) - N + k % N] for k in range(h)])


MODELS = {
    "Holt": (holt, [(0, 1), (0, 1)]),
    "Winters": (winters, [(0, 1), (0, 1), (0, 1)]),
    "SARIMA": (sarima, [(-0.99, 0.99)]),
    "Seasonal naive": (seasonal_naive, []),
}


# ------------------------------------------------------------------ fitting
def fit(model, y, bounds):
    """Smoothing constants that minimise the mean squared one-step error."""
    if not bounds:
        return ()

    def mse(params):
        return np.nanmean((y - model(y, params, 1)[0]) ** 2)

    # Several starting points, because the error surface can have local minima.
    grid = np.stack(np.meshgrid(*[np.linspace(lo, hi, 5)[1:-1] for lo, hi in bounds]), -1)
    runs = [minimize(mse, start, bounds=bounds, method="L-BFGS-B")
            for start in grid.reshape(-1, len(bounds))]
    return tuple(min(runs, key=lambda r: r.fun).x)


def errors(actual, forecast):
    e = np.asarray(actual) - np.asarray(forecast)
    e = e[~np.isnan(e)]
    return {"MAD": np.abs(e).mean(), "MSE": (e ** 2).mean(), "RMSE": np.sqrt((e ** 2).mean())}


def main():
    RESULTS.mkdir(exist_ok=True)
    data = pd.read_csv(BASE / "data" / "thy_monthly_passengers.csv")
    data["month"] = pd.to_datetime(data["month"])
    data["thousand"] = data["passengers"] / 1000
    history = data[data["month"] < "2020-01-01"]
    y = history["thousand"].to_numpy()

    # ---- Part 1: fit on 2013-2019
    common = np.arange(len(y)) >= 2 * N  # Jan 2015 - Dec 2019, where every model has forecasts
    rows, fits, future = [], {}, {"actual": data["thousand"].to_numpy()[len(y):]}
    for name, (model, bounds) in MODELS.items():
        params = fit(model, y, bounds)
        fits[name], future[name] = model(y, params, 4)
        rows.append({"model": name, "parameters": " / ".join(f"{abs(p) if abs(p) < 5e-5 else p:.4f}" for p in params),
                     **errors(y[common], fits[name][common])})
    in_sample = pd.DataFrame(rows).set_index("model")
    early_2020 = pd.DataFrame(future, index=data["month"].dt.strftime("%Y-%m")[len(y):])

    # ---- Part 2: hold out 2019
    train, test = y[:-N], y[-N:]
    rows, holdout = [], {"actual": test}
    for name, (model, bounds) in MODELS.items():
        _, holdout[name] = model(train, fit(model, train, bounds), N)
        e = errors(test, holdout[name])
        e["MAPE_%"] = np.mean(np.abs(test - holdout[name]) / test) * 100
        rows.append({"model": name, **e})
    hold_out = pd.DataFrame(rows).set_index("model")
    holdout = pd.DataFrame(holdout, index=history["month"].dt.strftime("%Y-%m")[-N:])

    print("Fit, Jan 2015 - Dec 2019 (one month ahead)\n", in_sample.round(1).to_string())
    print("\nHold-out test, all of 2019 (1-12 months ahead)\n", hold_out.round(1).to_string())
    print("\nJanuary-April 2020\n", early_2020.round(1).to_string())
    in_sample.round(4).to_csv(RESULTS / "fit_2015_2019.csv")
    hold_out.round(4).to_csv(RESULTS / "holdout_2019.csv")
    holdout.round(1).to_csv(RESULTS / "forecasts_2019.csv")
    early_2020.round(1).to_csv(RESULTS / "forecasts_early_2020.csv")

    # ---- figures
    colors = {"Holt": "#9aa0a6", "Winters": "#c8102e", "SARIMA": "#1f4e79"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)
    for ax, name in zip(axes, colors):
        ax.plot(history["month"], y, color="black", lw=1.2, label="Actual")
        ax.plot(history["month"], fits[name], color=colors[name], lw=1.6, label=name)
        ax.set_ylabel("Thousand passengers")
        ax.legend(loc="upper left", frameon=False, ncol=2)
        ax.grid(alpha=0.25)
    fig.suptitle("Turkish Airlines monthly passengers: one-month-ahead forecasts")
    fig.tight_layout()
    fig.savefig(RESULTS / "fitted.png", dpi=140)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    months = history["month"][-N:]
    ax.plot(months, test, color="black", lw=2.2, marker="o", ms=4, label="Actual")
    for name, color in colors.items():
        ax.plot(months, holdout[name].to_numpy(), color=color, lw=1.8, label=name)
    ax.plot(months, holdout["Seasonal naive"].to_numpy(), color="#e0a030", lw=1.5, ls="--", label="Same month last year")
    ax.set_ylabel("Thousand passengers")
    ax.set_title("Hold-out test: 2019 forecast using data up to December 2018")
    ax.legend(frameon=False, ncol=3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "holdout_2019.png", dpi=140)


if __name__ == "__main__":
    main()
