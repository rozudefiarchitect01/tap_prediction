"""
tap_prediction_audit.py

Mathematical & microstructure audit of PERPTools "Tap Prediction" multipliers
for ETHUSDT / BTCUSDT across short-horizon grids (T = 3s ... 33s).

Methodology:
  - Method A (Empirical Truth): Rolling 1-second windows measuring exact-expiry
    close landing rate AND intra-window high/low touch rate.
  - Method B (Gaussian Baseline): Realized 1s log-return volatility scaled by
    sqrt(T) under a zero-drift Brownian Motion assumption.
  - Mispricing Audit: Compares M_live against M_fair to flag exploitable (+EV),
    sustainable (2%-8% HE), or overly harsh (>15% HE) grid cells.

Outputs:
  - Local cache CSV: {symbol.lower()}_1s_klines.csv
  - Audit CSV:       tap_audit_results.csv
  - Dark-theme PNG:  tap_prediction_audit.png
"""

from __future__ import annotations

import os
import time
import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

SYMBOL = "ETHUSDT"          # Change to "BTCUSDT" to audit BTC
HOURS_BACK = 12             # 12 to 24 hours recommended (12h = 43,200 1s bars)
CACHE_CSV = f"{SYMBOL.lower()}_1s_klines.csv"
RESULTS_CSV = "tap_audit_results.csv"
PLOT_PATH = "tap_prediction_audit.png"

# Time horizons matching live UI (seconds)
HORIZONS: List[int] = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33]

# Symmetric percentage bucket half-widths relative to spot P_0.
# Step size = 0.015% (~$0.232 on ETH at $1,547.81)
BUCKET_STEP_PCT = 0.00015   # 0.015% (1.5 bps)
NUM_BUCKETS_EACH_SIDE = 8   # -0.12% to +0.12% (16 contiguous directional buckets)

BUCKET_EDGES_PCT = np.round(
    np.linspace(
        -NUM_BUCKETS_EACH_SIDE * BUCKET_STEP_PCT,
        NUM_BUCKETS_EACH_SIDE * BUCKET_STEP_PCT,
        2 * NUM_BUCKETS_EACH_SIDE + 1,
    ),
    6,
)

# Configurable observed live multipliers (M_live) keyed by (T, bucket_label).
# Replace or expand these with exact values scraped from the live PERPTools UI.
OBSERVED_LIVE_MULTIPLIERS: Dict[Tuple[int, str], float] = {
    (3, "[+0.000%, +0.015%]"): 2.34,
    (3, "[-0.015%, +0.000%]"): 2.34,
    (6, "[+0.015%, +0.030%]"): 2.99,
    (6, "[-0.030%, -0.015%]"): 2.99,
    (9, "[+0.030%, +0.045%]"): 5.39,
    (9, "[-0.045%, -0.030%]"): 5.39,
    (12, "[+0.045%, +0.060%]"): 11.90,
    (12, "[-0.060%, -0.045%]"): 11.90,
    (15, "[+0.060%, +0.075%]"): 25.50,
    (15, "[-0.075%, -0.060%]"): 25.50,
}


def get_live_multiplier(T: int, low_pct: float, high_pct: float, label: str) -> float:
    """
    Return exact configured M_live if present; otherwise map to the closest
    observed multiplier tier by absolute distance from spot (in bps).
    """
    if (T, label) in OBSERVED_LIVE_MULTIPLIERS:
        return OBSERVED_LIVE_MULTIPLIERS[(T, label)]

    mid_abs_bps = abs(0.5 * (low_pct + high_pct)) * 10_000.0
    if mid_abs_bps <= 1.5:
        return 2.34
    elif mid_abs_bps <= 3.0:
        return 2.99
    elif mid_abs_bps <= 4.5:
        return 5.39
    elif mid_abs_bps <= 7.5:
        return 11.90
    else:
        return 25.50


# ---------------------------------------------------------------------------
# 2. Data Ingestion & Cleaning (Binance Public REST API /api/v3/klines)
# ---------------------------------------------------------------------------

def fetch_binance_1s_klines(
    symbol: str,
    hours: int = 12,
    cache_path: str = CACHE_CSV,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch continuous 1-second klines from Binance public REST API by paginating
    backwards (limit=1000 candles per call). Caches results locally to CSV.
    """
    if os.path.exists(cache_path) and not force_refresh:
        print(f"[INFO] Loading cached 1s klines from {cache_path}")
        df = pd.read_csv(cache_path)
        return _clean_klines(df)

    url = "https://api.binance.com/api/v3/klines"
    limit = 1000
    target_rows = hours * 3600
    end_time_ms = int(time.time() * 1000)
    all_rows: List[list] = []

    print(f"[INFO] Fetching ~{hours}h ({target_rows:,} rows) of 1s {symbol} klines from Binance...")
    session = requests.Session()

    while len(all_rows) < target_rows:
        params = {
            "symbol": symbol,
            "interval": "1s",
            "limit": limit,
            "endTime": end_time_ms,
        }
        resp = session.get(url, params=params, timeout=15)
        if resp.status_code == 429:
            print("[WARN] HTTP 429 rate limit hit; sleeping 5s...")
            time.sleep(5)
            continue
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break

        all_rows.extend(batch)
        earliest_open_ms = batch[0][0]
        end_time_ms = earliest_open_ms - 1

        if len(all_rows) % 10_000 < limit:
            print(f"  -> Fetched {len(all_rows):,} / {target_rows:,} candles...")

        time.sleep(0.12)

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(all_rows, columns=cols)
    df = df[["open_time", "open", "high", "low", "close", "volume", "trades"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(np.float64)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["trades"] = df["trades"].astype(np.int64)

    df = _clean_klines(df)
    df.to_csv(cache_path, index=False)
    print(f"[INFO] Saved {len(df):,} cleaned 1s candles to {cache_path}")
    return df


def _clean_klines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort by timestamp, deduplicate, audit missing seconds, and compute 1s log-returns.
    """
    df = df.sort_values("open_time").drop_duplicates(subset="open_time").reset_index(drop=True)

    diffs = df["open_time"].diff().dropna()
    missing_gaps = int((diffs > 1000).sum())
    if missing_gaps > 0:
        missing_secs = int(((diffs[diffs > 1000] / 1000) - 1).sum())
        print(f"[WARN] Detected {missing_gaps} gaps ({missing_secs} missing seconds) in raw 1s feed.")
    else:
        print("[INFO] Timestamp continuity check passed: 0 missing seconds.")

    # Compute 1-second log returns strictly backwards-looking (no lookahead)
    df["log_ret_1s"] = np.log(df["close"] / df["close"].shift(1))
    return df


# ---------------------------------------------------------------------------
# 3. Vectorized Mathematical Audit (Method A & Method B)
# ---------------------------------------------------------------------------

def format_bucket_label(low_pct: float, high_pct: float) -> str:
    return f"[{low_pct * 100:+.3f}%, {high_pct * 100:+.3f}%]"


def flag_house_edge(ev: float, house_edge_pct: float) -> str:
    if ev > 0.0:
        return "EXPLOITABLE (EV > 0%)"
    elif 2.0 <= house_edge_pct <= 8.0:
        return "FAIR / HEALTHY (HE 2%-8%)"
    elif house_edge_pct > 15.0:
        return "TOO HARSH (HE > 15%)"
    elif house_edge_pct < 2.0:
        return "THIN EDGE (HE 0%-2%)"
    else:
        return "ELEVATED EDGE (HE 8%-15%)"


def run_audit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute vectorized rolling audit across all (T, Price Bucket) combinations.
    Zero lookahead bias: each window starts at t with known P_0 = close[t] and
    evaluates P_{t+T} = close[t+T] (plus high/low touch over (t, t+T]).
    """
    closes = df["close"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    timestamps = df["open_time"].to_numpy(dtype=np.int64)

    log_rets_1s = df["log_ret_1s"].dropna().to_numpy(dtype=np.float64)
    sigma_1s = float(np.std(log_rets_1s, ddof=1))
    kurtosis_1s = float(pd.Series(log_rets_1s).kurtosis())
    last_spot = float(closes[-1])

    print(f"\n[STATS] Sample Size: {len(df):,} bars | Latest Spot: ${last_spot:,.2f}")
    print(f"[STATS] Realized 1s Volatility (sigma_1s): {sigma_1s * 100:.5f}% ({sigma_1s * 1e4:.3f} bps/s)")
    print(f"[STATS] 1s Excess Kurtosis: {kurtosis_1s:.2f} (Normal = 0.00 -> strong fat tails if >> 0)")

    rows = []
    buckets = list(zip(BUCKET_EDGES_PCT[:-1], BUCKET_EDGES_PCT[1:]))

    for T in HORIZONS:
        # Strict continuity check for horizon T
        valid_mask = (timestamps[T:] - timestamps[:-T]) == (T * 1000)
        p0 = closes[:-T][valid_mask]
        pT = closes[T:][valid_mask]
        total_windows = len(p0)

        if total_windows == 0:
            raise ValueError(f"No valid continuous {T}s windows found in dataset.")

        expiry_ret_pct = (pT - p0) / p0

        # Intra-window max/min percentage excursions over (t, t+T] for touch probability
        high_win = np.lib.stride_tricks.sliding_window_view(highs[1:], window_shape=T).max(axis=1)
        low_win = np.lib.stride_tricks.sliding_window_view(lows[1:], window_shape=T).min(axis=1)
        high_ret_pct = (high_win[valid_mask] - p0) / p0
        low_ret_pct = (low_win[valid_mask] - p0) / p0

        sigma_T = sigma_1s * math.sqrt(T)

        for low_pct, high_pct in buckets:
            label = format_bucket_label(low_pct, high_pct)

            # Method A: Empirical Hit-Rate (Exact Expiry)
            hits_expiry = int(np.sum((expiry_ret_pct >= low_pct) & (expiry_ret_pct < high_pct)))
            p_emp = hits_expiry / total_windows
            m_fair = (1.0 / p_emp) if p_emp > 0 else np.inf

            # Method A (Variant): Empirical Touch Probability
            hits_touch = int(np.sum((high_ret_pct >= low_pct) & (low_ret_pct <= high_pct)))
            p_touch = hits_touch / total_windows
            m_fair_touch = (1.0 / p_touch) if p_touch > 0 else np.inf

            # Method B: Analytical Gaussian Baseline (Brownian Motion)
            z_low = math.log1p(low_pct) / sigma_T
            z_high = math.log1p(high_pct) / sigma_T
            p_norm = float(norm.cdf(z_high) - norm.cdf(z_low))
            m_norm = (1.0 / p_norm) if p_norm > 0 else np.inf

            if np.isfinite(m_fair) and np.isfinite(m_norm) and m_fair > 0:
                mispricing_ratio = m_norm / m_fair
            else:
                mispricing_ratio = np.nan

            # House Edge / Implied EV Audit
            m_live = get_live_multiplier(T, low_pct, high_pct, label)
            p_implied = 1.0 / m_live
            ev = (p_emp * m_live) - 1.0
            house_edge_pct = (1.0 - (p_emp * m_live)) * 100.0
            flag = flag_house_edge(ev, house_edge_pct)

            rows.append({
                "horizon_s": T,
                "bucket": label,
                "low_pct": low_pct * 100.0,
                "high_pct": high_pct * 100.0,
                "usd_low_est": last_spot * (1.0 + low_pct),
                "usd_high_est": last_spot * (1.0 + high_pct),
                "total_windows": total_windows,
                "hits_expiry": hits_expiry,
                "p_emp": p_emp,
                "m_fair": m_fair,
                "p_touch": p_touch,
                "m_fair_touch": m_fair_touch,
                "p_norm": p_norm,
                "m_norm": m_norm,
                "m_norm_over_m_fair": mispricing_ratio,
                "m_live": m_live,
                "p_implied": p_implied,
                "ev_per_dollar": ev,
                "house_edge_pct": house_edge_pct,
                "flag": flag,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Visualization (Dark-Theme Two-Panel Heatmaps)
# ---------------------------------------------------------------------------

def plot_audit_heatmaps(audit_df: pd.DataFrame, output_path: str = PLOT_PATH) -> None:
    """
    Generate 2 dark-theme Matplotlib/Seaborn heatmaps:
      Panel 1: Empirical Fair Multipliers (M_fair = 1 / p_emp)
      Panel 2: Fat-Tail Mispricing Ratio (M_norm / M_fair)
    """
    plt.style.use("dark_background")

    bucket_order = (
        audit_df[["bucket", "low_pct"]]
        .drop_duplicates()
        .sort_values("low_pct", ascending=False)["bucket"]
        .tolist()
    )

    pivot_fair = audit_df.pivot(index="bucket", columns="horizon_s", values="m_fair").reindex(bucket_order)
    pivot_ratio = audit_df.pivot(index="bucket", columns="horizon_s", values="m_norm_over_m_fair").reindex(bucket_order)

    pivot_fair_display = pivot_fair.replace([np.inf, -np.inf], np.nan).clip(upper=100.0)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9), facecolor="#0d1117")
    fig.suptitle(
        f"PERPTools Tap Prediction Audit — {SYMBOL} (1s Microstructure)",
        fontsize=16,
        fontweight="bold",
        color="#f0f6fc",
        y=0.98,
    )

    # Panel 1: Empirical Fair Multipliers
    sns.heatmap(
        pivot_fair_display,
        ax=axes[0],
        cmap="viridis_r",
        annot=pivot_fair.map(lambda v: f"{v:.1f}x" if np.isfinite(v) and v < 1000 else "INF"),
        fmt="",
        annot_kws={"size": 7.5},
        cbar_kws={"label": "Fair Multiplier (capped at 100x for color scale)"},
        linewidths=0.4,
        linecolor="#1f2937",
    )
    axes[0].set_title(
        "Panel 1: Empirical Fair Multipliers (0% House Edge, Expiry Rule)",
        fontsize=12,
        color="#e6edf3",
        pad=12,
    )
    axes[0].set_xlabel("Time Horizon T (seconds)", color="#c9d1d9")
    axes[0].set_ylabel("Price Bucket (% Δ from Spot P₀)", color="#c9d1d9")
    axes[0].tick_params(colors="#c9d1d9")

    # Panel 2: Fat-Tail Mispricing Ratio (M_norm / M_fair)
    sns.heatmap(
        pivot_ratio,
        ax=axes[1],
        cmap="coolwarm",
        center=1.0,
        vmin=0.4,
        vmax=2.5,
        annot=pivot_ratio.map(lambda v: f"{v:.2f}x" if pd.notna(v) else "N/A"),
        fmt="",
        annot_kws={"size": 7.5},
        cbar_kws={"label": "M_norm / M_fair  (>1 = Fat-Tail / More Hits Than Gaussian)"},
        linewidths=0.4,
        linecolor="#1f2937",
    )
    axes[1].set_title(
        "Panel 2: Fat-Tail Mispricing Ratio (M_norm / M_fair)",
        fontsize=12,
        color="#e6edf3",
        pad=12,
    )
    axes[1].set_xlabel("Time Horizon T (seconds)", color="#c9d1d9")
    axes[1].set_ylabel("")
    axes[1].tick_params(colors="#c9d1d9")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(output_path, dpi=180, facecolor="#0d1117")
    plt.close(fig)
    print(f"[INFO] Saved dark-theme audit heatmap to {output_path}")


# ---------------------------------------------------------------------------
# 5. Terminal Summary & Entrypoint
# ---------------------------------------------------------------------------

def print_summary(audit_df: pd.DataFrame) -> None:
    pd.set_option("display.max_columns", 16)
    pd.set_option("display.width", 160)

    print("\n" + "=" * 110)
    print("PERPTOOLS TAP PREDICTION — AUDIT SUMMARY (FLAG DISTRIBUTION)")
    print("=" * 110)
    print(audit_df["flag"].value_counts().to_string())

    print("\n" + "=" * 110)
    print("SAMPLE AUDIT TABLE (T = 3s, 6s, 9s, 15s | Core Near-the-Money & Wing Buckets)")
    print("=" * 110)
    sample = audit_df[
        audit_df["horizon_s"].isin([3, 6, 9, 15])
        & (audit_df["low_pct"].abs() <= 0.075)
    ][
        [
            "horizon_s", "bucket", "p_emp", "m_fair", "m_norm",
            "m_norm_over_m_fair", "m_live", "house_edge_pct", "ev_per_dollar", "flag",
        ]
    ].copy()

    sample["p_emp"] = sample["p_emp"].map(lambda x: f"{x * 100:.2f}%")
    sample["m_fair"] = sample["m_fair"].map(lambda x: f"{x:.2f}x" if np.isfinite(x) else "INF")
    sample["m_norm"] = sample["m_norm"].map(lambda x: f"{x:.2f}x" if np.isfinite(x) else "INF")
    sample["m_norm_over_m_fair"] = sample["m_norm_over_m_fair"].map(
        lambda x: f"{x:.2f}x" if pd.notna(x) else "N/A"
    )
    sample["m_live"] = sample["m_live"].map(lambda x: f"{x:.2f}x")
    sample["house_edge_pct"] = sample["house_edge_pct"].map(lambda x: f"{x:+.2f}%")
    sample["ev_per_dollar"] = sample["ev_per_dollar"].map(lambda x: f"${x:+.3f}")

    print(sample.to_string(index=False))

    exploitable = audit_df[audit_df["ev_per_dollar"] > 0]
    if not exploitable.empty:
        print("\n[ALERT] Exploitable (+EV) grid cells detected:")
        print(
            exploitable[["horizon_s", "bucket", "m_fair", "m_live", "ev_per_dollar", "house_edge_pct"]]
            .sort_values("ev_per_dollar", ascending=False)
            .head(10)
            .to_string(index=False)
        )


def main() -> None:
    df = fetch_binance_1s_klines(
        symbol=SYMBOL,
        hours=HOURS_BACK,
        cache_path=CACHE_CSV,
        force_refresh=False,
    )
    audit_df = run_audit(df)
    audit_df.to_csv(RESULTS_CSV, index=False)
    print(f"[INFO] Exported full audit results ({len(audit_df)} cells) to {RESULTS_CSV}")
    print_summary(audit_df)
    plot_audit_heatmaps(audit_df, output_path=PLOT_PATH)


if __name__ == "__main__":
    main()