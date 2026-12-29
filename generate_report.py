import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

INPUT_CSV = "tap_audit_results.csv"
OUTPUT_PNG = "tap_audit_exec_summary.png"
OUTPUT_README = "README.md"
EXCESS_KURTOSIS_1S = 229.67


def compute_stats(df: pd.DataFrame) -> dict:
    flag_counts = df["flag"].value_counts().to_dict()
    ev_df = df[df["flag"] == "EXPLOITABLE (EV > 0%)"]
    elevated_df = df[df["flag"] == "ELEVATED EDGE (HE 8%-15%)"]
    return {
        "total_cells": len(df),
        "total_windows": int(df["total_windows"].max()),
        "flag_counts": flag_counts,
        "ev_df": ev_df,
        "elevated_df": elevated_df,
    }


def build_exec_summary_chart(df: pd.DataFrame, output_path: str = OUTPUT_PNG) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("#0d1117")

    # --- Panel 1: House Edge (%) Heatmap ---
    ax1 = axes[0]
    ax1.set_facecolor("#0d1117")

    pivot_he = df.pivot(index="bucket", columns="horizon_s", values="house_edge_pct")
    bucket_order = (
        df[["bucket", "low_pct"]]
        .drop_duplicates()
        .sort_values("low_pct", ascending=False)["bucket"]
        .tolist()
    )
    pivot_he = pivot_he.reindex(bucket_order)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "edge_cmap", ["#00ff88", "#1f6feb", "#ff9900", "#ff3b3b"]
    )
    im = ax1.imshow(pivot_he.values, aspect="auto", cmap=cmap, vmin=-25, vmax=100)

    ax1.set_xticks(range(len(pivot_he.columns)))
    ax1.set_xticklabels([f"+{c}s" for c in pivot_he.columns], color="#c9d1d9", fontsize=9)
    ax1.set_yticks(range(len(pivot_he.index)))
    ax1.set_yticklabels(pivot_he.index, color="#c9d1d9", fontsize=8.5)
    ax1.set_title(
        "1. Implied House Edge (%) by Horizon & Price Bucket\n"
        "(Negative = +EV / Exploitable | Red = High Friction)",
        color="#f0f6fc",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    for i in range(pivot_he.shape[0]):
        for j in range(pivot_he.shape[1]):
            val = pivot_he.iloc[i, j]
            txt = f"{val:+.0f}%" if abs(val) >= 10 else f"{val:+.1f}%"
            color = "#000000" if val < 5 else "#ffffff"
            weight = "bold" if val < 15 else "normal"
            ax1.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.5, fontweight=weight)

    ev_rows = df[df["flag"] == "EXPLOITABLE (EV > 0%)"]
    if not ev_rows.empty:
        ev_row = ev_rows.iloc[0]
        r_idx = bucket_order.index(ev_row["bucket"])
        c_idx = list(pivot_he.columns).index(ev_row["horizon_s"])
        rect = plt.Rectangle(
            (c_idx - 0.5, r_idx - 0.5), 1, 1, fill=False, edgecolor="#00ff88", linewidth=2.5
        )
        ax1.add_patch(rect)

    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("House Edge (%)", color="#c9d1d9", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#c9d1d9")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#c9d1d9", fontsize=8)

    # --- Panel 2: 3s Horizon Fat-Tail Breakdown ---
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")

    df_3s = df[df["horizon_s"] == 3].sort_values("low_pct")
    x = np.arange(len(df_3s))
    width = 0.28

    m_fair_plot = np.clip(df_3s["m_fair"].values, 1, 1e5)
    m_norm_plot = np.clip(df_3s["m_norm"].values, 1, 1e5)
    m_live_plot = df_3s["m_live"].values

    ax2.bar(x - width, m_fair_plot, width, label="Empirical Fair (1s Real Data)", color="#58a6ff")
    ax2.bar(x, m_norm_plot, width, label="Gaussian Baseline (Capped at 100k x)", color="#f78166", alpha=0.85)
    ax2.bar(x + width, m_live_plot, width, label="Approx. Live UI Multiplier", color="#3fb950")

    ax2.set_yscale("log")
    ax2.set_ylim(1, 2e5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [b.split(",")[0].replace("[", "") for b in df_3s["bucket"]],
        rotation=45,
        ha="right",
        color="#c9d1d9",
        fontsize=7.5,
    )
    ax2.set_ylabel("Multiplier (Log Scale)", color="#c9d1d9", fontsize=9)
    ax2.set_title(
        f"2. 3-Second Horizon: Fat-Tail Pricing Failure\n"
        f"(Empirical vs Gaussian vs Live UI | Kurtosis ~{EXCESS_KURTOSIS_1S:.1f})",
        color="#f0f6fc",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax2.legend(loc="upper center", fontsize=7.5, frameon=True, facecolor="#161b22", edgecolor="#30363d")
    ax2.grid(axis="y", color="#21262d", linestyle="--", linewidth=0.6)

    if "[+0.000%, +0.015%]" in df_3s["bucket"].values:
        ev_x = list(df_3s["bucket"]).index("[+0.000%, +0.015%]")
        ax2.annotate(
            "3s NTM:\nFair 1.95x vs\nLive 2.34x (+EV)",
            xy=(ev_x + width, 2.34),
            xytext=(ev_x + 0.5, 40),
            arrowprops=dict(arrowstyle="->", color="#00ff88", lw=1.2),
            color="#00ff88",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#161b22", edgecolor="#00ff88", lw=0.8),
        )

    fig.suptitle(
        "PERPTools Tap Prediction Audit — ETHUSDT 1s Microstructure Snapshot (44,000 Bars)",
        color="#ffffff",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Caveat: Static 12h Binance 1s spot snapshot with approximate UI multipliers. Live backend prices dynamically.",
        ha="center",
        color="#8b949e",
        fontsize=8.5,
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved 300 DPI executive summary chart to {output_path}")


def write_readme(stats: dict, output_path: str = OUTPUT_README) -> None:
    fc = stats["flag_counts"]
    too_harsh = fc.get("TOO HARSH (HE > 15%)", 0)
    elevated = fc.get("ELEVATED EDGE (HE 8%-15%)", 0)
    exploitable = fc.get("EXPLOITABLE (EV > 0%)", 0)

    ev_detail = ""
    if not stats["ev_df"].empty:
        r = stats["ev_df"].iloc[0]
        ev_detail = (
            f" (`{int(r['horizon_s'])}s {r['bucket']}`, hit rate `{r['p_emp']*100:.2f}%`, "
            f"fair `{r['m_fair']:.2f}x` vs live `{r['m_live']:.2f}x`, `+{r['ev_per_dollar']*100:.2f}% EV`)"
        )

    elevated_detail = ""
    if not stats["elevated_df"].empty:
        r = stats["elevated_df"].iloc[0]
        elevated_detail = (
            f" (`{int(r['horizon_s'])}s {r['bucket']}`, `HE +{r['house_edge_pct']:.2f}%`)"
        )

    BT = chr(96) * 3
    lines = [
        f"![PERPTools Tap Prediction Audit Summary]({OUTPUT_PNG})",
        "",
        "## 1. Objective",
        "Quantitative audit of **PERPTools Tap Prediction** short-horizon (`+3s` to `+33s`) multipliers using **44,000 continuous 1s ETHUSDT Binance candles** (`0` missing seconds).",
        "",
        "## 2. Key Findings",
        f"- **Fat-Tail Pricing Failure:** 1s Excess Kurtosis = `{EXCESS_KURTOSIS_1S:.2f}` (vs `0.00` Normal), causing standard Gaussian pricing to break severely on outer wing buckets at `3s`–`6s`.",
        f"- **House Edge Distribution ({stats['total_cells']} cells):**",
        f"  - **{too_harsh}** `TOO HARSH` (`HE > 15%`)",
        f"  - **{elevated}** `ELEVATED EDGE` (`HE 8%–15%`){elevated_detail}",
        f"  - **{exploitable}** `EXPLOITABLE (+EV)`{ev_detail}",
        "",
        "## 3. Caveats (Honest Scope)",
        "This analysis uses a static 12h snapshot and approximate UI multipliers; a live backend prices dynamically with volatility and liquidity. This repo is intended as a reproducible research template where exact live rules (`touch` vs `expiry` and real-time odds feeds) can be plugged in.",
        "",
        "## 4. How to Reproduce",
        f"{BT}bash",
        "python tap_prediction_audit.py",
        "python generate_report.py",
        f"{BT}",
        "",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[INFO] Saved README to {output_path}")


if __name__ == "__main__":
    audit_df = pd.read_csv(INPUT_CSV)
    audit_stats = compute_stats(audit_df)
    build_exec_summary_chart(audit_df, output_path=OUTPUT_PNG)
    write_readme(audit_stats, output_path=OUTPUT_README)
    print(f"[DONE] Saved '{OUTPUT_PNG}' (300 DPI) and '{OUTPUT_README}' successfully.")