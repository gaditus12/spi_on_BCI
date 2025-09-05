import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import combine_pvalues

# --------------------------
# P-value helpers
# --------------------------
def simes_p(pvals: np.ndarray) -> float:
    m = len(pvals)
    if m == 0:
        return 1.0
    ps = np.sort(pvals)
    vals = m * ps / (np.arange(1, m + 1))
    return float(min(1.0, vals.min()))

def hmp_p(pvals: np.ndarray) -> float:
    m = len(pvals)
    if m == 0:
        return 1.0
    hmp = m / np.sum(1.0 / np.clip(pvals, 1e-300, 1))
    return float(min(1.0, hmp))

def fisher_over(series: pd.Series) -> float:
    return combine_pvalues(series.values, method="fisher")[1]

def require_cols(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing columns: {missing}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--task", type=str, required=True, choices=["binary", "multiclass"])
    args = ap.parse_args()

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv).expanduser().resolve() if args.csv else (outdir / "summary_all_patients.csv")
    if not csv_path.exists():
        raise SystemExit(f"CSV not found at: {csv_path}")

    # --------------------------
    # Global plot style (the fix)
    # --------------------------
    # Use a modest context, small but readable labels, and constrained layout.
    sns.set_theme(style="whitegrid", context="notebook",
                  rc={
                      "figure.dpi": 120,
                      "savefig.dpi": 300,
                      "axes.titlesize": 12,
                      "axes.labelsize": 11,
                      "xtick.labelsize": 10,
                      "ytick.labelsize": 10,
                      "legend.fontsize": 10,
                      "axes.titlepad": 8,
                  })
    plt.rcParams["figure.constrained_layout.use"] = True
    plt.rcParams["axes.unicode_minus"] = False

    # --------------------------
    # Load & aggregate
    # --------------------------
    df = pd.read_csv(csv_path)
    require_cols(df, ["patient", "model", "p_value", "accuracy", "task"])
    df = df[df["task"] == args.task].copy()
    if df.empty:
        raise SystemExit(f"No rows for task='{args.task}' in {csv_path}")

    rows = []
    for (p, model), sub in df.groupby(["patient", "model"]):
        pvals = sub["p_value"].dropna().values
        fisher_p = combine_pvalues(pvals, method="fisher")[1] if len(pvals) else 1.0
        stouffer_p = combine_pvalues(pvals, method="stouffer")[1] if len(pvals) else 1.0
        rows.append({
            "patient": int(p),
            "model": model,
            "simes_p": simes_p(pvals),
            "hmp_p": hmp_p(pvals),
            "fisher_p": fisher_p,
            "stouffer_p": stouffer_p,
            "mean_acc": float(sub["accuracy"].mean())
        })
    agg = pd.DataFrame(rows).sort_values(["patient", "model"]).reset_index(drop=True)

    overall_rows = []
    for model, sub in agg.groupby("model"):
        fisher_simes = combine_pvalues(sub["simes_p"].values, method="fisher")[1]
        fisher_hmp   = combine_pvalues(sub["hmp_p"].values,   method="fisher")[1]
        overall_rows.append({
            "model": model,
            "Fisher_of_Simes": fisher_simes,
            "Fisher_of_HMP": fisher_hmp
        })
    overall_df = pd.DataFrame(overall_rows).set_index("model").sort_index()

    suffix = f"_{args.task}"
    agg_out_csv = outdir / f"agg_per_patient_model{suffix}.csv"
    overall_out_csv = outdir / f"overall_by_model{suffix}.csv"
    agg.to_csv(agg_out_csv, index=False)
    overall_df.to_csv(overall_out_csv)

    chance = 0.5 if args.task == "binary" else 0.25
    ylim_start = 0.475 if args.task == "binary" else 0.20

    # --------------------------
    # Fig 1 — heatmap
    # --------------------------
    heatmap_data = agg.pivot(index="patient", columns="model", values="simes_p").sort_index()
    combined_row = pd.Series(
        {col: combine_pvalues(heatmap_data[col].values, method="fisher")[1]
         for col in heatmap_data.columns},
        name="Combined (Fisher)"
    )
    heatmap_with_combined = pd.concat([heatmap_data, combined_row.to_frame().T])

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    hm = sns.heatmap(
        -np.log10(heatmap_with_combined.astype(float)),
        annot=heatmap_with_combined.applymap(lambda x: f"{x:.3g}"),
        fmt="", cmap="viridis", cbar_kws={'label': '-log10(p)'},
        ax=ax, linewidths=0.5, linecolor='white',
        annot_kws={"fontsize": 8}
    )
    ax.set_xlabel("model")
    ax.set_ylabel("patient")
    ax.set_title(f"Per-patient × classifier significance (Simes p) [{args.task}]")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.savefig(outdir / f"fig1_heatmap{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------
    # Fig 2 — overall bars
    # --------------------------
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    vals = -np.log10(overall_df["Fisher_of_Simes"])
    sns.barplot(x=vals.index, y=vals.values, ax=ax)
    ax.set_ylim(0, max(vals.max() * 1.1, 1))
    for i, (name, v) in enumerate(vals.items()):
        ax.text(i, v + (0.02 * vals.max()), f"p={10**(-v):.1e}",
                ha='center', va='bottom', fontsize=9, clip_on=False)
    ax.set_ylabel("-log10(p)")
    ax.set_xlabel("model")
    ax.set_title(f"Overall significance (Fisher of Simes) [{args.task}]")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    fig.savefig(outdir / f"fig2_global{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------
    # Fig 3 — accuracies (violin)
    # --------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.violinplot(x="model", y="accuracy", data=df, inner="box", cut=0, ax=ax)
    ax.axhline(chance, linestyle="--", label="Chance")
    ax.set_xlabel("model")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Per-channel accuracies distribution [{args.task}]")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.legend(frameon=True)
    fig.savefig(outdir / f"fig3_acc_distribution{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------
    # Fig 4 — per-patient means with stars
    # --------------------------
    sig_thresh = 0.05
    agg_plot = agg.copy()
    agg_plot["sig"] = agg_plot["simes_p"].apply(lambda p: "*" if p < sig_thresh else "")

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    g = sns.barplot(x="patient", y="mean_acc", hue="model", data=agg_plot, ax=ax)
    ax.axhline(chance, linestyle="--")
    ax.set_ylim(ylim_start, max(chance + 0.1, float(agg_plot["mean_acc"].max()) + 0.03))
    ax.set_xlabel("patient")
    ax.set_ylabel("mean accuracy")
    ax.set_title(f"Per-patient mean accuracies (stars = p<0.05 by Simes) [{args.task}]")
    # stars
    labels_sorted = agg_plot.sort_values(["patient", "model"])["sig"].tolist()
    idx = 0
    for container in ax.containers:
        lab_chunk = labels_sorted[idx:idx + len(container)]
        idx += len(container)
        ax.bar_label(container, labels=lab_chunk, padding=3, fontsize=9)
    ax.legend(title="model", loc="best", frameon=True)
    fig.savefig(outdir / f"fig4_patient_means{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved outputs to:", outdir)
    for p in [f"fig1_heatmap{suffix}.png", f"fig2_global{suffix}.png",
              f"fig3_acc_distribution{suffix}.png", f"fig4_patient_means{suffix}.png"]:
        print(" -", outdir / p)
    print(" -", agg_out_csv)
    print(" -", overall_out_csv)

if __name__ == "__main__":
    main()
