import argparse
import math
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def parse_models_arg(s):
    if not s:
        return None
    parts = [t.strip() for t in s.split(",") if t.strip()]
    return parts or None

def weight_from_p(p, base=0.5, slope=0.1, cap=0.8):
    """Gentle upweighting for smaller p; clipped to [0, cap]."""
    try:
        p = float(p)
    except Exception:
        return 0.0
    if not math.isfinite(p) or p <= 0:
        p = 1e-12
    w = base + slope * (-math.log10(p))
    return float(min(cap, max(0.0, w)))

def find_importance_csv(out_root: Path, pid: int, model: str, channel: str):
    """
    Search under out_root for directories like:
      p{pid}_*/model={model}/channel={channel}/feature_importance.csv
    If multiple matches, return the most recent (by mtime).
    """
    pattern = f"p{pid}_*/model={model}/channel={channel}/feature_importance.csv"
    hits = list(out_root.glob(pattern))
    if not hits:
        # try broader recursive search (slower but robust)
        hits = list(out_root.glob(f"**/model={model}/channel={channel}/feature_importance.csv"))
        hits = [h for h in hits if h.as_posix().split("/")[-4].startswith(f"p{pid}_")]
    if not hits:
        return None
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0]

def read_importance_csv(path: Path):
    """
    Returns a Series mapping feature->importance. Accepts files saved as
    a 1-col CSV with feature names as the index or as two columns.
    """
    try:
        df = pd.read_csv(path, index_col=0)
        if df.shape[1] == 0:
            # maybe it lost header; try without index
            df = pd.read_csv(path, header=None, names=["feature","importance"])
            s = pd.Series(df["importance"].values, index=df["feature"].values, dtype=float)
        else:
            col = df.columns[0]
            s = df[col].astype(float)
            s.index = s.index.astype(str)
        # Make non-negative and L1-normalize for comparability across models
        s = s.abs()
        total = float(s.sum())
        if total > 0:
            s = s / total
        return s
    except Exception as e:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="Folder with per-patient outputs and summary CSV.")
    ap.add_argument("--summary_filename", default="summary_all_patients.csv",
                    help="Filename of the cross-patient summary CSV in out_root.")
    ap.add_argument("--alpha", type=float, default=0.05, help="Significance threshold on p_value.")
    ap.add_argument("--base", type=float, default=0.5, help="Base weight at p≈0.05.")
    ap.add_argument("--slope", type=float, default=0.1, help="Slope for -log10(p).")
    ap.add_argument("--cap", type=float, default=0.8, help="Max weight cap.")
    ap.add_argument("--min_n_test", type=int, default=10, help="Minimum test samples to include a row.")
    ap.add_argument("--models", type=str, default="", help="Optional comma list to restrict models.")
    args = ap.parse_args()

    out_root = Path(args.out_root).expanduser().resolve()

    # Locate summary file
    summary_path = out_root / args.summary_filename
    if not summary_path.exists():
        # fallback to alternate common names
        for alt in ["summary_all_patients.csv", "all_patients_summary.csv", "summary.csv"]:
            if (out_root / alt).exists():
                summary_path = out_root / alt
                break
    if not summary_path.exists():
        raise SystemExit(f"Summary CSV not found in {out_root}. Tried: {args.summary_filename}, summary_all_patients.csv, all_patients_summary.csv, summary.csv")

    summary = pd.read_csv(summary_path)
    required_cols = {"patient","model","channel","p_value"}
    missing = required_cols - set(summary.columns)
    if missing:
        raise SystemExit(f"Summary CSV missing columns: {missing}. Found: {summary.columns.tolist()}")

    # Filter by significance and minimum test size
    df = summary.copy()
    df = df[np.isfinite(df["p_value"]) & (df["p_value"] < args.alpha)]
    if "n_test" in df.columns:
        df = df[df["n_test"] >= args.min_n_test]
    if args.models:
        allow = set(parse_models_arg(args.models))
        df = df[df["model"].isin(allow)]

    if df.empty:
        raise SystemExit("No significant rows after filtering. Consider relaxing --alpha or --min_n_test.")

    # Aggregate
    agg_scores = {}
    agg_counts = {}
    agg_wsum = {}

    missing_files = []
    for _, row in df.iterrows():
        pid = int(row["patient"])
        model = str(row["model"])
        channel = str(row["channel"])
        p = float(row["p_value"])
        w = weight_from_p(p, base=args.base, slope=args.slope, cap=args.cap)

        imp_path = find_importance_csv(out_root, pid, model, channel)
        if imp_path is None:
            missing_files.append((pid, model, channel))
            continue
        s = read_importance_csv(imp_path)
        if s is None or s.empty:
            missing_files.append((pid, model, channel))
            continue

        # Weighted accumulation
        for feat, val in s.items():
            agg_scores[feat] = agg_scores.get(feat, 0.0) + w * float(val)
            agg_counts[feat] = agg_counts.get(feat, 0) + 1
            agg_wsum[feat] = agg_wsum.get(feat, 0.0) + w

    if not agg_scores:
        raise SystemExit("No feature importances could be aggregated (files missing?).")

    out = pd.DataFrame({
        "feature": list(agg_scores.keys()),
        "score": list(agg_scores.values()),
        "count": [agg_counts[f] for f in agg_scores.keys()],
        "sum_weight": [agg_wsum[f] for f in agg_scores.keys()]
    })
    out["avg_weight"] = out["sum_weight"] / out["count"]
    out = out.sort_values("score", ascending=False).reset_index(drop=True)

    # Save table
    out_csv = out_root / "global_feature_ranking.csv"
    out.to_csv(out_csv, index=False)

    # Plot top-20
    top = out.head(20)
    plt.figure(figsize=(8, 5))
    plt.barh(top["feature"][::-1], top["score"][::-1])
    plt.xlabel("Weighted importance (aggregated)")
    plt.title("Top 20 features (weighted by significance)")
    plt.tight_layout()
    plt.savefig(out_root / "global_feature_top20.png", dpi=150)
    plt.close()

    # Write a small report
    report = {
        "summary_csv_used": str(summary_path),
        "n_significant_rows": int(len(df)),
        "alpha": float(args.alpha),
        "weighting": {"base": float(args.base), "slope": float(args.slope), "cap": float(args.cap)},
        "missing_importance_files": missing_files[:10]  # show at most 10
    }
    (out_root / "global_feature_report.json").write_text(json.dumps(report, indent=2))

    print(f"Done. Wrote:\n - {out_csv}\n - {out_root/'global_feature_top20.png'}\n - {out_root/'global_feature_report.json'}")

if __name__ == "__main__":
    main()