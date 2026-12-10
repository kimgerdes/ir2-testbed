import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for candidate in [HERE, HERE.parent, HERE.parent.parent.parent]:
    if (candidate / "testbed.py").is_file():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

import testbed


def mean_ci95(values: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    boots = np.random.default_rng(seed).choice(values, size=(10000, len(values))).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def summarize_by_type(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    slices = [("overall", df)] + [
        (t, df[df["question_type"] == t]) for t in ["text", "table", "figure"]
    ]
    rows = []
    for slice_name, sub in slices:
        for label, old_col, new_col in [
            ("Multivector", "nDCG@5 Multivector", "nDCG@5 Multivector (audited)"),
            ("BM25", "nDCG@5 BM25", "nDCG@5 BM25 (audited)"),
            ("Mean Pool", "nDCG@5 Mean Pool", "nDCG@5 Mean Pool (audited)"),
        ]:
            mean_aud, lo, hi = mean_ci95(sub[new_col].to_numpy(), seed=seed)
            row = {
                "Slice": slice_name,
                "N": len(sub),
                "Method": label,
                "Audited nDCG@5": round(mean_aud, 4),
                "95% CI Low": round(lo, 4),
                "95% CI High": round(hi, 4),
            }
            if old_col in sub.columns:
                row["Single-Gold nDCG@5"] = round(float(sub[old_col].mean()), 4)
            rows.append(row)
    cols = ["Slice", "N", "Method"]
    if rows and "Single-Gold nDCG@5" in rows[0]:
        cols.append("Single-Gold nDCG@5")
    cols += ["Audited nDCG@5", "95% CI Low", "95% CI High"]
    return pd.DataFrame(rows)[cols]


def paired_comparisons(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    slices = [("overall", df)] + [
        (t, df[df["question_type"] == t]) for t in ["text", "table", "figure"]
    ]
    rows = []
    for slice_name, sub in slices:
        mv = sub["nDCG@5 Multivector (audited)"].to_numpy()
        bm = sub["nDCG@5 BM25 (audited)"].to_numpy()
        mp = sub["nDCG@5 Mean Pool (audited)"].to_numpy()
        for comp, a, b in [
            ("Multivector - BM25", mv, bm),
            ("Multivector - Mean Pool", mv, mp),
            ("BM25 - Mean Pool", bm, mp),
        ]:
            res = testbed.compare(a, b, seed=seed)
            rows.append({
                "Slice": slice_name,
                "N": len(sub),
                "Comparison": comp,
                "Delta": res["delta"],
                "95% CI Low": res["ci95"][0],
                "95% CI High": res["ci95"][1],
                "Paired t p-value": round(res["p"], 4),
                "Sig (alpha=0.05)": "Yes" if res["p"] < 0.05 else "No (noise)",
            })
    return pd.DataFrame(rows)


def print_report(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "num_relevant_pages" in df.columns:
        added_count = int((df["num_relevant_pages"] - 1).sum())
        n_changed = int((df["num_relevant_pages"] > 1).sum())
        print(f"Blind audit: +{added_count} added relevant pages across {n_changed}/{len(df)} queries\n")

    summary_df = summarize_by_type(df, seed=seed)
    paired_df = paired_comparisons(df, seed=seed)

    print("=== MEAN nDCG@5 WITH 95% BOOTSTRAP CI (AUDITED) ===")
    for slice_name, grp in summary_df.groupby("Slice", sort=False):
        n = int(grp["N"].iloc[0])
        print(f"\n[{slice_name.upper()} (n={n})]")
        for _, r in grp.iterrows():
            print(
                f"  {r['Method']:12s}: {r['Audited nDCG@5']:.4f}  "
                f"95% CI [{r['95% CI Low']:.4f}, {r['95% CI High']:.4f}]"
            )

    print("\n=== PAIRED COMPARISONS VIA testbed.compare(a, b, seed=0) ===")
    for slice_name, grp in paired_df.groupby("Slice", sort=False):
        n = int(grp["N"].iloc[0])
        print(f"\n[{slice_name.upper()} (n={n})]")
        for _, r in grp.iterrows():
            sig = "SIG" if r["Sig (alpha=0.05)"] == "Yes" else "NS"
            print(
                f"  {r['Comparison']:23s}: delta={r['Delta']:+.4f}  "
                f"95% CI [{r['95% CI Low']}, {r['95% CI High']}]  "
                f"p={r['Paired t p-value']:.4f}  [{sig}]"
            )

    return summary_df, paired_df


if __name__ == "__main__":
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "queries_audited.csv"
    print_report(pd.read_csv(csv_path))
