from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, median_abs_deviation


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "secom_uci"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_SEED = 42

FEATURE_PATH = RAW_DIR / "secom.data"
LABEL_PATH = RAW_DIR / "secom_labels.data"
NAMES_PATH = RAW_DIR / "secom.names"


def ensure_dirs() -> None:
    for path in (PROCESSED_DIR, REPORTS_DIR, TABLES_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_csv(df: pd.DataFrame, name: str) -> None:
    path = TABLES_DIR / name
    content = df.to_csv(index=False).encode("utf-8-sig")
    if path.exists() and path.read_bytes() == content:
        return
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_bytes(content)
    temp_path.replace(path)


def save_empty_or_rows(rows: list[dict], columns: list[str], name: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=columns)
    save_csv(df, name)
    return df


def pct(x: float, digits: int = 2) -> str:
    if pd.isna(x):
        return "không xác định"
    return f"{100 * x:.{digits}f}%"


def fmt_num(x: float | int, digits: int = 3) -> str:
    if pd.isna(x):
        return "NA"
    if isinstance(x, (int, np.integer)) or float(x).is_integer():
        return f"{int(x):,}"
    return f"{float(x):,.{digits}f}"


def markdown_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    view = df[columns].copy() if columns else df.copy()
    headers = [str(c).replace("|", "\\|") for c in view.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in view.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if pd.isna(value):
                text = "NA"
            elif isinstance(value, (float, np.floating)):
                text = f"{value:.4f}"
            else:
                text = str(value)
            cells.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bh_fdr(pvalues: pd.Series) -> pd.Series:
    values = pvalues.to_numpy(dtype=float)
    result = np.full(values.shape, np.nan)
    mask = np.isfinite(values)
    valid = values[mask]
    if valid.size == 0:
        return pd.Series(result, index=pvalues.index)
    order = np.argsort(valid)
    ranked = valid[order]
    adjusted = ranked * valid.size / np.arange(1, valid.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    result[mask] = restored
    return pd.Series(result, index=pvalues.index)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    x = pd.read_csv(FEATURE_PATH, sep=r"\s+", header=None, na_values=["NaN"])
    x.columns = [f"feature_{i:03d}" for i in range(x.shape[1])]

    labels = pd.read_csv(
        LABEL_PATH,
        sep=r"\s+",
        header=None,
        names=["label_raw", "timestamp_raw"],
        quotechar='"',
    )
    y_raw = pd.to_numeric(labels["label_raw"], errors="coerce")
    timestamp = pd.to_datetime(
        labels["timestamp_raw"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
    )
    y = y_raw.map({-1: 0, 1: 1}).astype("Int64")
    return x, labels, y_raw, timestamp.to_frame(name="timestamp")["timestamp"].rename(None), y


def duplicate_feature_pairs(x: pd.DataFrame) -> pd.DataFrame:
    # Hash columns first, then verify equality including NaN to avoid hash collisions.
    buckets: dict[str, list[str]] = {}
    for col in x.columns:
        hashed = pd.util.hash_pandas_object(x[col], index=False).values.tobytes()
        key = hashlib.sha256(hashed).hexdigest()
        buckets.setdefault(key, []).append(col)
    rows: list[dict] = []
    for cols in buckets.values():
        if len(cols) < 2:
            continue
        canonical = cols[0]
        for candidate in cols[1:]:
            if x[canonical].equals(x[candidate]):
                rows.append(
                    {
                        "canonical_feature": canonical,
                        "duplicate_feature": candidate,
                        "decision": "remove_duplicate_feature_in_structural_clean",
                    }
                )
    return pd.DataFrame(
        rows,
        columns=["canonical_feature", "duplicate_feature", "decision"],
    )


def build_correlation_groups(pairs: pd.DataFrame, thresholds: tuple[float, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_rows: list[dict] = []
    summary_rows: list[dict] = []
    for threshold in thresholds:
        edges = pairs.loc[pairs["abs_correlation"] > threshold, ["feature_1", "feature_2"]]
        features = sorted(set(edges["feature_1"]).union(edges["feature_2"]))
        parent = {f: f for f in features}

        def find(a: str) -> str:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        for a, b in edges.itertuples(index=False, name=None):
            union(a, b)
        groups: dict[str, list[str]] = {}
        for feature in features:
            groups.setdefault(find(feature), []).append(feature)
        ordered_groups = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
        for group_index, group in enumerate(ordered_groups, start=1):
            group_id = f"corr_{str(threshold).replace('.', '_')}_g{group_index:03d}"
            for feature in group:
                all_rows.append(
                    {
                        "threshold": threshold,
                        "group_id": group_id,
                        "group_size": len(group),
                        "feature": feature,
                    }
                )
        summary_rows.append(
            {
                "absolute_correlation_threshold": threshold,
                "pair_count": len(edges),
                "group_count": len(ordered_groups),
                "features_in_groups": len(features),
                "largest_group_size": max((len(g) for g in ordered_groups), default=0),
            }
        )
    return pd.DataFrame(all_rows), pd.DataFrame(summary_rows)


def plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close()


def make_plots(
    x: pd.DataFrame,
    y: pd.Series,
    timestamp: pd.Series,
    missing_by_feature: pd.DataFrame,
    missing_by_row: pd.DataFrame,
    near_constant: pd.DataFrame,
    feature_stats: pd.DataFrame,
    corr_pairs: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    corr_groups: pd.DataFrame,
    monthly: pd.DataFrame,
    representative: list[str],
    outlier_by_row: pd.DataFrame,
) -> None:
    plot_style()

    counts = y.value_counts().reindex([0, 1], fill_value=0)
    plt.figure(figsize=(6, 4))
    bars = plt.bar(["Pass (0)", "Fail (1)"], counts.values, color=["#4C78A8", "#E45756"])
    plt.title("Phân bố nhãn SECOM")
    plt.ylabel("Số mẫu")
    for b, v in zip(bars, counts.values):
        plt.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.2%})", ha="center", va="bottom")
    savefig("01_label_distribution.png")

    plt.figure(figsize=(7, 4))
    plt.hist(missing_by_feature["missing_ratio"].dropna() * 100, bins=np.arange(0, 101, 5), color="#4C78A8", edgecolor="white")
    plt.title("Phân bố tỷ lệ thiếu theo feature")
    plt.xlabel("Tỷ lệ thiếu (%)")
    plt.ylabel("Số feature")
    savefig("02_missing_ratio_by_feature_distribution.png")

    top_missing = missing_by_feature.nlargest(20, "missing_ratio").sort_values("missing_ratio")
    plt.figure(figsize=(8, 6))
    plt.barh(top_missing["feature"], top_missing["missing_ratio"] * 100, color="#F58518")
    plt.title("20 feature có tỷ lệ thiếu cao nhất")
    plt.xlabel("Tỷ lệ thiếu (%)")
    savefig("03_top_missing_features.png")

    plt.figure(figsize=(7, 4))
    plt.hist(missing_by_row["missing_ratio"] * 100, bins=30, color="#54A24B", edgecolor="white")
    plt.title("Phân bố tỷ lệ thiếu theo mẫu")
    plt.xlabel("Tỷ lệ feature bị thiếu trong một mẫu (%)")
    plt.ylabel("Số mẫu")
    savefig("04_missing_ratio_by_row_distribution.png")

    vals = [
        missing_by_row.loc[missing_by_row["label"] == 0, "missing_ratio"].to_numpy() * 100,
        missing_by_row.loc[missing_by_row["label"] == 1, "missing_ratio"].to_numpy() * 100,
    ]
    plt.figure(figsize=(6, 4))
    plt.boxplot(vals, tick_labels=["Pass", "Fail"], showfliers=True)
    plt.title("Missingness theo lớp")
    plt.ylabel("Tỷ lệ feature bị thiếu trên mẫu (%)")
    savefig("05_missingness_by_class.png")

    dominance = near_constant.drop_duplicates("feature")["dominant_ratio_valid"].dropna() * 100
    plt.figure(figsize=(7, 4))
    plt.hist(dominance, bins=np.linspace(90, 100, 21), color="#B279A2", edgecolor="white")
    plt.axvline(95, color="#E45756", linestyle="--", label="95%")
    plt.axvline(99, color="#F58518", linestyle="--", label="99%")
    plt.axvline(99.5, color="#54A24B", linestyle="--", label="99,5%")
    plt.title("Mức độ gần hằng của các feature được gắn cờ")
    plt.xlabel("Tỷ lệ giá trị phổ biến nhất trên dữ liệu hợp lệ (%)")
    plt.ylabel("Số feature")
    plt.legend()
    savefig("06_near_constant_distribution.png")

    if representative:
        n = len(representative)
        fig, axes = plt.subplots(math.ceil(n / 2), 2, figsize=(10, 3.2 * math.ceil(n / 2)))
        axes = np.atleast_1d(axes).ravel()
        for ax, feature in zip(axes, representative):
            for label, color, name in [(0, "#4C78A8", "Pass"), (1, "#E45756", "Fail")]:
                values = x.loc[y == label, feature].dropna()
                if len(values):
                    ax.hist(values, bins=25, alpha=0.55, density=True, color=color, label=name)
            ax.set_title(feature)
            ax.set_xlabel("Giá trị")
            ax.set_ylabel("Mật độ")
            ax.legend()
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle("Phân phối một số feature đại diện theo lớp", y=1.01, fontsize=12)
        savefig("07_representative_feature_distributions.png")

        fig, axes = plt.subplots(math.ceil(n / 2), 2, figsize=(10, 3.2 * math.ceil(n / 2)))
        axes = np.atleast_1d(axes).ravel()
        for ax, feature in zip(axes, representative):
            vals = [x.loc[y == 0, feature].dropna().to_numpy(), x.loc[y == 1, feature].dropna().to_numpy()]
            ax.boxplot(vals, tick_labels=["Pass", "Fail"], showfliers=False)
            ax.set_title(f"{feature} (không vẽ điểm ngoại lệ)")
            ax.set_ylabel("Giá trị")
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle("Boxplot feature đại diện theo lớp", y=1.01, fontsize=12)
        savefig("08_representative_feature_boxplots.png")

    top_corr = corr_pairs.head(20).iloc[::-1]
    plt.figure(figsize=(8, 6))
    if len(top_corr):
        labels = top_corr["feature_1"] + " / " + top_corr["feature_2"]
        plt.barh(labels, top_corr["abs_correlation"], color="#4C78A8")
        plt.xlim(0.85, 1.005)
    else:
        plt.text(0.5, 0.5, "Không có cặp tương quan cao", ha="center", va="center")
    plt.title("Các cặp feature có |tương quan| cao nhất")
    plt.xlabel("|Hệ số tương quan Pearson|")
    savefig("09_top_high_correlations.png")

    if len(monthly):
        plt.figure(figsize=(9, 4))
        plt.plot(monthly["period"], monthly["fail_ratio"] * 100, marker="o", color="#E45756")
        plt.title("Tỷ lệ fail theo tháng")
        plt.xlabel("Tháng")
        plt.ylabel("Tỷ lệ fail (%)")
        plt.xticks(rotation=45, ha="right")
        savefig("10_fail_rate_over_time.png")

        plt.figure(figsize=(9, 4))
        plt.plot(monthly["period"], monthly["mean_missing_ratio"] * 100, marker="o", color="#F58518")
        plt.title("Tỷ lệ thiếu trung bình theo tháng")
        plt.xlabel("Tháng")
        plt.ylabel("Tỷ lệ feature thiếu trung bình trên mẫu (%)")
        plt.xticks(rotation=45, ha="right")
        savefig("11_missingness_over_time.png")

    corr_values = corr_pairs.attrs.get("all_abs_corr_values", np.array([]))
    plt.figure(figsize=(7, 4))
    if len(corr_values):
        plt.hist(corr_values, bins=50, color="#72B7B2", edgecolor="white")
    plt.title("Phân bố |tương quan| giữa các cặp feature")
    plt.xlabel("|Hệ số tương quan Pearson|")
    plt.ylabel("Số cặp")
    savefig("12_correlation_distribution.png")

    plt.figure(figsize=(6, 4))
    out_vals = [
        outlier_by_row.loc[outlier_by_row["label"] == 0, "iqr_outlier_count"].to_numpy(),
        outlier_by_row.loc[outlier_by_row["label"] == 1, "iqr_outlier_count"].to_numpy(),
    ]
    plt.boxplot(out_vals, tick_labels=["Pass", "Fail"], showfliers=True)
    plt.title("Số outlier IQR trên mỗi mẫu theo lớp")
    plt.ylabel("Số feature bị gắn cờ outlier")
    savefig("13_outlier_count_by_class.png")

    plt.figure(figsize=(8, 7))
    if len(corr_groups):
        selected = pd.DataFrame()
        selected_threshold = None
        # Use the largest 0.90-connected group for a more informative heatmap than
        # a nearly solid block of >0.99 correlations.
        for threshold in (0.90,):
            candidate = corr_groups[corr_groups["threshold"] == threshold]
            if len(candidate):
                largest_group = candidate.sort_values(
                    ["group_size", "group_id"], ascending=[False, True]
                )["group_id"].iloc[0]
                selected = candidate[candidate["group_id"] == largest_group].head(15)
                selected_threshold = threshold
                break
        features = selected["feature"].tolist()
        matrix = corr_matrix.loc[features, features]
        im = plt.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04, label="Tương quan Pearson")
        plt.xticks(range(len(features)), features, rotation=90)
        plt.yticks(range(len(features)), features)
        plt.title(f"Heatmap nhóm tương quan đại diện (|r| > {selected_threshold:.2f})")
    else:
        plt.text(0.5, 0.5, "Không có nhóm tương quan cao", ha="center", va="center")
        plt.axis("off")
    savefig("14_representative_correlation_heatmap.png")


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    np.random.seed(RANDOM_SEED)
    ensure_dirs()

    required = [FEATURE_PATH, LABEL_PATH, NAMES_PATH]
    missing_files = [str(p) for p in required if not p.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing required raw files: {missing_files}")

    file_inventory = pd.DataFrame(
        [
            {
                "file": p.name,
                "role": {
                    "secom.data": "590 anonymous numeric sensor features; one sample per row",
                    "secom_labels.data": "raw label (-1 pass, 1 fail) and quoted timestamp",
                    "secom.names": "official dataset documentation and provenance",
                }[p.name],
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
            for p in required
        ]
    )
    save_csv(file_inventory, "file_inventory.csv")

    x, labels, y_raw, timestamp, y = load_raw()
    n_raw, p_raw = x.shape
    if len(labels) != n_raw:
        raise ValueError(f"Feature rows ({n_raw}) and label rows ({len(labels)}) differ")

    invalid_label = y.isna()
    valid_rows = ~invalid_label
    x = x.loc[valid_rows].reset_index(drop=True)
    y_raw = y_raw.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].astype(int).reset_index(drop=True)
    timestamp = timestamp.loc[valid_rows].reset_index(drop=True)
    sample_id = pd.Series(np.arange(len(x)), name="sample_id")

    inf_mask = np.isinf(x.to_numpy(dtype=float))
    inf_count = int(inf_mask.sum())
    x = x.replace([np.inf, -np.inf], np.nan)

    missing_count = x.isna().sum()
    valid_count = x.notna().sum()
    unique_valid = x.nunique(dropna=True)
    all_missing_cols = unique_valid[unique_valid == 0].index.tolist()
    constant_cols = unique_valid[unique_valid == 1].index.tolist()
    constant_nonmissing_cols = [c for c in constant_cols if c not in all_missing_cols]

    constant_rows = []
    for col in all_missing_cols:
        constant_rows.append({"feature": col, "type": "all_missing", "unique_valid": 0, "constant_value": np.nan, "decision": "remove"})
    for col in constant_nonmissing_cols:
        value = x[col].dropna().iloc[0] if x[col].notna().any() else np.nan
        constant_rows.append({"feature": col, "type": "constant", "unique_valid": 1, "constant_value": value, "decision": "remove"})
    constant_df = pd.DataFrame(constant_rows, columns=["feature", "type", "unique_valid", "constant_value", "decision"])
    save_csv(constant_df, "constant_features.csv")

    # Duplicate rows: full record includes timestamp and label. Feature-identical records are also audited separately.
    row_audit = x.copy()
    row_audit.insert(0, "label", y)
    row_audit.insert(0, "timestamp", timestamp)
    full_dup_mask = row_audit.duplicated(keep=False)
    full_dup_groups = pd.util.hash_pandas_object(row_audit, index=False).astype(str)
    duplicate_rows_records = []
    for idx in np.flatnonzero(full_dup_mask.to_numpy()):
        duplicate_rows_records.append(
            {
                "sample_id": int(sample_id.iloc[idx]),
                "duplicate_type": "full_record_including_timestamp_and_label",
                "group_hash": full_dup_groups.iloc[idx],
                "label": int(y.iloc[idx]),
                "timestamp": timestamp.iloc[idx],
                "decision": "remove_all_but_first_if_present",
            }
        )

    feature_hash = pd.util.hash_pandas_object(x, index=False)
    same_feature_mask = feature_hash.duplicated(keep=False)
    for idx in np.flatnonzero(same_feature_mask.to_numpy()):
        duplicate_rows_records.append(
            {
                "sample_id": int(sample_id.iloc[idx]),
                "duplicate_type": "identical_features",
                "group_hash": str(feature_hash.iloc[idx]),
                "label": int(y.iloc[idx]),
                "timestamp": timestamp.iloc[idx],
                "decision": "preserve_unless_full_record_duplicate",
            }
        )
    duplicate_rows = pd.DataFrame(
        duplicate_rows_records,
        columns=["sample_id", "duplicate_type", "group_hash", "label", "timestamp", "decision"],
    )
    save_csv(duplicate_rows, "duplicate_rows.csv")

    conflict_groups = 0
    conflict_samples = 0
    if same_feature_mask.any():
        tmp = pd.DataFrame({"hash": feature_hash[same_feature_mask], "label": y[same_feature_mask]})
        conflict_hashes = tmp.groupby("hash")["label"].nunique()
        bad_hashes = conflict_hashes[conflict_hashes > 1].index
        conflict_groups = len(bad_hashes)
        conflict_samples = int(tmp["hash"].isin(bad_hashes).sum())

    duplicate_features = duplicate_feature_pairs(x.drop(columns=all_missing_cols + constant_nonmissing_cols))
    save_csv(duplicate_features, "duplicate_features.csv")
    duplicate_feature_cols = duplicate_features["duplicate_feature"].tolist()

    dominant_ratio = pd.Series(index=x.columns, dtype=float)
    dominant_value = pd.Series(index=x.columns, dtype=float)
    for col in x.columns:
        vc = x[col].value_counts(dropna=True)
        if len(vc):
            dominant_ratio[col] = vc.iloc[0] / valid_count[col]
            dominant_value[col] = vc.index[0]
    near_rows = []
    for threshold in (0.95, 0.99, 0.995):
        cols = dominant_ratio[(dominant_ratio >= threshold) & (unique_valid > 1)].index
        for col in cols:
            near_rows.append(
                {
                    "feature": col,
                    "threshold": threshold,
                    "dominant_value": dominant_value[col],
                    "dominant_count": int(round(dominant_ratio[col] * valid_count[col])),
                    "dominant_ratio_valid": dominant_ratio[col],
                    "valid_count": int(valid_count[col]),
                    "decision": "preserve; validate VarianceThreshold inside CV pipeline",
                }
            )
    near_constant_df = pd.DataFrame(
        near_rows,
        columns=["feature", "threshold", "dominant_value", "dominant_count", "dominant_ratio_valid", "valid_count", "decision"],
    )
    save_csv(near_constant_df, "near_constant_features.csv")

    missing_by_feature = pd.DataFrame(
        {
            "feature": x.columns,
            "missing_count": missing_count.values,
            "missing_ratio": (missing_count / len(x)).values,
            "valid_count": valid_count.values,
            "unique_valid": unique_valid.values,
            "mean_valid": x.mean(skipna=True).values,
            "median_valid": x.median(skipna=True).values,
            "std_valid": x.std(skipna=True).values,
        }
    )
    bins = [-1e-12, 0.05, 0.20, 0.50, 0.999999, 1.000001]
    labels_missing = ["0-5%", "5-20%", "20-50%", ">50%", "100%"]
    missing_by_feature["missing_group"] = pd.cut(
        missing_by_feature["missing_ratio"], bins=bins, labels=labels_missing, include_lowest=True, right=True
    ).astype(str)

    assoc_rows = []
    for col in x.columns:
        miss = x[col].isna()
        pass_rate = miss[y == 0].mean()
        fail_rate = miss[y == 1].mean()
        table = pd.crosstab(y, miss).reindex(index=[0, 1], columns=[False, True], fill_value=0)
        try:
            _, pvalue, _, _ = chi2_contingency(table, correction=False)
        except ValueError:
            pvalue = np.nan
        assoc_rows.append(
            {
                "feature": col,
                "missing_ratio_pass": pass_rate,
                "missing_ratio_fail": fail_rate,
                "difference_fail_minus_pass": fail_rate - pass_rate,
                "abs_difference": abs(fail_rate - pass_rate),
                "chi_square_pvalue_exploratory": pvalue,
            }
        )
    missing_assoc = pd.DataFrame(assoc_rows)
    missing_assoc["fdr_bh_exploratory"] = bh_fdr(missing_assoc["chi_square_pvalue_exploratory"])
    missing_assoc["descriptive_only_not_for_global_feature_selection"] = True
    missing_assoc = missing_assoc.sort_values(["abs_difference", "feature"], ascending=[False, True])
    save_csv(missing_assoc, "missing_indicator_label_association.csv")
    missing_by_feature = missing_by_feature.merge(
        missing_assoc[["feature", "missing_ratio_pass", "missing_ratio_fail", "difference_fail_minus_pass"]], on="feature", how="left"
    )
    save_csv(missing_by_feature, "missing_by_feature.csv")

    missing_by_row = pd.DataFrame(
        {
            "sample_id": sample_id,
            "timestamp": timestamp,
            "label": y,
            "missing_count": x.isna().sum(axis=1),
            "missing_ratio": x.isna().mean(axis=1),
        }
    )
    save_csv(missing_by_row, "missing_by_row.csv")

    row_missing_scenarios = pd.DataFrame(
        [
            {
                "row_missing_threshold": t,
                "samples_at_or_above": int((missing_by_row["missing_ratio"] >= t).sum()),
                "ratio_of_samples": float((missing_by_row["missing_ratio"] >= t).mean()),
                "decision": "do_not_remove_in_EDA; review as baseline hypothesis",
            }
            for t in (0.30, 0.50, 0.70, 0.90)
        ]
    )
    save_csv(row_missing_scenarios, "row_missing_threshold_scenarios.csv")

    quantiles = x.quantile([0.01, 0.25, 0.50, 0.75, 0.99])
    q1 = quantiles.loc[0.25]
    q3 = quantiles.loc[0.75]
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_outlier_mask = x.lt(lower, axis=1) | x.gt(upper, axis=1)
    iqr_outlier_mask.loc[:, iqr.eq(0)] = False
    iqr_outlier_count = iqr_outlier_mask.sum()

    robust_rows = []
    robust_mask = pd.DataFrame(False, index=x.index, columns=x.columns)
    for col in x.columns:
        values = x[col]
        med = values.median()
        mad = median_abs_deviation(values.dropna(), scale="normal", nan_policy="omit") if values.notna().any() else np.nan
        if np.isfinite(mad) and mad > 0:
            robust_z = (values - med).abs() / mad
            robust_mask[col] = robust_z > 3.5
            robust_count = int((robust_z > 3.5).sum())
        else:
            robust_count = 0
        robust_rows.append(robust_count)

    stats_rows = []
    for col in x.columns:
        s = x[col]
        valid = s.dropna()
        col_iqr = iqr[col]
        stats_rows.append(
            {
                "feature": col,
                "valid_count": int(valid_count[col]),
                "unique_valid": int(unique_valid[col]),
                "mean": valid.mean() if len(valid) else np.nan,
                "median": valid.median() if len(valid) else np.nan,
                "std": valid.std() if len(valid) else np.nan,
                "variance": valid.var() if len(valid) else np.nan,
                "min": valid.min() if len(valid) else np.nan,
                "p01": quantiles.loc[0.01, col],
                "p25": q1[col],
                "p50": quantiles.loc[0.50, col],
                "p75": q3[col],
                "p99": quantiles.loc[0.99, col],
                "max": valid.max() if len(valid) else np.nan,
                "iqr": col_iqr,
                "skewness": valid.skew() if len(valid) >= 3 else np.nan,
                "zero_ratio_valid": float((valid == 0).mean()) if len(valid) else np.nan,
                "missing_ratio": float(s.isna().mean()),
                "iqr_outlier_count": int(iqr_outlier_count[col]),
                "iqr_outlier_ratio_valid": float(iqr_outlier_count[col] / len(valid)) if len(valid) else np.nan,
                "robust_z_outlier_count": int(robust_rows[len(stats_rows)]),
            }
        )
    feature_stats = pd.DataFrame(stats_rows)
    save_csv(feature_stats, "feature_statistics.csv")

    outlier_summary = feature_stats[
        ["feature", "valid_count", "iqr_outlier_count", "iqr_outlier_ratio_valid", "robust_z_outlier_count"]
    ].copy()
    pass_counts = iqr_outlier_mask.loc[y == 0].sum()
    fail_counts = iqr_outlier_mask.loc[y == 1].sum()
    outlier_summary["iqr_outlier_count_pass"] = outlier_summary["feature"].map(pass_counts)
    outlier_summary["iqr_outlier_count_fail"] = outlier_summary["feature"].map(fail_counts)
    outlier_summary["iqr_outlier_ratio_pass_cells"] = outlier_summary["iqr_outlier_count_pass"] / ((y == 0).sum())
    outlier_summary["iqr_outlier_ratio_fail_cells"] = outlier_summary["iqr_outlier_count_fail"] / ((y == 1).sum())
    outlier_summary["decision"] = "preserve; compare keep/RobustScaler/train-fold clipping later"
    save_csv(outlier_summary, "outlier_summary.csv")

    outlier_by_row = pd.DataFrame(
        {
            "sample_id": sample_id,
            "label": y,
            "iqr_outlier_count": iqr_outlier_mask.sum(axis=1),
            "robust_z_outlier_count": robust_mask.sum(axis=1),
        }
    )
    save_csv(outlier_by_row, "outlier_by_row.csv")

    # Correlation is descriptive only. Pairwise-complete Pearson avoids fitting a global imputer.
    corr_input = x.drop(columns=all_missing_cols + constant_nonmissing_cols)
    corr = corr_input.corr(method="pearson", min_periods=30)
    upper_mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper_mask).stack().reset_index()
    pairs.columns = ["feature_1", "feature_2", "correlation"]
    pairs["abs_correlation"] = pairs["correlation"].abs()
    all_abs_corr_values = pairs["abs_correlation"].dropna().to_numpy()
    corr_pairs = pairs[pairs["abs_correlation"] > 0.90].sort_values("abs_correlation", ascending=False).reset_index(drop=True)
    corr_pairs["above_0_90"] = corr_pairs["abs_correlation"] > 0.90
    corr_pairs["above_0_95"] = corr_pairs["abs_correlation"] > 0.95
    corr_pairs["above_0_99"] = corr_pairs["abs_correlation"] > 0.99
    corr_pairs["decision"] = "preserve; correlation pruning must be fit inside training fold"
    corr_pairs.attrs["all_abs_corr_values"] = all_abs_corr_values
    save_csv(corr_pairs, "highly_correlated_pairs.csv")
    corr_groups, corr_threshold_summary = build_correlation_groups(pairs, (0.90, 0.95, 0.99))
    save_csv(corr_groups, "correlation_groups.csv")
    save_csv(corr_threshold_summary, "correlation_threshold_summary.csv")
    corr_group_counts = corr_threshold_summary.set_index("absolute_correlation_threshold")["group_count"].to_dict()

    ts_valid = timestamp.notna()
    ts_sorted = timestamp[ts_valid].is_monotonic_increasing
    timestamp_duplicates = int(timestamp[ts_valid].duplicated(keep=False).sum())
    time_diffs = timestamp[ts_valid].sort_values().diff().dropna().dt.total_seconds() / 60
    ts_summary = pd.DataFrame(
        [
            {"metric": "timestamp_valid", "value": int(ts_valid.sum())},
            {"metric": "timestamp_missing_or_invalid", "value": int((~ts_valid).sum())},
            {"metric": "timestamp_min", "value": timestamp.min()},
            {"metric": "timestamp_max", "value": timestamp.max()},
            {"metric": "ordered_in_file", "value": bool(ts_sorted)},
            {"metric": "samples_with_duplicated_timestamp", "value": timestamp_duplicates},
            {"metric": "median_gap_minutes_sorted", "value": time_diffs.median() if len(time_diffs) else np.nan},
            {"metric": "max_gap_minutes_sorted", "value": time_diffs.max() if len(time_diffs) else np.nan},
        ]
    )
    save_csv(ts_summary, "timestamp_summary.csv")

    temporal = pd.DataFrame(
        {"timestamp": timestamp, "label": y, "missing_ratio": missing_by_row["missing_ratio"]}
    ).dropna(subset=["timestamp"])
    temporal["period"] = temporal["timestamp"].dt.to_period("M").astype(str)
    monthly = (
        temporal.groupby("period", as_index=False)
        .agg(sample_count=("label", "size"), fail_count=("label", "sum"), fail_ratio=("label", "mean"), mean_missing_ratio=("missing_ratio", "mean"))
    )
    save_csv(monthly, "missing_and_fail_by_time.csv")

    class_counts = y.value_counts().reindex([0, 1], fill_value=0)
    label_distribution = pd.DataFrame(
        {
            "label": [0, 1],
            "class_name": ["pass", "fail"],
            "count": [class_counts[0], class_counts[1]],
            "ratio": [class_counts[0] / len(y), class_counts[1] / len(y)],
        }
    )
    save_csv(label_distribution, "label_distribution.csv")

    # Descriptive pass/fail comparisons, explicitly not a global feature-selection artifact.
    comparison_rows = []
    for col in x.columns:
        pass_s = x.loc[y == 0, col].dropna()
        fail_s = x.loc[y == 1, col].dropna()
        pooled_iqr = np.nanmedian([pass_s.quantile(0.75) - pass_s.quantile(0.25) if len(pass_s) else np.nan, fail_s.quantile(0.75) - fail_s.quantile(0.25) if len(fail_s) else np.nan])
        median_diff = fail_s.median() - pass_s.median() if len(pass_s) and len(fail_s) else np.nan
        robust_effect = abs(median_diff) / pooled_iqr if np.isfinite(pooled_iqr) and pooled_iqr > 0 else np.nan
        comparison_rows.append(
            {
                "feature": col,
                "pass_median": pass_s.median() if len(pass_s) else np.nan,
                "fail_median": fail_s.median() if len(fail_s) else np.nan,
                "fail_minus_pass_median": median_diff,
                "pooled_class_iqr": pooled_iqr,
                "absolute_robust_median_effect": robust_effect,
                "descriptive_only_not_for_global_feature_selection": True,
            }
        )
    class_comparison = pd.DataFrame(comparison_rows).sort_values("absolute_robust_median_effect", ascending=False)
    save_csv(class_comparison, "pass_fail_feature_comparison.csv")

    rep = []
    candidates = [
        missing_by_feature.sort_values("missing_ratio", ascending=False)["feature"].iloc[0],
        feature_stats.sort_values("skewness", key=lambda s: s.abs(), ascending=False)["feature"].iloc[0],
        feature_stats.sort_values("iqr_outlier_ratio_valid", ascending=False)["feature"].iloc[0],
        feature_stats.sort_values("variance", ascending=False)["feature"].iloc[0],
        class_comparison.dropna(subset=["absolute_robust_median_effect"])["feature"].iloc[0],
        missing_assoc["feature"].iloc[0],
    ]
    for c in candidates:
        if c not in rep and unique_valid[c] > 1:
            rep.append(c)
    representative_df = pd.DataFrame(
        {"feature": rep, "reason": ["selected from distinct EDA criteria; see feature tables"] * len(rep), "use": "illustration_only"}
    )
    save_csv(representative_df, "representative_features.csv")

    structural_keep = [c for c in x.columns if c not in set(all_missing_cols + constant_nonmissing_cols + duplicate_feature_cols)]
    clean = x[structural_keep].copy()
    clean.insert(0, "label", y)
    clean.insert(0, "sample_id", sample_id)
    if full_dup_mask.any():
        clean = clean.loc[~row_audit.duplicated(keep="first")].reset_index(drop=True)
    clean_path = PROCESSED_DIR / "structurally_clean_data.csv"
    clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    # Required copy at report root for easy discovery.
    clean.to_csv(REPORTS_DIR / "structurally_clean_data.csv", index=False, encoding="utf-8-sig")

    cleaning_log_rows = [
        {
            "step": 1,
            "action": "Parse raw feature, label, and timestamp files; assign feature_000..feature_589",
            "reason": "Make the undocumented whitespace format explicit and reproducible",
            "rows_before": n_raw,
            "rows_after": n_raw,
            "feature_cols_before": p_raw,
            "feature_cols_after": p_raw,
            "removed_objects_or_reference": "none",
            "recoverable": "yes; raw files unchanged",
        },
        {
            "step": 2,
            "action": "Map raw labels -1->0 (pass), 1->1 (fail); remove missing/invalid labels",
            "reason": "Use fail as the positive class and ensure a valid target",
            "rows_before": n_raw,
            "rows_after": len(x),
            "feature_cols_before": p_raw,
            "feature_cols_after": p_raw,
            "removed_objects_or_reference": f"invalid/missing label rows: {int(invalid_label.sum())}",
            "recoverable": "yes; raw files unchanged",
        },
        {
            "step": 3,
            "action": "Replace +inf/-inf with NaN",
            "reason": "Treat non-finite numeric values consistently as missing",
            "rows_before": len(x),
            "rows_after": len(x),
            "feature_cols_before": p_raw,
            "feature_cols_after": p_raw,
            "removed_objects_or_reference": f"non-finite cells converted: {inf_count}",
            "recoverable": "yes; script and raw files preserved",
        },
        {
            "step": 4,
            "action": "Remove 100% missing and non-missing constant features",
            "reason": "They contain no discriminative variation",
            "rows_before": len(x),
            "rows_after": len(x),
            "feature_cols_before": p_raw,
            "feature_cols_after": p_raw - len(all_missing_cols) - len(constant_nonmissing_cols),
            "removed_objects_or_reference": "reports/tables/constant_features.csv",
            "recoverable": "yes; regenerate from raw",
        },
        {
            "step": 5,
            "action": "Remove exact duplicate feature columns, retaining the first",
            "reason": "Exact duplicates add no information and create redundant dimensions",
            "rows_before": len(x),
            "rows_after": len(x),
            "feature_cols_before": p_raw - len(all_missing_cols) - len(constant_nonmissing_cols),
            "feature_cols_after": len(structural_keep),
            "removed_objects_or_reference": "reports/tables/duplicate_features.csv",
            "recoverable": "yes; canonical/duplicate mapping recorded",
        },
        {
            "step": 6,
            "action": "Remove only exact duplicate full records including timestamp and label",
            "reason": "Avoid double counting only when the entire observation is identical",
            "rows_before": len(x),
            "rows_after": len(clean),
            "feature_cols_before": len(structural_keep),
            "feature_cols_after": len(structural_keep),
            "removed_objects_or_reference": "reports/tables/duplicate_rows.csv",
            "recoverable": "yes; raw rows and group hashes preserved",
        },
        {
            "step": 7,
            "action": "Exclude timestamp from structurally clean modeling table",
            "reason": "Timestamp is retained only in raw data and EDA; the baseline model must not consume the raw timestamp column",
            "rows_before": len(clean),
            "rows_after": len(clean),
            "feature_cols_before": len(structural_keep),
            "feature_cols_after": len(structural_keep),
            "removed_objects_or_reference": "timestamp column excluded from data/processed/structurally_clean_data.csv",
            "recoverable": "yes; timestamp remains in raw labels and timestamp EDA tables",
        },
    ]
    cleaning_log = pd.DataFrame(cleaning_log_rows)
    save_csv(cleaning_log, "cleaning_log.csv")

    decisions = pd.DataFrame(
        [
            ["Parse numeric types and timestamp", "schema", "No fitted statistic", "Before split", "Low", "Applied", "None"],
            ["Exclude raw timestamp from modeling table", "avoid unintended temporal proxy", "No fitted statistic", "Before split", "Low", "Applied", "Keep timestamp only for temporal evaluation design"],
            ["Map label -1/1 to 0/1", "target semantics", "No fitted statistic", "Before split", "Low", "Applied", "None"],
            ["Convert inf to NaN", "non-finite values", "No fitted statistic", "Before split", "Low", "Applied", "None"],
            ["Remove all-missing features", "empty features", "Uses only structural presence", "Before split", "Low", "Applied", "Audit if production schema changes"],
            ["Remove constant features", "no variation", "Uses unlabeled full-data variation", "Before split", "Low but schema-dependent", "Applied as structural cleaning", "Also validate VarianceThreshold in pipeline"],
            ["Remove exact duplicate feature", "perfect redundancy", "Uses unlabeled equality", "Before split", "Low", "Applied", "Keep mapping for reproducibility"],
            ["Missing-rate threshold", "high missingness", "Yes", "Inside pipeline after split", "High if global", "Not applied", "Try 30%, 50%, 70%"],
            ["Median imputation", "remaining NaN", "Yes: feature medians", "Inside pipeline after split", "High if global", "Not applied", "Fit medians on training fold"],
            ["Missing indicator", "informative missingness", "Schema and observed missingness", "Inside pipeline", "Moderate", "Not applied", "Test on/off"],
            ["StandardScaler/RobustScaler", "different scales/outliers", "Yes: center and scale", "Inside pipeline after split", "High if global", "Not applied", "Compare scaler choices"],
            ["VarianceThreshold", "near-constant features", "Yes: variance", "Inside pipeline after split", "Moderate if global", "Not applied", "Try thresholds in CV"],
            ["Correlation pruning", "redundant features", "Yes: correlations", "Inside pipeline after split", "High if global", "Not applied", "Try 0.90/0.95/0.99"],
            ["Outlier clipping/winsorization", "extreme values", "Yes: quantile bounds", "Inside pipeline after split", "High if global", "Not applied", "Compare keep vs clipping"],
            ["Supervised feature selection", "high dimensionality", "Yes: labels", "Inside pipeline after split", "Critical if global", "Not applied", "Candidate GA gene: method/k"],
            ["PCA", "dimensionality/multicollinearity", "Yes: components", "Inside pipeline after split", "High if global", "Not applied", "Optional baseline hypothesis"],
            ["SMOTE/over/undersampling", "class imbalance", "Yes: training samples", "Training fold only", "Critical before split", "Not applied", "Compare class weights and sampling"],
        ],
        columns=["operation", "problem", "uses_data_information", "when", "leakage_risk", "current_decision", "future_test"],
    )
    save_csv(decisions, "preprocessing_decisions.csv")

    total_cells = len(x) * x.shape[1]
    total_missing = int(x.isna().sum().sum())
    full_duplicate_sample_count = int(full_dup_mask.sum())
    near_counts = {t: int(near_constant_df.loc[near_constant_df["threshold"] == t, "feature"].nunique()) for t in (0.95, 0.99, 0.995)}
    quality_metrics = [
        ("raw_samples", n_raw, "count"),
        ("raw_features", p_raw, "count"),
        ("valid_samples_after_label_check", len(x), "count"),
        ("pass_samples", int(class_counts[0]), "count"),
        ("fail_samples", int(class_counts[1]), "count"),
        ("fail_ratio", float(class_counts[1] / len(y)), "ratio"),
        ("imbalance_pass_to_fail", float(class_counts[0] / class_counts[1]), "ratio"),
        ("missing_cells", total_missing, "count"),
        ("missing_cell_ratio", total_missing / total_cells, "ratio"),
        ("rows_with_any_missing", int(x.isna().any(axis=1).sum()), "count"),
        ("features_with_any_missing", int(x.isna().any(axis=0).sum()), "count"),
        ("invalid_or_missing_labels", int(invalid_label.sum()), "count"),
        ("invalid_or_missing_timestamps", int(timestamp.isna().sum()), "count"),
        ("inf_cells_converted_to_nan", inf_count, "count"),
        ("full_duplicate_samples", full_duplicate_sample_count, "count"),
        ("identical_feature_samples", int(same_feature_mask.sum()), "count"),
        ("conflicting_label_feature_groups", conflict_groups, "count"),
        ("conflicting_label_samples", conflict_samples, "count"),
        ("all_missing_features", len(all_missing_cols), "count"),
        ("constant_nonmissing_features", len(constant_nonmissing_cols), "count"),
        ("exact_duplicate_features_removed", len(duplicate_feature_cols), "count"),
        ("near_constant_features_95pct", near_counts[0.95], "count"),
        ("near_constant_features_99pct", near_counts[0.99], "count"),
        ("near_constant_features_99_5pct", near_counts[0.995], "count"),
        ("high_corr_pairs_gt_0_90", int((pairs["abs_correlation"] > 0.90).sum()), "count"),
        ("high_corr_pairs_gt_0_95", int((pairs["abs_correlation"] > 0.95).sum()), "count"),
        ("high_corr_pairs_gt_0_99", int((pairs["abs_correlation"] > 0.99).sum()), "count"),
        ("high_corr_groups_gt_0_90", corr_group_counts[0.90], "count"),
        ("high_corr_groups_gt_0_95", corr_group_counts[0.95], "count"),
        ("high_corr_groups_gt_0_99", corr_group_counts[0.99], "count"),
        ("iqr_outlier_cells", int(iqr_outlier_mask.sum().sum()), "count"),
        ("iqr_outlier_ratio_of_valid_cells", float(iqr_outlier_mask.sum().sum() / x.notna().sum().sum()), "ratio"),
        ("structurally_clean_samples", len(clean), "count"),
        ("structurally_clean_features", len(structural_keep), "count"),
    ]
    quality = pd.DataFrame(quality_metrics, columns=["metric", "value", "unit"])
    save_csv(quality, "data_quality_summary.csv")

    # Compact, threshold-based summaries for choosing a standard baseline.
    missing_threshold_rows = []
    scope_frames = {
        "raw_590_features": missing_by_feature,
        "post_structural_474_features": missing_by_feature[missing_by_feature["feature"].isin(structural_keep)],
    }
    for scope, frame in scope_frames.items():
        scope_missing = int(frame["missing_count"].sum())
        scope_features = len(frame)
        scope_cells = len(x) * scope_features
        for threshold in (0.10, 0.20, 0.30, 0.40):
            keep_mask = frame["missing_ratio"] <= threshold
            kept = frame[keep_mask]
            removed = frame[~keep_mask]
            remaining_missing = int(kept["missing_count"].sum())
            remaining_cells = len(x) * len(kept)
            missing_threshold_rows.append(
                {
                    "scope": scope,
                    "max_missing_ratio_allowed": threshold,
                    "features_at_or_below_threshold": len(kept),
                    "feature_share_at_or_below_threshold": len(kept) / scope_features,
                    "missing_cells_in_kept_features": remaining_missing,
                    "share_of_scope_missing_cells_in_kept_features": remaining_missing / scope_missing if scope_missing else 0,
                    "features_above_threshold_to_remove": len(removed),
                    "feature_share_above_threshold": len(removed) / scope_features,
                    "missing_cells_in_removed_features": int(removed["missing_count"].sum()),
                    "share_of_scope_missing_cells_removed": removed["missing_count"].sum() / scope_missing if scope_missing else 0,
                    "remaining_missing_ratio_after_column_removal": remaining_missing / remaining_cells if remaining_cells else np.nan,
                    "scope_feature_count": scope_features,
                    "scope_cell_count": scope_cells,
                    "scope_missing_cell_count": scope_missing,
                }
            )
    missing_threshold_summary = pd.DataFrame(missing_threshold_rows)
    save_csv(missing_threshold_summary, "missing_threshold_summary.csv")

    band_rows = []
    band_defs = [
        ("0%", lambda s: s.eq(0)),
        (">0%-10%", lambda s: s.gt(0) & s.le(0.10)),
        (">10%-20%", lambda s: s.gt(0.10) & s.le(0.20)),
        (">20%-30%", lambda s: s.gt(0.20) & s.le(0.30)),
        (">30%-40%", lambda s: s.gt(0.30) & s.le(0.40)),
        (">40%", lambda s: s.gt(0.40)),
    ]
    for scope, frame in scope_frames.items():
        scope_missing = int(frame["missing_count"].sum())
        for band, mask_fn in band_defs:
            selected = frame[mask_fn(frame["missing_ratio"])]
            band_rows.append(
                {
                    "scope": scope,
                    "missing_ratio_band": band,
                    "feature_count": len(selected),
                    "feature_share": len(selected) / len(frame),
                    "missing_cell_count": int(selected["missing_count"].sum()),
                    "share_of_scope_missing_cells": selected["missing_count"].sum() / scope_missing if scope_missing else 0,
                }
            )
    missing_band_summary = pd.DataFrame(band_rows)
    save_csv(missing_band_summary, "missing_band_summary.csv")

    constant_near_constant_summary = pd.DataFrame(
        [
            ["all_missing", "100% missing", len(all_missing_cols), len(all_missing_cols) / p_raw, "remove structurally"],
            ["constant", "one unique non-missing value", len(constant_nonmissing_cols), len(constant_nonmissing_cols) / p_raw, "remove structurally"],
            ["near_constant_95", "dominant value >=95%; excludes constants", near_counts[0.95], near_counts[0.95] / len(structural_keep), "keep in baseline; optional VarianceThreshold"],
            ["near_constant_99", "dominant value >=99%; excludes constants", near_counts[0.99], near_counts[0.99] / len(structural_keep), "keep in baseline; optional GA gene"],
            ["near_constant_99_5", "dominant value >=99.5%; excludes constants", near_counts[0.995], near_counts[0.995] / len(structural_keep), "keep in baseline; optional GA gene"],
        ],
        columns=["category", "definition", "feature_count", "share_of_reference_features", "baseline_decision"],
    )
    constant_near_constant_summary["counts_are_cumulative_within_near_constant_thresholds"] = True
    save_csv(constant_near_constant_summary, "constant_near_constant_summary.csv")

    correlation_feature_count = corr_input.shape[1]
    total_corr_pairs = correlation_feature_count * (correlation_feature_count - 1) // 2
    correlation_ratio_summary = corr_threshold_summary.copy()
    correlation_ratio_summary["possible_pair_count"] = total_corr_pairs
    correlation_ratio_summary["pair_ratio"] = correlation_ratio_summary["pair_count"] / total_corr_pairs
    correlation_ratio_summary["feature_ratio_in_groups"] = correlation_ratio_summary["features_in_groups"] / correlation_feature_count
    correlation_ratio_summary["reference_feature_count"] = correlation_feature_count
    correlation_ratio_summary["baseline_decision"] = "do not prune in first baseline; optional fold-fitted pruning"
    save_csv(correlation_ratio_summary, "correlation_ratio_summary.csv")

    baseline_recommendations = pd.DataFrame(
        [
            [1, "Missing feature", "Drop columns with >40% missing inside each training fold", "Removes 32/474 features and 80.53% of remaining missing cells; 20%, 30%, and 40% currently select the same 32 features", "Threshold choices should avoid redundant 20/30/40 outcomes; use None/10/20/50/70% if searched"],
            [2, "Remaining missing cells", "Median imputation fitted on training fold", "Simple, robust and standard for anonymous numeric sensors", "Imputer choice or missing-indicator on/off can be genes"],
            [3, "Missingness signal", "Enable missing indicator", "Missingness differs descriptively by class and may carry process information", "Boolean GA gene"],
            [4, "Constant features", "Remove all 116 constant features", "They contain no discriminative variation", "Not a GA gene; deterministic structural cleaning"],
            [5, "Near-constant features", "Keep the 10 features at >=95% dominance in the first baseline", "Automatic removal may discard rare fail signals", "VarianceThreshold or dominance threshold can be a GA gene"],
            [6, "High correlation", "Keep correlated features in the first baseline", "Only 0.37% of possible pairs exceed 0.90; regularized linear models and tree models can serve as baseline without global pruning", "Optional fold-fitted threshold None/0.90/0.95/0.99"],
            [7, "Outliers", "Do not delete or clip in the first baseline", "Extremes may be the fail signal and feature units are anonymous", "Compare keep vs train-fold clipping; RobustScaler is an optional gene"],
            [8, "Scaling", "RobustScaler for linear/SVM baseline; no scaler required for tree baseline", "RobustScaler reduces sensitivity to extremes without deleting observations", "Scaler choice None/Standard/Robust can be a gene"],
            [9, "Class imbalance", "No resampling in data cleaning; use stratified CV and class weights first", "Prevents leakage and keeps the natural test distribution", "Sampling/class-weight strategy can be optimized later inside training fold"],
        ],
        columns=["order", "issue", "recommended_first_baseline", "evidence_or_reason", "later_GA_role"],
    )
    save_csv(baseline_recommendations, "baseline_preprocessing_recommendations.csv")

    post_rows = missing_threshold_summary[missing_threshold_summary["scope"] == "post_structural_474_features"].copy()
    post_rows["Ngưỡng tối đa"] = post_rows["max_missing_ratio_allowed"].map(lambda v: f"{v:.0%}")
    post_rows["Feature giữ"] = post_rows["features_at_or_below_threshold"]
    post_rows["Feature loại"] = post_rows["features_above_threshold_to_remove"]
    post_rows["Ô thiếu trong feature giữ"] = post_rows["missing_cells_in_kept_features"]
    post_rows["Ô thiếu thuộc feature loại"] = post_rows["missing_cells_in_removed_features"]
    post_rows["Tỷ lệ tổng missing được loại"] = post_rows["share_of_scope_missing_cells_removed"].map(lambda v: f"{v:.2%}")
    post_rows["Missing còn lại trên ma trận"] = post_rows["remaining_missing_ratio_after_column_removal"].map(lambda v: f"{v:.2%}")

    bands_post = missing_band_summary[missing_band_summary["scope"] == "post_structural_474_features"].copy()
    bands_post["Nhóm missing"] = bands_post["missing_ratio_band"]
    bands_post["Số feature"] = bands_post["feature_count"]
    bands_post["Tỷ lệ feature"] = bands_post["feature_share"].map(lambda v: f"{v:.2%}")
    bands_post["Số ô thiếu"] = bands_post["missing_cell_count"]
    bands_post["Tỷ lệ tổng ô thiếu"] = bands_post["share_of_scope_missing_cells"].map(lambda v: f"{v:.2%}")

    const_display = constant_near_constant_summary.copy()
    const_display["Nhóm"] = const_display["category"]
    const_display["Định nghĩa"] = const_display["definition"]
    const_display["Số feature"] = const_display["feature_count"]
    const_display["Quyết định baseline"] = const_display["baseline_decision"]

    corr_display = correlation_ratio_summary.copy()
    corr_display["Ngưỡng |r|"] = corr_display["absolute_correlation_threshold"].map(lambda v: f">{v:.2f}")
    corr_display["Số cặp"] = corr_display["pair_count"]
    corr_display["Tỷ lệ trên mọi cặp"] = corr_display["pair_ratio"].map(lambda v: f"{v:.3%}")
    corr_display["Số nhóm"] = corr_display["group_count"]
    corr_display["Feature liên quan"] = corr_display["features_in_groups"]
    corr_display["Tỷ lệ feature liên quan"] = corr_display["feature_ratio_in_groups"].map(lambda v: f"{v:.2%}")
    corr_display["Nhóm lớn nhất"] = corr_display["largest_group_size"]

    baseline_summary = f"""# Tóm tắt chuẩn bị dữ liệu cho baseline và GA

## Mục tiêu

Báo cáo này rút gọn EDA thành các quyết định tiền xử lý tiêu chuẩn. Trọng tâm của dự án vẫn là GA; tên feature cụ thể và đồ thị chi tiết chỉ nằm ở báo cáo EDA phụ lục.

Sau làm sạch cấu trúc, dữ liệu có **1.567 mẫu × 474 feature**, với **41.136 ô thiếu**. Có **1.463 pass** và **104 fail**. Không impute, scale, clip outlier hoặc resample trên toàn bộ dataset.

## 1. Missing theo ngưỡng tích lũy

Quy ước: ngưỡng 20% nghĩa là giữ feature có tỷ lệ missing `<=20%` và loại feature `>20%`. Bảng tính trên 474 feature sau khi bỏ cột hằng.

{markdown_table(post_rows, ['Ngưỡng tối đa', 'Feature giữ', 'Feature loại', 'Ô thiếu trong feature giữ', 'Ô thiếu thuộc feature loại', 'Tỷ lệ tổng missing được loại', 'Missing còn lại trên ma trận'])}

Ba ngưỡng **20%, 30% và 40% cho kết quả giống hệt nhau** vì dataset không có feature nằm trong khoảng missing `(20%, 40%]`. Với ngưỡng 40%, chỉ loại **32/474 feature (6,75%)** nhưng loại khỏi ma trận **33.128/41.136 ô thiếu (80,53%)**; tỷ lệ missing còn lại giảm còn khoảng **1,16%**.

## 2. Missing theo từng khoảng

{markdown_table(bands_post, ['Nhóm missing', 'Số feature', 'Tỷ lệ feature', 'Số ô thiếu', 'Tỷ lệ tổng ô thiếu'])}

Đề xuất baseline: ngưỡng **40%** để dễ giải thích. Khi thiết kế gene GA, không nên đồng thời dùng 20%, 30% và 40% vì chúng là ba genotype khác nhau nhưng tạo cùng phenotype (cùng pipeline thực tế). Các lựa chọn có ý nghĩa hơn là `không loại`, 10%, 20%, 50% và 70%.

## 3. Hằng và cận hằng

{markdown_table(const_display, ['Nhóm', 'Định nghĩa', 'Số feature', 'Quyết định baseline'])}

Đề xuất baseline: luôn loại feature hằng; chưa loại feature cận hằng. Chỉ có 10 feature cận hằng ở ngưỡng 95%, và giá trị hiếm có thể liên quan đến lớp fail. `VarianceThreshold` nên là lựa chọn thử nghiệm trong training fold hoặc gene của GA.

## 4. Tương quan cao

Tổng số cặp có thể có giữa 474 feature là **{total_corr_pairs:,}**.

{markdown_table(corr_display, ['Ngưỡng |r|', 'Số cặp', 'Tỷ lệ trên mọi cặp', 'Số nhóm', 'Feature liên quan', 'Tỷ lệ feature liên quan', 'Nhóm lớn nhất'])}

Số cặp tương quan cao chiếm tỷ lệ nhỏ, nhưng nhiều feature thuộc ít nhất một nhóm liên thông. Điều này xảy ra vì một feature có thể liên hệ với một vài feature khác mà không tương quan cao với mọi thành viên trong nhóm.

Các hướng xử lý:

1. **Baseline đầu tiên: không loại theo tương quan.** Đây là mốc tham chiếu đơn giản và tránh thêm heuristic (quy tắc kinh nghiệm) trước khi đánh giá GA.
2. **Regularization:** Logistic Regression có L1/L2 có thể giảm tác động dư thừa mà không cần loại cột thủ công.
3. **Tree model:** Random Forest không cần scaling, nhưng feature tương quan có thể chia nhỏ importance giữa các biến.
4. **Correlation pruning trong training fold:** giữ một feature đại diện cho mỗi nhóm ở ngưỡng 0,90/0,95/0,99. Không tính ngưỡng trên toàn dataset.
5. **PCA:** có thể giảm số chiều nhưng làm mất khả năng diễn giải feature; chỉ nên là nhánh thí nghiệm sau.

## 5. Outlier

IQR gắn cờ **24.302 ô**, tương ứng **2,75% ô hợp lệ**. Đây không phải bằng chứng các giá trị đó sai. Trong sản xuất bán dẫn, cực trị có thể chính là tín hiệu lỗi.

Đề xuất baseline:

- Không xóa mẫu và không clipping ở baseline đầu tiên.
- Với Logistic Regression/SVM, dùng `RobustScaler` được fit trong training fold.
- Với Random Forest, giữ giá trị gốc và không cần scaler.
- Sau baseline mới so sánh giữ nguyên với clipping/winsorization; mọi biên phải học từ training fold.

## 6. Pipeline baseline dữ liệu đề xuất

1. Bắt đầu từ dữ liệu structurally clean: 474 feature.
2. Trong mỗi training fold, loại feature có missing `>40%`.
3. Median imputation và bật missing indicator.
4. Giữ feature cận hằng trong baseline đầu tiên.
5. Không loại feature tương quan trong baseline đầu tiên.
6. Không xóa hoặc clipping outlier.
7. Dùng `RobustScaler` cho mô hình tuyến tính/SVM; bỏ scaler cho mô hình cây.
8. Không SMOTE trước khi chia dữ liệu; ưu tiên stratified CV và class weight ở baseline.

Pipeline này cố ý đơn giản để tạo mốc so sánh rõ cho GA. Sau đó GA có thể tối ưu ngưỡng missing, missing indicator, scaler, VarianceThreshold, correlation threshold, outlier strategy và số feature.

## 7. Bảng quyết định

{markdown_table(baseline_recommendations[['issue', 'recommended_first_baseline', 'evidence_or_reason', 'later_GA_role']])}

## Kết luận

Baseline nên xử lý chắc chắn hai vấn đề: bỏ feature hằng và xử lý missing trong training fold. Tương quan cao, cận hằng và outlier nên được giữ nguyên ở mốc đầu tiên, sau đó trở thành các nhánh lựa chọn để GA chứng minh giá trị tối ưu hóa pipeline.
"""
    (REPORTS_DIR / "BASELINE_DATA_PREP_SUMMARY.md").write_text(baseline_summary, encoding="utf-8")

    make_plots(
        x=x,
        y=y,
        timestamp=timestamp,
        missing_by_feature=missing_by_feature,
        missing_by_row=missing_by_row,
        near_constant=near_constant_df,
        feature_stats=feature_stats,
        corr_pairs=corr_pairs,
        corr_matrix=corr,
        corr_groups=corr_groups,
        monthly=monthly,
        representative=rep,
        outlier_by_row=outlier_by_row,
    )

    top_missing = missing_by_feature.nlargest(5, "missing_ratio")[["feature", "missing_ratio"]]
    top_missing_text = ", ".join(f"{r.feature} ({r.missing_ratio:.2%})" for r in top_missing.itertuples())
    top_missing_assoc = missing_assoc.head(5)[["feature", "difference_fail_minus_pass"]]
    top_missing_assoc_text = ", ".join(f"{r.feature} ({r.difference_fail_minus_pass:+.2%})" for r in top_missing_assoc.itertuples())
    max_row_missing = float(missing_by_row["missing_ratio"].max())
    top_outlier = outlier_summary.nlargest(5, "iqr_outlier_ratio_valid")
    top_outlier_text = ", ".join(f"{r.feature} ({r.iqr_outlier_ratio_valid:.2%})" for r in top_outlier.itertuples())
    monthly_max_fail = monthly.loc[monthly["fail_ratio"].idxmax()] if len(monthly) else None
    monthly_max_missing = monthly.loc[monthly["mean_missing_ratio"].idxmax()] if len(monthly) else None

    report = f"""# Báo cáo EDA và làm sạch cấu trúc — UCI SECOM

## 1. Tóm tắt điều hành

Dataset thực tế gồm **{n_raw:,} mẫu và {p_raw:,} feature cảm biến**, không phải 591 feature. Có **{int(class_counts[0]):,} pass** và **{int(class_counts[1]):,} fail**; fail chiếm **{class_counts[1] / len(y):.2%}**, tương ứng tỷ lệ pass:fail **{class_counts[0] / class_counts[1]:.2f}:1**. Fail được mã hóa là lớp dương vì đây là trạng thái cần ưu tiên phát hiện.

Có **{total_missing:,} ô thiếu ({total_missing / total_cells:.2%})**; **{int(x.isna().any(axis=1).sum()):,}/{len(x):,} dòng** và **{int(x.isna().any(axis=0).sum()):,}/{p_raw:,} feature** có ít nhất một giá trị thiếu. Dữ liệu chứa **{len(all_missing_cols)} cột toàn missing**, **{len(constant_nonmissing_cols)} cột hằng không toàn missing**, **{len(duplicate_feature_cols)} cột trùng hoàn toàn** và **{full_duplicate_sample_count} mẫu thuộc nhóm bản ghi trùng hoàn toàn**. Sau làm sạch cấu trúc còn **{len(clean):,} mẫu và {len(structural_keep):,} feature**, ngoài `sample_id` và `label`; cột `timestamp` đã được bỏ khỏi bảng dùng cho mô hình.

Mức nghiêm trọng cao nhất là mất cân bằng lớp, số chiều lớn so với số mẫu, missingness và tương quan cao. Không có imputation, scaling, SMOTE, clipping, PCA hoặc chọn feature theo nhãn nào được áp dụng trên toàn bộ dữ liệu. Dataset đã sẵn sàng để xây dựng baseline **chỉ khi baseline dùng pipeline fit trên training fold**.

## 2. Nguồn và cấu trúc file

- `secom.data`: ma trận {n_raw:,} × {p_raw:,}, không có header; mỗi cột được đặt tên tái lập `feature_000`–`feature_{p_raw-1:03d}`.
- `secom_labels.data`: nhãn raw và timestamp có dấu ngoặc kép. Nhãn `-1` được chuyển thành `0` (pass), `1` giữ là `1` (fail).
- `secom.names`: mô tả chính thức của dataset.
- Checksum từng file nằm trong `reports/tables/file_inventory.csv`; file raw không bị chỉnh sửa.

Nguồn: [UCI Machine Learning Repository — SECOM](https://archive.ics.uci.edu/dataset/179/secom), DOI `10.24432/C54305`; [bản Kaggle được cung cấp trong đề bài](https://www.kaggle.com/datasets/paresh2047/uci-semcom).

Feature và label có cùng {n_raw:,} dòng. Có {int(invalid_label.sum())} nhãn thiếu/không hợp lệ và {int(timestamp.isna().sum())} timestamp thiếu/sai định dạng. Tất cả feature được đọc là numeric; có {inf_count} ô `inf/-inf`.

## 3. Danh sách vấn đề theo mức độ nghiêm trọng

| Mức độ | Vấn đề | Bằng chứng | Quyết định |
|---|---|---|---|
| Cao | Mất cân bằng lớp | Fail {class_counts[1] / len(y):.2%}; pass:fail {class_counts[0] / class_counts[1]:.2f}:1 | Dùng PR-AUC/F2/recall/balanced accuracy; stratified CV; không dùng accuracy làm metric chính |
| Cao | Nhiều chiều, ít fail | {p_raw} feature, {len(x)} mẫu, chỉ {int(class_counts[1])} fail | Regularization/chọn feature phải nằm trong CV; đo độ ổn định qua nhiều seed |
| Cao | Missing values | {total_missing:,} ô ({total_missing / total_cells:.2%}); cao nhất: {top_missing_text} | Chỉ loại cột 100% missing; thử ngưỡng 30/50/70% trong pipeline |
| Cao | Tương quan/dư thừa | >0.90: {int((pairs['abs_correlation'] > .90).sum()):,} cặp trong {corr_group_counts[0.90]} nhóm; >0.95: {int((pairs['abs_correlation'] > .95).sum()):,} cặp trong {corr_group_counts[0.95]} nhóm; >0.99: {int((pairs['abs_correlation'] > .99).sum()):,} cặp trong {corr_group_counts[0.99]} nhóm | Chỉ bỏ cột trùng hoàn toàn; pruning tương quan phải fit trong fold |
| Trung bình | Feature hằng/gần hằng | {len(all_missing_cols)} toàn missing; {len(constant_nonmissing_cols)} hằng; near-constant ≥95%: {near_counts[0.95]} | Bỏ hằng; giữ gần hằng và thử `VarianceThreshold` trong fold |
| Trung bình | Outlier thống kê | {int(iqr_outlier_mask.sum().sum()):,} cờ IQR ({iqr_outlier_mask.sum().sum()/x.notna().sum().sum():.2%} ô hợp lệ); top: {top_outlier_text} | Không xóa; thử giữ/RobustScaler/clipping fit trên training fold |
| Cần theo dõi | Thời gian/concept drift | {timestamp.min()} đến {timestamp.max()}; dữ liệu theo thứ tự thời gian: {ts_sorted} | So sánh stratified CV và temporal split; EDA không đủ để khẳng định drift |

## 4. Phân bố nhãn và tác động

![Phân bố nhãn](figures/01_label_distribution.png)

Accuracy không phù hợp làm metric chính: mô hình luôn dự đoán pass đã đạt khoảng **{class_counts[0] / len(y):.2%} accuracy** nhưng phát hiện 0 fail. Mất cân bằng có thể khiến mô hình thiên về pass, mỗi fold có ít fail, fitness GA nhiễu và kết quả giữa các seed dao động. Sampling sau này chỉ được thực hiện trên training fold; chưa áp dụng SMOTE/over/undersampling ở EDA.

## 5. Missing values

![Phân bố missing theo feature](figures/02_missing_ratio_by_feature_distribution.png)

![Top feature thiếu](figures/03_top_missing_features.png)

![Missing theo dòng](figures/04_missing_ratio_by_row_distribution.png)

![Missing theo lớp](figures/05_missingness_by_class.png)

Mẫu thiếu nhiều nhất mất **{max_row_missing:.2%} feature**. Không xóa dòng theo missingness trong EDA. Các ngưỡng dòng 30/50/70/90% được mô phỏng trong `row_missing_threshold_scenarios.csv` nhưng chỉ là giả thuyết.

Các chênh lệch missingness fail trừ pass lớn nhất gồm {top_missing_assoc_text}. Đây là mô tả trên toàn bộ dataset, không phải danh sách feature được phép chọn trước CV. Median imputation (điền bằng trung vị) và missing indicator (cờ cho biết giá trị ban đầu bị thiếu) là hai giả thuyết baseline; các median và ngưỡng loại cột phải học trên training fold.

## 6. Feature hằng, gần hằng và phân phối

![Near constant](figures/06_near_constant_distribution.png)

Đã loại {len(all_missing_cols)} feature toàn missing và {len(constant_nonmissing_cols)} feature hằng. Feature gần hằng chưa bị loại; `VarianceThreshold` (bộ lọc phương sai thấp) cần được fit trong từng training fold. Thống kê đầy đủ gồm mean, median, độ lệch chuẩn, phân vị, IQR, skewness, tỷ lệ zero và outlier nằm trong `feature_statistics.csv`.

![Phân phối đại diện](figures/07_representative_feature_distributions.png)

![Boxplot đại diện](figures/08_representative_feature_boxplots.png)

Không yêu cầu mọi feature có phân phối chuẩn. Standardization (đưa feature về tâm 0 và độ lệch chuẩn 1) khác với biến đổi phân phối thành chuẩn. So sánh phương sai thô giữa các feature ẩn danh có đơn vị khác nhau không đủ để kết luận feature nào quan trọng.

## 7. Outlier

IQR và robust z-score (điểm lệch chuẩn bền vững dựa trên median/MAD) chỉ được dùng để gắn cờ. Không xóa hoặc thay thế outlier. Vì feature ẩn danh, không có căn cứ vật lý để kết luận cực trị là lỗi đo; chúng có thể là tín hiệu của fail.

![Outlier theo lớp](figures/13_outlier_count_by_class.png)

Baseline nên so sánh: giữ nguyên, `RobustScaler`, và clipping/winsorization (chặn giá trị tại các phân vị). Mọi ngưỡng clipping phải được ước lượng trong training fold.

## 8. Tương quan và feature dư thừa

![Tương quan cao](figures/09_top_high_correlations.png)

![Phân bố tương quan](figures/12_correlation_distribution.png)

![Heatmap nhóm tương quan đại diện](figures/14_representative_correlation_heatmap.png)

Tương quan Pearson được tính theo cặp trên các quan sát hợp lệ, không dùng bản impute toàn cục. Có **{int((pairs['abs_correlation'] > .90).sum()):,}**, **{int((pairs['abs_correlation'] > .95).sum()):,}** và **{int((pairs['abs_correlation'] > .99).sum()):,}** cặp vượt lần lượt 0.90, 0.95 và 0.99, tạo thành **{corr_group_counts[0.90]}**, **{corr_group_counts[0.95]}** và **{corr_group_counts[0.99]}** thành phần liên thông (nhóm feature nối với nhau bởi tương quan vượt ngưỡng). Đã bỏ {len(duplicate_feature_cols)} feature trùng chính xác; chưa loại hàng loạt feature tương quan cao. Nếu dùng nhãn hoặc thống kê toàn dataset để chọn feature trước CV, kết quả test sẽ bị lạc quan do data leakage (thông tin ngoài training fold ảnh hưởng feature được chọn).

## 9. Timestamp

Timestamp hợp lệ từ **{timestamp.min()}** đến **{timestamp.max()}**; dữ liệu theo thứ tự tăng trong file: **{ts_sorted}**; có **{timestamp_duplicates} mẫu nằm trong timestamp trùng**. Khoảng cách trung vị giữa hai timestamp đã sắp xếp là **{time_diffs.median():.1f} phút**.

![Fail theo thời gian](figures/10_fail_rate_over_time.png)

![Missing theo thời gian](figures/11_missingness_over_time.png)

{f'Tháng có tỷ lệ fail cao nhất là {monthly_max_fail.period} ({monthly_max_fail.fail_ratio:.2%}, n={int(monthly_max_fail.sample_count)}).' if monthly_max_fail is not None else 'Không đủ timestamp hợp lệ để tổng hợp theo tháng.'} {f'Tháng có missingness trung bình cao nhất là {monthly_max_missing.period} ({monthly_max_missing.mean_missing_ratio:.2%}).' if monthly_max_missing is not None else ''} Đây chỉ là tín hiệu mô tả; concept drift (quan hệ feature–nhãn thay đổi theo thời gian) chưa thể khẳng định nếu chưa đánh giá mô hình theo cửa sổ thời gian.

Hai chiến lược đánh giá cần giữ: stratified CV (ổn định tỷ lệ lớp nhưng có thể trộn thời gian) và temporal split (mô phỏng dự đoán tương lai nhưng dễ dao động do ít fail và không giữ cân bằng).

## 10. So sánh mô tả pass và fail

`pass_fail_feature_comparison.csv` ghi median và độ phân tán theo lớp. `missing_indicator_label_association.csv` ghi chênh lệch missingness và kiểm định exploratory có FDR (điều chỉnh nhiều kiểm định). Các kết quả chỉ dùng minh họa; mọi feature selection có nhãn phải nằm trong training fold.

## 11. Làm sạch hai tầng và nguy cơ leakage

Chi tiết nằm trong `preprocessing_decisions.csv`.

- **Tầng 1 đã thực hiện:** đọc đúng kiểu, chuẩn hóa tên cột, chuẩn hóa nhãn, parse timestamp, đổi `inf` thành `NaN`, loại all-missing, loại constant, bỏ cột trùng chính xác và chỉ bỏ bản ghi trùng khi toàn bộ feature+label+timestamp giống nhau.
- **Tầng 2 chưa thực hiện:** ngưỡng missing, median imputation, missing indicator, scaler, VarianceThreshold gần hằng, correlation pruning, clipping, feature selection theo nhãn, PCA và sampling. Tất cả phải fit trên training fold.

## 12. Trước và sau làm sạch cấu trúc

| Trạng thái | Số mẫu | Số feature | Imputation | Scaling | Sampling |
|---|---:|---:|---|---|---|
| Raw | {n_raw:,} | {p_raw:,} | Không | Không | Không |
| Structurally clean | {len(clean):,} | {len(structural_keep):,} | Không | Không | Không |

Dữ liệu clean vẫn giữ NaN có chủ đích. `sample_id` và `label` không được tính vào số feature. `timestamp` chỉ còn trong raw/EDA và không xuất hiện trong bảng clean dùng cho mô hình.

## 13. Hạn chế

- Feature đã ẩn danh nên không xác nhận được outlier theo vật lý hoặc ý nghĩa nghiệp vụ.
- Số mẫu nhỏ so với số chiều; chỉ {int(class_counts[1])} fail nên ước lượng metric có phương sai cao.
- Phân tích toàn dataset là mô tả, không được chuyển thành feature list cố định cho mô hình.
- Phân tích theo tháng có cỡ mẫu thay đổi; tỷ lệ fail cao ở tháng ít mẫu có thể không ổn định.
- EDA không đủ để chứng minh concept drift hoặc cơ chế missing-not-at-random.

## 14. Trả lời 20 câu hỏi trước baseline

1. **Quy mô thực tế:** {n_raw:,} mẫu, {p_raw:,} feature.
2. **Pass/fail:** {int(class_counts[0]):,} pass, {int(class_counts[1]):,} fail; fail {class_counts[1]/len(y):.2%}.
3. **Tác động mất cân bằng:** thiên lệch về pass, accuracy gây hiểu sai, ít fail mỗi fold, fitness GA nhiễu và kết quả kém ổn định.
4. **Missing:** {total_missing:,} ô ({total_missing/total_cells:.2%}); {int(x.isna().any(axis=1).sum()):,} hàng và {int(x.isna().any(axis=0).sum()):,} cột có missing.
5. **Tập trung missing:** top feature là {top_missing_text}; theo thời gian cao nhất ở {monthly_max_missing.period if monthly_max_missing is not None else 'NA'}.
6. **Khác biệt theo lớp:** có chênh lệch mô tả, lớn nhất gồm {top_missing_assoc_text}; cần xác nhận trong training folds.
7. **Có nên loại cột thiếu nhiều:** chưa loại ngoài 100%; thử 30%, 50%, 70% trong CV.
8. **All-missing/hằng/gần hằng:** {len(all_missing_cols)} / {len(constant_nonmissing_cols)} / {near_counts[0.95]} feature gần hằng ở ngưỡng 95% ({near_counts[0.99]} ở 99%; {near_counts[0.995]} ở 99,5%).
9. **Trùng:** {full_duplicate_sample_count} mẫu thuộc nhóm full-record duplicate; {len(duplicate_feature_cols)} cột trùng chính xác. Chỉ cột trùng chính xác và full-record duplicate mới được phép loại; feature-giống nhưng timestamp khác được giữ.
10. **Tương quan rất cao:** >0.90: {int((pairs['abs_correlation']>.90).sum()):,} cặp/{corr_group_counts[0.90]} nhóm; >0.95: {int((pairs['abs_correlation']>.95).sum()):,} cặp/{corr_group_counts[0.95]} nhóm; >0.99: {int((pairs['abs_correlation']>.99).sum()):,} cặp/{corr_group_counts[0.99]} nhóm.
11. **Có loại tương quan ngay không:** không; phải fit correlation pruning trong training fold để tránh leakage và cần kiểm tra tác động dự báo.
12. **Mức độ outlier:** {int(iqr_outlier_mask.sum().sum()):,} cờ IQR, bằng {iqr_outlier_mask.sum().sum()/x.notna().sum().sum():.2%} ô hợp lệ.
13. **Outlier là lỗi hay tín hiệu fail:** chưa xác định; có thể là cả hai, và dữ liệu ẩn danh không cho phép kết luận vật lý.
14. **Timestamp:** parse được {int(ts_valid.sum()):,}/{len(timestamp):,}; phạm vi {timestamp.min()}–{timestamp.max()}; thứ tự tăng: {ts_sorted}.
15. **Concept drift:** có biến động fail/missing theo tháng nhưng chưa đủ bằng chứng; cần temporal validation.
16. **Đã thực hiện vĩnh viễn trên bản clean:** chuẩn schema/nhãn, inf→NaN, bỏ all-missing, constant, exact duplicate columns, full-record duplicates nếu có và loại `timestamp` khỏi bảng dùng cho mô hình. Timestamp vẫn được giữ trong raw và báo cáo EDA.
17. **Phải giữ trong pipeline:** missing threshold, imputation, indicator, scaler, low-variance/correlation/outlier handling, supervised selection, PCA và sampling.
18. **Structurally clean:** {len(clean):,} hàng, {len(structural_keep):,} feature, cộng `sample_id` và `label`; không còn cột `timestamp`.
19. **Giả thuyết cần CV:** ngưỡng missing 30/50/70%, indicator on/off, StandardScaler/RobustScaler, VarianceThreshold, correlation 0.90/0.95/0.99, giữ/clipping outlier, số feature, PCA và class weighting/sampling.
20. **Sẵn sàng baseline:** có, với điều kiện baseline dùng pipeline chống leakage và so sánh cả stratified lẫn temporal split; chưa được dùng file clean như dữ liệu đã impute.

## 15. Pipeline tiền xử lý baseline đề xuất (chưa huấn luyện)

1. Chốt outer split: stratified split và một thí nghiệm temporal holdout riêng.
2. Trong mỗi training fold: xác định cột vượt ngưỡng missing → median imputation + missing indicator → scaler → VarianceThreshold → tùy chọn correlation pruning → tùy chọn clipping → feature selection.
3. Nếu sampling được dùng, chỉ resample phần training sau các bước phù hợp; validation/test giữ nguyên phân bố.
4. Áp dụng toàn bộ transformer đã fit lên validation/test; không gọi `fit` trên các tập này.
5. Đánh giá bằng PR-AUC, F2, recall fail, precision fail, balanced accuracy và confusion matrix; không dùng accuracy làm metric chính.

## 16. Những quyết định có thể trở thành gene của GA

- Ngưỡng loại cột missing: 30%, 50%, 70% hoặc không loại.
- Có/không dùng missing indicator.
- Median imputation và tham số liên quan nếu mở rộng phương pháp.
- StandardScaler hoặc RobustScaler.
- Ngưỡng VarianceThreshold.
- Có/không correlation pruning và ngưỡng 0.90/0.95/0.99.
- Giữ outlier hoặc clipping/winsorization; phân vị clipping.
- Có/không PCA và số thành phần.
- Phương pháp/số lượng feature được chọn.
- Class weight hoặc sampling strategy; sampling chỉ trong training fold.

## 17. File đầu ra

- Dữ liệu clean: `data/processed/structurally_clean_data.csv`.
- Các bảng kiểm toán: `reports/tables/*.csv`.
- Biểu đồ: `reports/figures/*.png`.
- Script tái lập: `src/run_eda.py`.
- Metadata chạy: `reports/run_metadata.json`.
"""
    (REPORTS_DIR / "EDA_REPORT.md").write_text(report, encoding="utf-8")

    metadata = {
        "random_seed": RANDOM_SEED,
        "python": __import__("sys").version,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "source_files": file_inventory.to_dict(orient="records"),
        "outputs": {
            "structurally_clean_data": str(clean_path.relative_to(ROOT)),
            "report": str((REPORTS_DIR / "EDA_REPORT.md").relative_to(ROOT)),
            "baseline_data_prep_summary": str((REPORTS_DIR / "BASELINE_DATA_PREP_SUMMARY.md").relative_to(ROOT)),
            "tables": sorted(p.name for p in TABLES_DIR.glob("*.csv")),
            "figures": sorted(p.name for p in FIGURES_DIR.glob("*.png")),
        },
    }
    (REPORTS_DIR / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(json.dumps({
        "raw_shape": [n_raw, p_raw],
        "clean_shape_features_only": [len(clean), len(structural_keep)],
        "pass": int(class_counts[0]),
        "fail": int(class_counts[1]),
        "missing_cells": total_missing,
        "all_missing_features": len(all_missing_cols),
        "constant_nonmissing_features": len(constant_nonmissing_cols),
        "duplicate_features": len(duplicate_feature_cols),
        "full_duplicate_samples": full_duplicate_sample_count,
        "high_corr_pairs_gt_0_90": int((pairs["abs_correlation"] > .90).sum()),
        "figures": len(list(FIGURES_DIR.glob("*.png"))),
        "tables": len(list(TABLES_DIR.glob("*.csv"))),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
