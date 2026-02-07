"""
实验7: 严格无泄漏的时间序列评估（forward-chaining / rolling-origin）

目的:
- 消除站内回溯标定（in-sample grid search）与未来信息路径带来的过度乐观风险
- 给出真正 out-of-sample 的站点级 Sn/FAR/R-score，并提供基于测试块的 CI

设计（按审稿意见的“严格设定”）:
- 特征: 将 15-day centered moving average residual 替换为 trailing/causal residual
- 切分: 5-year test blocks + expanding train；每个 test block 前留出 30 天 embargo
        并在 train/val 边界同样留出 30 天 embargo（对应 30-day precursor label horizon）
- 无泄漏: 标准化器、LOF、GB 仅在训练期拟合；阈值 (p_th, M) 仅在验证期选择
- 固定结构超参: LOF/GB 结构参数固定；只调 (p_th, M)
- CI: 以测试块为样本做 bootstrap，给出站点均值的 95% CI
"""

from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import LocalOutlierFactor

warnings.filterwarnings("ignore")

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "paper"))

from viz_style import apply_publication_style, review_and_save_figure, get_color_palette

# Apply publication style at import
apply_publication_style('nature')

from anomaly_detection import validate_prediction
from earthquakes import AssociationRule, associate_earthquakes_to_station
from imputation_scaling import build_imputer_scaler
from config.stations import station_slug


OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = OUTPUT_DIR / "supplementary"
RESULTS_DIR.mkdir(exist_ok=True)


STATIONS = ["甘孜", "姑咱海子", "昭觉", "盐源", "攀枝花05井", "西昌32井"]
STATION_LABELS = {
    "甘孜": "Ganzi",
    "姑咱海子": "GuzanHaizi",
    "昭觉": "Zhaojue",
    "盐源": "Yanyuan",
    "攀枝花05井": "Panzhihua05",
    "西昌32井": "Xichang32",
}

# 站点–地震关联（与主结果一致）：Dobrovolsky strain radius（uncapped）
ASSOCIATION_RULE = AssociationRule(rule_type="dobrovolsky_uncapped", cap_km=None)

# 基线（hindcast）结果：来自 exp1_no_time_features.py 的 no_time 输出
HINDCAST_BASELINE_CSV = RESULTS_DIR / "no_time_features_results.csv"


# 固定结构超参（与 exp2_spatial_cv.py 的 UNIFIED_CONFIG 对齐）
GB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "random_state": 42,
}
LOF_PARAMS = {
    "contamination": 0.10,
    "n_neighbors": 25,
}


PRECURSOR_DAYS = 30
EMBARGO_DAYS = PRECURSOR_DAYS
VAL_YEARS = 5
TEST_BLOCK_YEARS = 5

DEFAULT_P_THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
DEFAULT_RESPONSE_THRESHOLD_GRID = [15, 20, 25, 30, 40, 50, 60]
DEFAULT_MAX_GAP_DAYS = 3


FEATURE_COLS_NO_LEAK = [
    "value",
    "residual_15d_causal",
    "std_7d",
    "std_15d",
    "std_30d",
    "daily_change_rate",
    "hurst_30d",
    "hurst_60d",
    "hurst_90d",
    "lof_score",
]


@dataclass(frozen=True)
class Fold:
    station: str
    fold_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def load_earthquake_catalog(min_magnitude: float = 5.0) -> pd.DataFrame:
    df = pd.read_csv(OUTPUT_DIR / "earthquake_catalog.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["magnitude"] >= float(min_magnitude)].copy()
    return df


def load_station_data(station_name: str) -> pd.DataFrame | None:
    feature_file = OUTPUT_DIR / f"features_{station_slug(station_name)}.csv"
    if not feature_file.exists():
        return None
    df = pd.read_csv(feature_file)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def filter_station_earthquakes(eq_catalog: pd.DataFrame, station_name: str) -> pd.DataFrame:
    return associate_earthquakes_to_station(
        eq_catalog, station_name, rule=ASSOCIATION_RULE, min_magnitude=0.0
    )


def add_causal_residual(df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    df = df.copy()
    ma = df["value"].rolling(window=window, min_periods=1).mean()
    df["residual_15d_causal"] = df["value"] - ma
    return df


def create_precursor_labels(
    dates: pd.Series,
    earthquake_dates: pd.Series,
    precursor_days: int = PRECURSOR_DAYS,
) -> np.ndarray:
    labels = np.zeros(len(dates), dtype=int)
    for eq_date in pd.to_datetime(earthquake_dates).tolist():
        start_date = eq_date - timedelta(days=int(precursor_days))
        mask = (dates >= start_date) & (dates < eq_date)
        labels[mask] = 1
    return labels


def _score_key(r: dict) -> tuple:
    return (
        float(r["R_score"]),
        -float(r["FAR"]),
        float(r["Sn"]),
        -int(r.get("total_predictions", 0)),
        -int(r.get("response_threshold_days", 0)),
        float(r.get("p_threshold", 0.5)),
    )


def pick_best_result(results: list[dict]) -> dict:
    if not results:
        raise ValueError("empty results")
    return max(results, key=_score_key)


def _censor_anomaly_dates(
    anomaly_dates: list[pd.Timestamp],
    period_end: pd.Timestamp,
    response_threshold_days: int,
) -> list[pd.Timestamp]:
    cutoff = pd.to_datetime(period_end) - timedelta(days=int(response_threshold_days))
    return [d for d in anomaly_dates if pd.to_datetime(d) <= cutoff]


def build_folds(df: pd.DataFrame, station: str) -> list[Fold]:
    station_start = pd.to_datetime(df["date"].min())
    station_end = pd.to_datetime(df["date"].max())

    # 以自然年对齐的 5 年测试块（跨站点统一边界，便于汇总对比）
    base_year = 1975
    start_year = base_year
    end_year = station_end.year

    folds: list[Fold] = []
    for test_start_year in range(start_year, end_year + 1, TEST_BLOCK_YEARS):

        test_start = pd.Timestamp(f"{test_start_year}-01-01")
        test_end = pd.Timestamp(f"{test_start_year + TEST_BLOCK_YEARS - 1}-12-31")
        if test_start < station_start or test_end > station_end:
            continue

        # 验证期：紧邻测试块之前的 VAL_YEARS 年（末尾留出 EMBARGO_DAYS）
        val_start = test_start - pd.DateOffset(years=VAL_YEARS)
        val_end = test_start - timedelta(days=EMBARGO_DAYS + 1)

        # 训练期：站点起始 -> val_start 之前，并在边界留出 EMBARGO_DAYS
        train_start = station_start
        train_end = val_start - timedelta(days=EMBARGO_DAYS + 1)

        if train_end <= train_start or val_end <= val_start:
            continue

        fold_id = f"{test_start.year}-{test_end.year}"
        folds.append(
            Fold(
                station=station,
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )

    return folds


def _split_by_date(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    start = pd.to_datetime(start)
    end = pd.to_datetime(end)
    return df[(df["date"] >= start) & (df["date"] <= end)].copy()


def _count_eq_in_period(eq: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> int:
    start = pd.to_datetime(start)
    end = pd.to_datetime(end)
    return int(((eq["date"] >= start) & (eq["date"] <= end)).sum())


def run_fold(
    df: pd.DataFrame,
    station_eq: pd.DataFrame,
    fold: Fold,
    imputation_strategy: str,
    p_threshold_grid: list[float],
    response_threshold_grid: list[int],
    max_gap_days: int,
    min_train_eq: int,
    min_val_eq: int,
    min_test_eq: int,
) -> dict | None:
    train_df = _split_by_date(df, fold.train_start, fold.train_end)
    val_df = _split_by_date(df, fold.val_start, fold.val_end)
    test_df = _split_by_date(df, fold.test_start, fold.test_end)

    if len(train_df) < 200 or len(val_df) < 100 or len(test_df) < 200:
        return None

    # 地震列表按 period 过滤（避免边界泄漏）
    eq_train = station_eq[
        (station_eq["date"] >= fold.train_start) & (station_eq["date"] <= fold.train_end)
    ]
    eq_val = station_eq[
        (station_eq["date"] >= fold.val_start) & (station_eq["date"] <= fold.val_end)
    ]
    eq_test = station_eq[
        (station_eq["date"] >= fold.test_start) & (station_eq["date"] <= fold.test_end)
    ]

    if (
        len(eq_train) < int(min_train_eq)
        or len(eq_val) < int(min_val_eq)
        or len(eq_test) < int(min_test_eq)
    ):
        return None

    # 训练标签仅使用训练期内地震（不使用未来地震定义过去标签）
    y_train = create_precursor_labels(
        train_df["date"], eq_train["date"], precursor_days=PRECURSOR_DAYS
    )
    if y_train.mean() < 0.005 or y_train.mean() > 0.5:
        return None

    # LOF score: 仅用训练期拟合（novelty=True）
    lof_input_cols = ["value", "residual_15d_causal"]
    lof_pipeline = build_imputer_scaler(imputation_strategy)

    X_train_lof = lof_pipeline.fit_transform(train_df[lof_input_cols])
    X_val_lof = lof_pipeline.transform(val_df[lof_input_cols])
    X_test_lof = lof_pipeline.transform(test_df[lof_input_cols])

    n_neighbors = min(int(LOF_PARAMS["n_neighbors"]), max(2, len(X_train_lof) - 1))
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=float(LOF_PARAMS["contamination"]),
        novelty=True,
    )
    lof.fit(X_train_lof)

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["lof_score"] = -lof.negative_outlier_factor_
    val_df["lof_score"] = -lof.score_samples(X_val_lof)
    test_df["lof_score"] = -lof.score_samples(X_test_lof)

    # 特征选择：仅使用无泄漏特征（避免全量均值/centered window 等路径）
    feature_cols = [c for c in FEATURE_COLS_NO_LEAK if c in train_df.columns]
    train_avail = {c: float(train_df[c].notna().mean()) for c in feature_cols}
    feature_cols = [c for c in feature_cols if train_avail.get(c, 0.0) > 0.5]

    if len(feature_cols) < 6:
        return None

    feature_pipeline = build_imputer_scaler(imputation_strategy)
    X_train = feature_pipeline.fit_transform(train_df[feature_cols])
    X_val = feature_pipeline.transform(val_df[feature_cols])
    X_test = feature_pipeline.transform(test_df[feature_cols])

    model = GradientBoostingClassifier(**GB_PARAMS)
    model.fit(X_train, y_train)

    proba_val = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    # 验证期上选择 (p_th, M)，只用验证期地震与异常日
    val_dates = val_df["date"]
    val_results: list[dict] = []
    for p_th in p_threshold_grid:
        anomaly_dates = val_dates[proba_val >= float(p_th)].tolist()
        for M in response_threshold_grid:
            anomaly_dates_c = _censor_anomaly_dates(
                anomaly_dates=anomaly_dates,
                period_end=fold.val_end,
                response_threshold_days=int(M),
            )
            metrics = validate_prediction(
                anomaly_dates=anomaly_dates_c,
                earthquake_catalog=eq_val,
                response_threshold_days=int(M),
                min_magnitude=5.0,
                max_gap_days=int(max_gap_days),
            )
            metrics = dict(metrics)
            metrics["p_threshold"] = float(p_th)
            metrics["response_threshold_days"] = int(M)
            metrics["num_anomaly_days"] = int((proba_val >= float(p_th)).sum())
            val_results.append(metrics)

    best = pick_best_result(val_results)
    best_p = float(best["p_threshold"])
    best_M = int(best["response_threshold_days"])

    # 测试期评估：使用验证期选择的 (p_th, M)
    test_dates = test_df["date"]
    anomaly_dates_test = test_dates[proba_test >= best_p].tolist()
    anomaly_dates_test = _censor_anomaly_dates(
        anomaly_dates=anomaly_dates_test,
        period_end=fold.test_end,
        response_threshold_days=best_M,
    )

    test_metrics = validate_prediction(
        anomaly_dates=anomaly_dates_test,
        earthquake_catalog=eq_test,
        response_threshold_days=best_M,
        min_magnitude=5.0,
        max_gap_days=int(max_gap_days),
    )
    test_metrics = dict(test_metrics)

    return {
        "station": fold.station,
        "fold_id": fold.fold_id,
        "train_start": fold.train_start.date().isoformat(),
        "train_end": fold.train_end.date().isoformat(),
        "val_start": fold.val_start.date().isoformat(),
        "val_end": fold.val_end.date().isoformat(),
        "test_start": fold.test_start.date().isoformat(),
        "test_end": fold.test_end.date().isoformat(),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_eq_train": int(len(eq_train)),
        "n_eq_val": int(len(eq_val)),
        "n_eq_test": int(len(eq_test)),
        "p_th": best_p,
        "M": best_M,
        "R_score": float(test_metrics["R_score"]),
        "Sn": float(test_metrics["Sn"]),
        "FAR": float(test_metrics["FAR"]),
        "TP": int(test_metrics.get("TP", 0)),
        "FP": int(test_metrics.get("FP", 0)),
        "FN": int(test_metrics.get("FN", 0)),
        "total_predictions": int(test_metrics.get("total_predictions", 0)),
        "num_anomaly_periods": int(test_metrics.get("num_anomaly_periods", 0)),
        "feature_cols": ",".join(feature_cols),
    }


def bootstrap_ci_mean(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (np.nan, np.nan)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))

    rng = np.random.default_rng(int(seed))
    means = []
    for _ in range(int(n_boot)):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(float(np.mean(sample)))
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


def summarize_by_station(fold_results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for station, g in fold_results.groupby("station"):
        r = g["R_score"].astype(float).values
        sn = g["Sn"].astype(float).values
        far = g["FAR"].astype(float).values

        r_lo, r_hi = bootstrap_ci_mean(r)
        sn_lo, sn_hi = bootstrap_ci_mean(sn)
        far_lo, far_hi = bootstrap_ci_mean(far)

        rows.append(
            {
                "station": station,
                "n_folds": int(len(g)),
                "R_mean": float(np.mean(r)),
                "R_ci_low": r_lo,
                "R_ci_high": r_hi,
                "Sn_mean": float(np.mean(sn)),
                "Sn_ci_low": sn_lo,
                "Sn_ci_high": sn_hi,
                "FAR_mean": float(np.mean(far)),
                "FAR_ci_low": far_lo,
                "FAR_ci_high": far_hi,
            }
        )
    return pd.DataFrame(rows).sort_values("station")


def plot_hindcast_vs_forward_chaining(
    summary: pd.DataFrame,
    hindcast: pd.DataFrame | None,
    save_path: Path,
) -> None:
    """Plot hindcast vs forward-chaining comparison with publication style."""
    colors = get_color_palette()

    stations = summary["station"].tolist()
    labels = [STATION_LABELS.get(s, s) for s in stations]

    fc_mean = summary["R_mean"].astype(float).values
    fc_lo = summary["R_ci_low"].astype(float).values
    fc_hi = summary["R_ci_high"].astype(float).values
    fc_err = np.vstack([fc_mean - fc_lo, fc_hi - fc_mean])

    hind_r = None
    if hindcast is not None and "station" in hindcast.columns:
        hind_map = dict(zip(hindcast["station"], hindcast["R_score_no_time"]))
        hind_r = np.array([float(hind_map.get(s, np.nan)) for s in stations], dtype=float)

    x = np.arange(len(stations))
    width = 0.38

    # Nature-style figure size
    fig, ax = plt.subplots(figsize=(4.72, 2.5))  # single column width

    if hind_r is not None:
        ax.bar(
            x - width / 2,
            hind_r,
            width,
            label="Hindcast (in-sample)",
            color=colors[1],  # Sky blue
            edgecolor='black',
            linewidth=0.5,
        )

    ax.bar(
        x + width / 2, fc_mean, width, label="Forward-chaining (OOS)",
        color=colors[4],  # Blue
        edgecolor='black',
        linewidth=0.5,
    )
    ax.errorbar(
        x + width / 2,
        fc_mean,
        yerr=fc_err,
        fmt="none",
        ecolor="black",
        elinewidth=0.8,
        capsize=2,
        alpha=0.9,
    )

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("R-score (Sn - FAR)")
    ax.set_xlabel("Station")
    ax.legend(frameon=False, loc='upper right', fontsize=6)

    # Output directory for paper figures
    output_dir = PROJECT_ROOT / "paper" / "paper-final" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files, result = review_and_save_figure(
        fig,
        output_dir / "fig_forward_chaining",
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Bar chart comparing hindcast (in-sample) vs forward-chaining (out-of-sample) R-scores with 95% confidence intervals',
        threshold=9.0,
        on_fail='warn',
    )
    plt.close(fig)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 7: strict forward-chaining evaluation (no leakage)"
    )
    parser.add_argument(
        "--imputation-strategy",
        type=str,
        default="mean",
        choices=["mean", "zero", "median_indicator", "ffill"],
        help="缺失处理策略。mean 为历史默认；其余用于与 hindcast 统一口径的对照。",
    )
    parser.add_argument(
        "--min-train-eq",
        type=int,
        default=5,
        help="每折训练期最少站内关联地震数（M>=5）",
    )
    parser.add_argument(
        "--min-val-eq",
        type=int,
        default=2,
        help="每折验证期最少站内关联地震数（M>=5）",
    )
    parser.add_argument(
        "--min-test-eq",
        type=int,
        default=2,
        help="每折测试期最少站内关联地震数（M>=5）",
    )
    parser.add_argument(
        "--max-gap-days",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS,
        help="合并异常日为异常段的最大间隔天数",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    eq_catalog = load_earthquake_catalog(min_magnitude=5.0)
    hindcast = None
    if HINDCAST_BASELINE_CSV.exists():
        hindcast = pd.read_csv(HINDCAST_BASELINE_CSV)

    all_fold_rows: list[dict] = []

    for station in STATIONS:
        df = load_station_data(station)
        if df is None:
            continue

        df = add_causal_residual(df, window=15)
        station_eq = filter_station_earthquakes(eq_catalog, station)

        folds = build_folds(df, station)
        if not folds:
            print(f"[{station}] no folds available")
            continue

        print(f"[{station}] folds={len(folds)}")
        for fold in folds:
            row = run_fold(
                df=df,
                station_eq=station_eq,
                fold=fold,
                imputation_strategy=str(args.imputation_strategy),
                p_threshold_grid=DEFAULT_P_THRESHOLD_GRID,
                response_threshold_grid=DEFAULT_RESPONSE_THRESHOLD_GRID,
                max_gap_days=int(args.max_gap_days),
                min_train_eq=int(args.min_train_eq),
                min_val_eq=int(args.min_val_eq),
                min_test_eq=int(args.min_test_eq),
            )
            if row is None:
                continue
            all_fold_rows.append(row)
            print(
                f"  {fold.fold_id}: R={row['R_score']:.3f}, Sn={row['Sn']:.3f}, FAR={row['FAR']:.3f} "
                f"(p={row['p_th']:.2f}, M={row['M']})"
            )

    if not all_fold_rows:
        print("No valid fold results.")
        return

    fold_df = pd.DataFrame(all_fold_rows)
    fold_csv = RESULTS_DIR / "forward_chaining_results.csv"
    fold_df.to_csv(fold_csv, index=False)
    print(f"Saved: {fold_csv}")

    summary_df = summarize_by_station(fold_df)
    summary_csv = RESULTS_DIR / "forward_chaining_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved: {summary_csv}")

    plot_hindcast_vs_forward_chaining(summary_df, hindcast, None)
    print("Figure saved to paper/paper-final/figures/fig_forward_chaining.pdf")


if __name__ == "__main__":
    main()
