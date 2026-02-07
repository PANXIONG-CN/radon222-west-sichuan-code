"""
实验1.1: 无时间特征实验（完善版）
证明模型学到的是真实地球化学前兆信号，而非时间模式

对全部6站点运行，对比有/无时间特征的R-score、Sn、FAR。
并支持在同一验证口径下对告警生成参数进行校准，以提升 R-score。
"""

from __future__ import annotations

import argparse
import sys
import warnings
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

from viz_style import apply_publication_style, review_and_save_figure, get_color_palette, add_panel_labels

# Apply publication style at module load
apply_publication_style('nature')

from anomaly_detection import validate_prediction
from earthquakes import AssociationRule, associate_earthquakes_to_station
from imputation_scaling import build_imputer_scaler
from config.stations import station_slug


OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = OUTPUT_DIR / "supplementary"
RESULTS_DIR.mkdir(exist_ok=True)

from anomaly_detection.metrics import (  # noqa: E402
    bootstrap_ci_event_level,
    build_prediction_windows,
    compute_alarm_fraction_union,
    match_one_to_one_flags,
)


STATIONS = ["甘孜", "姑咱海子", "昭觉", "盐源", "攀枝花05井", "西昌32井"]

# 站点–地震关联（与主结果一致）：Dobrovolsky strain radius（uncapped）
ASSOCIATION_RULE = AssociationRule(rule_type="dobrovolsky_uncapped", cap_km=None)


# 各站点最优配置（来自 gb_optimized_search.py 结果）
BEST_CONFIGS = {
    "甘孜": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
        "response_threshold": 30,
    },
    "姑咱海子": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
        "response_threshold": 40,
    },
    "昭觉": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
        "response_threshold": 50,
    },
    "盐源": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
        "response_threshold": 30,
    },
    "攀枝花05井": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
        "response_threshold": 30,
    },
    "西昌32井": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
        "response_threshold": 50,
    },
}


NO_TIME_FEATURES = [
    "value",
    "zscore",
    "residual_15d",
    "residual_zscore",
    "std_7d",
    "std_15d",
    "std_30d",
    "daily_change_rate",
    "hurst_30d",
    "hurst_60d",
    "hurst_90d",
    "lof_score",
]

WITH_TIME_FEATURES = NO_TIME_FEATURES + ["year", "month", "day_of_year"]


DEFAULT_P_THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
DEFAULT_RESPONSE_THRESHOLD_GRID = [15, 20, 25, 30, 40, 50, 60]
DEFAULT_MAX_GAP_DAYS = 3


def load_earthquake_catalog(min_magnitude: float = 5.0) -> pd.DataFrame:
    df = pd.read_csv(OUTPUT_DIR / "earthquake_catalog.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df[df["magnitude"] >= min_magnitude].copy()


def load_station_data(station_name: str) -> pd.DataFrame | None:
    feature_file = OUTPUT_DIR / f"features_{station_slug(station_name)}.csv"
    if not feature_file.exists():
        return None
    df = pd.read_csv(feature_file)
    df["date"] = pd.to_datetime(df["date"])
    return df


def filter_station_earthquakes(eq_catalog: pd.DataFrame, station_name: str) -> pd.DataFrame:
    return associate_earthquakes_to_station(
        eq_catalog, station_name, rule=ASSOCIATION_RULE, min_magnitude=0.0
    )


def create_earthquake_labels(
    df: pd.DataFrame,
    eq_catalog: pd.DataFrame,
    station_name: str,
    precursor_window: int = 30,
) -> np.ndarray:
    labels = np.zeros(len(df))
    station_eq = filter_station_earthquakes(eq_catalog, station_name)

    for _, eq in station_eq.iterrows():
        eq_date = eq["date"]
        start_date = eq_date - timedelta(days=precursor_window)
        mask = (df["date"] >= start_date) & (df["date"] < eq_date)
        labels[mask] = 1

    return labels


def _evaluate_alarm_params(
    anomaly_dates: list[pd.Timestamp],
    station_eq: pd.DataFrame,
    response_threshold_days: int,
    min_magnitude: float,
    max_gap_days: int,
) -> dict:
    return validate_prediction(
        anomaly_dates=anomaly_dates,
        earthquake_catalog=station_eq,
        response_threshold_days=response_threshold_days,
        min_magnitude=min_magnitude,
        max_gap_days=max_gap_days,
    )


def _pick_best_result(results: list[dict]) -> dict:
    def score_key(r: dict) -> tuple:
        return (
            float(r["R_score"]),
            -float(r["FAR"]),
            float(r["Sn"]),
            -int(r.get("total_predictions", 0)),
            -int(r.get("response_threshold_days", 0)),
            float(r.get("p_threshold", 0.5)),
        )

    return max(results, key=score_key)


def search_best_alarm_params(
    proba: np.ndarray,
    dates: pd.Series,
    station_eq: pd.DataFrame,
    p_threshold_grid: list[float],
    response_threshold_grid: list[int],
    min_magnitude: float,
    max_gap_days: int,
) -> dict:
    results: list[dict] = []

    for p_threshold in p_threshold_grid:
        anomaly_dates = dates[proba >= p_threshold].tolist()
        num_anomaly_days = int((proba >= p_threshold).sum())

        for response_threshold_days in response_threshold_grid:
            metrics = _evaluate_alarm_params(
                anomaly_dates=anomaly_dates,
                station_eq=station_eq,
                response_threshold_days=response_threshold_days,
                min_magnitude=min_magnitude,
                max_gap_days=max_gap_days,
            )
            metrics = dict(metrics)
            metrics["p_threshold"] = float(p_threshold)
            metrics["response_threshold_days"] = int(response_threshold_days)
            metrics["num_anomaly_days"] = num_anomaly_days
            results.append(metrics)

    return _pick_best_result(results)


def train_and_evaluate(
    df: pd.DataFrame,
    eq_catalog: pd.DataFrame,
    station_name: str,
    config: dict,
    use_time_features: bool,
    imputation_strategy: str,
    bootstrap_n: int,
    bootstrap_alpha: float,
    bootstrap_seed: int,
    optimize_alarm_params: bool,
    p_threshold_grid: list[float],
    response_threshold_grid: list[int],
    fixed_p_threshold: float,
    fixed_response_threshold_days: int,
    max_gap_days: int,
    min_magnitude: float,
    daily_proba_out_path: Path | None = None,
) -> dict | None:
    df_work = df.copy()

    basic_features = ["value", "zscore", "residual_15d"]
    valid_basic = [f for f in basic_features if f in df_work.columns]

    if len(valid_basic) >= 2:
        lof_pipeline = build_imputer_scaler(imputation_strategy)
        X_lof_scaled = lof_pipeline.fit_transform(df_work[valid_basic])

        lof = LocalOutlierFactor(
            n_neighbors=config["lof_n_neighbors"],
            contamination=config["lof_contamination"],
            novelty=False,
        )
        lof.fit_predict(X_lof_scaled)
        df_work["lof_score"] = -lof.negative_outlier_factor_
    else:
        df_work["lof_score"] = 0.0

    df_work["year"] = df_work["date"].dt.year
    df_work["month"] = df_work["date"].dt.month
    df_work["day_of_year"] = df_work["date"].dt.dayofyear

    labels = create_earthquake_labels(df_work, eq_catalog, station_name, precursor_window=30)

    feature_cols = WITH_TIME_FEATURES if use_time_features else NO_TIME_FEATURES
    valid_features = [
        f for f in feature_cols if f in df_work.columns and df_work[f].notna().mean() > 0.5
    ]
    if len(valid_features) < 5:
        return None

    y = labels

    pos_ratio = y.mean()
    if pos_ratio < 0.01 or pos_ratio > 0.5:
        return None

    feature_pipeline = build_imputer_scaler(imputation_strategy)
    X_scaled = feature_pipeline.fit_transform(df_work[valid_features])

    model = GradientBoostingClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        learning_rate=config["learning_rate"],
        random_state=42,
    )
    model.fit(X_scaled, y)

    proba = model.predict_proba(X_scaled)[:, 1]
    dates = df_work["date"]

    station_eq = filter_station_earthquakes(eq_catalog, station_name)

    if optimize_alarm_params:
        best = search_best_alarm_params(
            proba=proba,
            dates=dates,
            station_eq=station_eq,
            p_threshold_grid=p_threshold_grid,
            response_threshold_grid=response_threshold_grid,
            min_magnitude=min_magnitude,
            max_gap_days=max_gap_days,
        )
        anomaly_mask = proba >= best["p_threshold"]
        anomaly_dates = dates[anomaly_mask].tolist()
        metrics = dict(best)
    else:
        anomaly_mask = proba >= fixed_p_threshold
        anomaly_dates = dates[anomaly_mask].tolist()
        metrics = _evaluate_alarm_params(
            anomaly_dates=anomaly_dates,
            station_eq=station_eq,
            response_threshold_days=fixed_response_threshold_days,
            min_magnitude=min_magnitude,
            max_gap_days=max_gap_days,
        )
        metrics = dict(metrics)
        metrics["p_threshold"] = float(fixed_p_threshold)
        metrics["response_threshold_days"] = int(fixed_response_threshold_days)
        metrics["num_anomaly_days"] = int(anomaly_mask.sum())

    metrics["num_predictions"] = int(anomaly_mask.sum())
    try:
        feat_names = feature_pipeline.get_feature_names_out(valid_features)
    except Exception:
        feat_names = np.array(valid_features, dtype=object)
    metrics["feature_importance"] = dict(zip(feat_names.tolist(), model.feature_importances_))
    metrics["N_eq"] = int(metrics.get("TP", 0) + metrics.get("FN", 0))
    metrics["N_alarm"] = int(metrics.get("TP", 0) + metrics.get("FP", 0))

    # ===== alarm_fraction（union coverage）=====
    monitoring_start = pd.to_datetime(df_work["date"].min())
    monitoring_end = pd.to_datetime(df_work["date"].max())
    windows = build_prediction_windows(
        anomaly_dates=anomaly_dates,
        response_threshold_days=int(
            metrics.get("response_threshold_days", fixed_response_threshold_days)
        ),
        max_gap_days=int(max_gap_days),
    )
    metrics["alarm_fraction"] = compute_alarm_fraction_union(
        windows=windows,
        monitoring_start=monitoring_start,
        monitoring_end=monitoring_end,
    )

    # ===== bootstrap CI（事件层面，station-associated earthquakes）=====
    if int(bootstrap_n) > 0:
        win_tp, eq_detected = match_one_to_one_flags(windows, station_eq["date"].tolist())
        n_windows = int(len(windows))
        fp = int(metrics.get("FP", n_windows - int(win_tp.sum())))
        ci = bootstrap_ci_event_level(
            eq_is_detected=eq_detected,
            fp=fp,
            n_windows=n_windows,
            n_boot=int(bootstrap_n),
            alpha=float(bootstrap_alpha),
            seed=int(bootstrap_seed),
            seed_key=f"{station_name}|{'with_time' if use_time_features else 'no_time'}",
        )
        metrics.update(ci)

    if daily_proba_out_path is not None:
        df_daily = pd.DataFrame(
            {
                "date": pd.to_datetime(dates),
                "proba": proba.astype(float),
                "label": y.astype(int),
            }
        )
        daily_proba_out_path.parent.mkdir(parents=True, exist_ok=True)
        df_daily.to_csv(daily_proba_out_path, index=False)

    return metrics


def process_station(
    station: str,
    eq_catalog: pd.DataFrame,
    imputation_strategy: str,
    bootstrap_n: int,
    bootstrap_alpha: float,
    bootstrap_seed: int,
    optimize_alarm_params: bool,
    p_threshold_grid: list[float],
    response_threshold_grid: list[int],
    fixed_p_threshold: float,
    max_gap_days: int,
    min_magnitude: float,
    save_daily_proba: bool,
) -> dict | None:
    df = load_station_data(station)
    if df is None:
        return None

    config = BEST_CONFIGS.get(station, BEST_CONFIGS["昭觉"])
    slug = station_slug(station)

    daily_proba_with_time = (
        RESULTS_DIR / f"daily_proba_with_time_{slug}.csv" if save_daily_proba else None
    )
    daily_proba_no_time = (
        RESULTS_DIR / f"daily_proba_no_time_{slug}.csv" if save_daily_proba else None
    )

    result_with_time = train_and_evaluate(
        df=df,
        eq_catalog=eq_catalog,
        station_name=station,
        config=config,
        use_time_features=True,
        imputation_strategy=imputation_strategy,
        bootstrap_n=int(bootstrap_n),
        bootstrap_alpha=float(bootstrap_alpha),
        bootstrap_seed=int(bootstrap_seed),
        optimize_alarm_params=optimize_alarm_params,
        p_threshold_grid=p_threshold_grid,
        response_threshold_grid=response_threshold_grid,
        fixed_p_threshold=fixed_p_threshold,
        fixed_response_threshold_days=config["response_threshold"],
        max_gap_days=max_gap_days,
        min_magnitude=min_magnitude,
        daily_proba_out_path=daily_proba_with_time,
    )

    result_no_time = train_and_evaluate(
        df=df,
        eq_catalog=eq_catalog,
        station_name=station,
        config=config,
        use_time_features=False,
        imputation_strategy=imputation_strategy,
        bootstrap_n=int(bootstrap_n),
        bootstrap_alpha=float(bootstrap_alpha),
        bootstrap_seed=int(bootstrap_seed),
        optimize_alarm_params=optimize_alarm_params,
        p_threshold_grid=p_threshold_grid,
        response_threshold_grid=response_threshold_grid,
        fixed_p_threshold=fixed_p_threshold,
        fixed_response_threshold_days=config["response_threshold"],
        max_gap_days=max_gap_days,
        min_magnitude=min_magnitude,
        daily_proba_out_path=daily_proba_no_time,
    )

    if result_with_time is None or result_no_time is None:
        return None

    return {"station": station, "with_time": result_with_time, "no_time": result_no_time}


def run_imputation_sensitivity(
    eq_catalog: pd.DataFrame,
    optimize_alarm_params: bool,
    p_threshold_grid: list[float],
    response_threshold_grid: list[int],
    fixed_p_threshold: float,
    max_gap_days: int,
    min_magnitude: float,
) -> Path:
    strategies = ["zero", "median_indicator", "ffill"]

    rows: list[dict] = []
    for strategy in strategies:
        print("\n" + "-" * 80)
        print(f"Imputation strategy: {strategy}")
        print("-" * 80)

        for station in STATIONS:
            df = load_station_data(station)
            if df is None:
                continue

            config = BEST_CONFIGS.get(station, BEST_CONFIGS["昭觉"])
            metrics = train_and_evaluate(
                df=df,
                eq_catalog=eq_catalog,
                station_name=station,
                config=config,
                use_time_features=False,
                imputation_strategy=strategy,
                bootstrap_n=0,
                bootstrap_alpha=0.05,
                bootstrap_seed=42,
                optimize_alarm_params=optimize_alarm_params,
                p_threshold_grid=p_threshold_grid,
                response_threshold_grid=response_threshold_grid,
                fixed_p_threshold=fixed_p_threshold,
                fixed_response_threshold_days=config["response_threshold"],
                max_gap_days=int(max_gap_days),
                min_magnitude=float(min_magnitude),
            )
            if metrics is None:
                continue

            rows.append(
                {
                    "station": station,
                    "strategy": strategy,
                    "fit_scope": "full_record",
                    "R_score": float(metrics["R_score"]),
                    "Sn": float(metrics["Sn"]),
                    "FAR": float(metrics["FAR"]),
                    "TP": int(metrics.get("TP", 0)),
                    "FP": int(metrics.get("FP", 0)),
                    "FN": int(metrics.get("FN", 0)),
                    "N_eq": int(metrics.get("N_eq", 0)),
                    "N_alarm": int(metrics.get("N_alarm", 0)),
                    "p_threshold": float(metrics.get("p_threshold", np.nan)),
                    "M": int(metrics.get("response_threshold_days", 0)),
                    "num_anomaly_days": int(metrics.get("num_anomaly_days", 0)),
                }
            )

            print(
                f"[{station}] R={rows[-1]['R_score']:.4f}, Sn={rows[-1]['Sn']:.4f}, "
                f"FAR={rows[-1]['FAR']:.4f} (p={rows[-1]['p_threshold']:.2f}, M={rows[-1]['M']})"
            )

    df_out = pd.DataFrame(rows)
    if df_out.empty:
        raise RuntimeError("no valid results for imputation sensitivity")

    mean_rows: list[dict] = []
    metric_cols = ["R_score", "Sn", "FAR", "p_threshold", "M", "num_anomaly_days"]
    count_cols = ["TP", "FP", "FN", "N_eq", "N_alarm"]

    for strategy, g in df_out.groupby("strategy", sort=True):
        mean_row: dict = {
            "station": "MEAN",
            "strategy": str(strategy),
            "fit_scope": "full_record",
        }
        for c in metric_cols:
            mean_row[c] = float(g[c].astype(float).mean())
        for c in count_cols:
            mean_row[c] = int(g[c].astype(int).sum())
        mean_rows.append(mean_row)

    df_out = pd.concat([df_out, pd.DataFrame(mean_rows)], ignore_index=True)
    out_path = RESULTS_DIR / "imputation_sensitivity_results.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    return out_path


def plot_comparison(results: list[dict]) -> None:
    colors = get_color_palette(8)
    color_with_time = colors[4]   # Blue (#0072B2)
    color_no_time = colors[5]     # Vermillion (#D55E00)

    # Nature-style figure size (mm to inches: 180mm = 7.09in for full page width)
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.5))

    stations = [r["station"] for r in results]
    r_with_time = [r["with_time"]["R_score"] for r in results]
    r_no_time = [r["no_time"]["R_score"] for r in results]
    sn_with_time = [r["with_time"]["Sn"] for r in results]
    sn_no_time = [r["no_time"]["Sn"] for r in results]
    far_with_time = [r["with_time"]["FAR"] for r in results]
    far_no_time = [r["no_time"]["FAR"] for r in results]

    x = np.arange(len(stations))
    width = 0.35

    # Panel A: R-score
    ax1 = axes[0]
    bars1 = ax1.bar(
        x - width / 2,
        r_with_time,
        width,
        label="With time features",
        color=color_with_time,
        edgecolor='black',
        linewidth=0.5,
    )
    bars2 = ax1.bar(
        x + width / 2,
        r_no_time,
        width,
        label="Without time features",
        color=color_no_time,
        edgecolor='black',
        linewidth=0.5,
    )
    ax1.set_xlabel("Station")
    ax1.set_ylabel("R-score")
    ax1.set_title("R-score comparison")
    ax1.set_xticks(x)
    ax1.set_xticklabels([station_slug(s) for s in stations], rotation=45, ha="right")
    ax1.legend(loc='upper right', frameon=False)
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5, linewidth=0.5)

    for bar, val in zip(bars1, r_with_time):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5,
        )
    for bar, val in zip(bars2, r_no_time):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5,
        )

    # Panel B: Sensitivity
    ax2 = axes[1]
    ax2.bar(x - width / 2, sn_with_time, width, label="With time",
            color=color_with_time, edgecolor='black', linewidth=0.5)
    ax2.bar(x + width / 2, sn_no_time, width, label="Without time",
            color=color_no_time, edgecolor='black', linewidth=0.5)
    ax2.set_xlabel("Station")
    ax2.set_ylabel("Sensitivity (Sn)")
    ax2.set_title("Sensitivity comparison")
    ax2.set_xticks(x)
    ax2.set_xticklabels([station_slug(s) for s in stations], rotation=45, ha="right")
    ax2.legend(loc='upper right', frameon=False)

    # Panel C: FAR
    ax3 = axes[2]
    ax3.bar(x - width / 2, far_with_time, width, label="With time",
            color=color_with_time, edgecolor='black', linewidth=0.5)
    ax3.bar(x + width / 2, far_no_time, width, label="Without time",
            color=color_no_time, edgecolor='black', linewidth=0.5)
    ax3.set_xlabel("Station")
    ax3.set_ylabel("False-alarm ratio (FAR)")
    ax3.set_title("FAR comparison")
    ax3.set_xticks(x)
    ax3.set_xticklabels([station_slug(s) for s in stations], rotation=45, ha="right")
    ax3.legend(loc='upper right', frameon=False)

    # Add panel labels (A, B, C) in Nature/Science style
    add_panel_labels(axes)

    # Output directory for paper figures
    output_dir = PROJECT_ROOT / "paper" / "paper-final" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files, result = review_and_save_figure(
        fig,
        output_dir / "fig_time_feature_comparison",
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Bar chart comparing R-score, Sensitivity, and FAR metrics with vs without time features across six monitoring stations',
        threshold=9.0,
        on_fail='warn',
    )
    plt.close(fig)

    print(f"Figure saved: {saved_files}")


def plot_feature_importance_comparison(results: list[dict]) -> None:
    colors = get_color_palette(8)
    color_with_time = colors[4]   # Blue (#0072B2)
    color_no_time = colors[5]     # Vermillion (#D55E00)
    color_time_feat = colors[0]   # Orange (#E69F00) for time features

    # Nature-style figure size
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.5))

    all_imp_with_time: dict[str, list[float]] = {}
    all_imp_no_time: dict[str, list[float]] = {}

    for r in results:
        for feat, imp in r["with_time"]["feature_importance"].items():
            all_imp_with_time.setdefault(feat, []).append(float(imp))

        for feat, imp in r["no_time"]["feature_importance"].items():
            all_imp_no_time.setdefault(feat, []).append(float(imp))

    mean_imp_with = {f: float(np.mean(v)) for f, v in all_imp_with_time.items()}
    mean_imp_no = {f: float(np.mean(v)) for f, v in all_imp_no_time.items()}

    sorted_with = sorted(mean_imp_with.items(), key=lambda x: x[1], reverse=True)[:12]
    sorted_no = sorted(mean_imp_no.items(), key=lambda x: x[1], reverse=True)[:12]

    # Panel A: With time features
    ax1 = axes[0]
    features_w = [f[0] for f in sorted_with]
    values_w = [f[1] for f in sorted_with]
    colors_w = [
        color_time_feat if ("year" in f or "month" in f or "day" in f) else color_with_time
        for f in features_w
    ]
    bars1 = ax1.barh(range(len(features_w)), values_w, color=colors_w,
                     edgecolor='black', linewidth=0.5)
    ax1.set_yticks(range(len(features_w)))
    ax1.set_yticklabels(features_w)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean feature importance")
    ax1.set_title("With time features")
    # Add legend for time features
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_with_time, edgecolor='black', label='Geochemical'),
        Patch(facecolor=color_time_feat, edgecolor='black', label='Time'),
    ]
    ax1.legend(handles=legend_elements, loc='lower right', frameon=False)

    # Panel B: Without time features
    ax2 = axes[1]
    features_n = [f[0] for f in sorted_no]
    values_n = [f[1] for f in sorted_no]
    ax2.barh(range(len(features_n)), values_n, color=color_no_time,
             edgecolor='black', linewidth=0.5)
    ax2.set_yticks(range(len(features_n)))
    ax2.set_yticklabels(features_n)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean feature importance")
    ax2.set_title("Without time features")

    # Add panel labels (A, B) in Nature/Science style
    add_panel_labels(axes)

    # Output directory for paper figures
    output_dir = PROJECT_ROOT / "paper" / "paper-final" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files, result = review_and_save_figure(
        fig,
        output_dir / "fig_feature_importance_comparison",
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Horizontal bar chart comparing feature importance rankings with vs without time features',
        threshold=9.0,
        on_fail='warn',
    )
    plt.close(fig)

    print(f"Figure saved: {saved_files}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1.1: time-feature ablation")
    parser.add_argument(
        "--imputation-strategy",
        type=str,
        default="zero",
        choices=["zero", "median_indicator", "ffill"],
        help="缺失处理策略（影响 LOF/GB 的输入）：zero/median_indicator/ffill",
    )
    parser.add_argument(
        "--run-imputation-sensitivity",
        action="store_true",
        help="在同一入口下跑三种 imputation 策略，并输出 supplementary/imputation_sensitivity_results.csv",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=2000,
        help="hindcast 事件层面 bootstrap 次数（station-associated earthquakes）",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="bootstrap 随机种子（用于 Sn/FAR 的重采样）",
    )
    parser.add_argument(
        "--bootstrap-alpha",
        type=float,
        default=0.05,
        help="CI 显著性水平 alpha（默认 0.05 -> 95% CI）",
    )
    parser.add_argument(
        "--optimize-alarm-params",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在同一验证口径下对 (p_threshold, M) 做网格搜索以最大化 R-score",
    )
    parser.add_argument(
        "--fixed-p-threshold",
        type=float,
        default=0.5,
        help="当关闭 --optimize-alarm-params 时使用的固定阈值",
    )
    parser.add_argument(
        "--max-gap-days",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS,
        help="合并异常日为异常段的最大间隔天数（验证口径的一部分）",
    )
    parser.add_argument(
        "--save-daily-proba",
        action="store_true",
        help="保存日级预测概率到 output/supplementary/（每站两份：with_time/no_time）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 80)
    print("Experiment 1.1: Time Feature Analysis")
    print("Comparing model performance with vs without time features")
    print("=" * 80)

    eq_catalog = load_earthquake_catalog(min_magnitude=5.0)
    print(f"\nLoaded {len(eq_catalog)} earthquakes (M≥5.0)")

    if bool(args.run_imputation_sensitivity):
        run_imputation_sensitivity(
            eq_catalog=eq_catalog,
            optimize_alarm_params=bool(args.optimize_alarm_params),
            p_threshold_grid=DEFAULT_P_THRESHOLD_GRID,
            response_threshold_grid=DEFAULT_RESPONSE_THRESHOLD_GRID,
            fixed_p_threshold=float(args.fixed_p_threshold),
            max_gap_days=int(args.max_gap_days),
            min_magnitude=5.0,
        )
        return

    results: list[dict] = []
    for station in STATIONS:
        print(f"\nProcessing: {station}...")
        result = process_station(
            station=station,
            eq_catalog=eq_catalog,
            imputation_strategy=str(args.imputation_strategy),
            bootstrap_n=int(args.bootstrap_n),
            bootstrap_alpha=float(args.bootstrap_alpha),
            bootstrap_seed=int(args.bootstrap_seed),
            optimize_alarm_params=bool(args.optimize_alarm_params),
            p_threshold_grid=DEFAULT_P_THRESHOLD_GRID,
            response_threshold_grid=DEFAULT_RESPONSE_THRESHOLD_GRID,
            fixed_p_threshold=float(args.fixed_p_threshold),
            max_gap_days=int(args.max_gap_days),
            min_magnitude=5.0,
            save_daily_proba=bool(args.save_daily_proba),
        )
        if not result:
            continue

        results.append(result)

        wt = result["with_time"]
        nt = result["no_time"]
        print(
            "  With time:    "
            f"R={wt['R_score']:.4f}, Sn={wt['Sn']:.4f}, FAR={wt['FAR']:.4f} "
            f"(p={wt['p_threshold']:.2f}, M={wt['response_threshold_days']})"
        )
        print(
            "  Without time: "
            f"R={nt['R_score']:.4f}, Sn={nt['Sn']:.4f}, FAR={nt['FAR']:.4f} "
            f"(p={nt['p_threshold']:.2f}, M={nt['response_threshold_days']})"
        )

    if not results:
        print("No valid results!")
        return

    rows: list[dict] = []
    for r in results:
        rows.append(
            {
                "station": r["station"],
                "p_threshold_with_time": r["with_time"]["p_threshold"],
                "p_threshold_no_time": r["no_time"]["p_threshold"],
                "M_with_time": r["with_time"]["response_threshold_days"],
                "M_no_time": r["no_time"]["response_threshold_days"],
                "R_score_with_time": r["with_time"]["R_score"],
                "R_score_no_time": r["no_time"]["R_score"],
                "R_score_diff": r["with_time"]["R_score"] - r["no_time"]["R_score"],
                "Sn_with_time": r["with_time"]["Sn"],
                "Sn_no_time": r["no_time"]["Sn"],
                "FAR_with_time": r["with_time"]["FAR"],
                "FAR_no_time": r["no_time"]["FAR"],
                "TP_with_time": r["with_time"]["TP"],
                "TP_no_time": r["no_time"]["TP"],
                "FP_with_time": r["with_time"]["FP"],
                "FP_no_time": r["no_time"]["FP"],
                "FN_with_time": r["with_time"]["FN"],
                "FN_no_time": r["no_time"]["FN"],
                "N_eq_with_time": r["with_time"]["N_eq"],
                "N_eq_no_time": r["no_time"]["N_eq"],
                "N_alarm_with_time": r["with_time"]["N_alarm"],
                "N_alarm_no_time": r["no_time"]["N_alarm"],
                "alarm_fraction_with_time": r["with_time"].get("alarm_fraction", np.nan),
                "alarm_fraction_no_time": r["no_time"].get("alarm_fraction", np.nan),
                "R_score_ci_low_with_time": r["with_time"].get("R_score_ci_low", np.nan),
                "R_score_ci_high_with_time": r["with_time"].get("R_score_ci_high", np.nan),
                "R_score_ci_low_no_time": r["no_time"].get("R_score_ci_low", np.nan),
                "R_score_ci_high_no_time": r["no_time"].get("R_score_ci_high", np.nan),
                "Sn_ci_low_with_time": r["with_time"].get("Sn_ci_low", np.nan),
                "Sn_ci_high_with_time": r["with_time"].get("Sn_ci_high", np.nan),
                "Sn_ci_low_no_time": r["no_time"].get("Sn_ci_low", np.nan),
                "Sn_ci_high_no_time": r["no_time"].get("Sn_ci_high", np.nan),
                "FAR_ci_low_with_time": r["with_time"].get("FAR_ci_low", np.nan),
                "FAR_ci_high_with_time": r["with_time"].get("FAR_ci_high", np.nan),
                "FAR_ci_low_no_time": r["no_time"].get("FAR_ci_low", np.nan),
                "FAR_ci_high_no_time": r["no_time"].get("FAR_ci_high", np.nan),
                "bootstrap_unit": "station_associated_earthquakes",
                "bootstrap_n": int(args.bootstrap_n),
                "bootstrap_seed": int(args.bootstrap_seed),
                "bootstrap_alpha": float(args.bootstrap_alpha),
            }
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "no_time_features_results.csv", index=False)
    print(f"\nResults saved: {RESULTS_DIR / 'no_time_features_results.csv'}")

    plot_comparison(results)
    plot_feature_importance_comparison(results)

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    mean_r_with = float(results_df["R_score_with_time"].mean())
    mean_r_no = float(results_df["R_score_no_time"].mean())

    print("\nMean R-score:")
    print(f"  With time features:    {mean_r_with:.4f}")
    print(f"  Without time features: {mean_r_no:.4f}")
    print(f"  Difference:            {mean_r_with - mean_r_no:.4f}")

    print("\nMean Sensitivity (Sn):")
    print(f"  With time features:    {results_df['Sn_with_time'].mean():.4f}")
    print(f"  Without time features: {results_df['Sn_no_time'].mean():.4f}")

    print("\nMean FAR:")
    print(f"  With time features:    {results_df['FAR_with_time'].mean():.4f}")
    print(f"  Without time features: {results_df['FAR_no_time'].mean():.4f}")

    print("\n✅ Experiment 1.1 completed!")


if __name__ == "__main__":
    main()
