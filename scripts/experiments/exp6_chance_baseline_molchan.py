"""
实验6: 机会基线（时移零模型） + Molchan/错误图

目的（投稿友好）：
1) 机会基线：在不改变验证口径（事件级 R-score=Sn-FAR + 一对一匹配）的前提下，
   使用“整体时移”的零模型打断告警与地震的时间对齐关系，同时保持告警负担可比：
   - 固定 N_alarm（告警窗数量）与窗口结构（由 anomaly_days->anomaly_periods 产生）
   - 固定 M（响应阈值）与 max_gap_days
2) Molchan/错误图：在固定 M 下，随 p_th 变化报告 miss rate (=1-Sn) 与 alarm fraction
   （告警窗并集覆盖率），用于展示“告警负担-漏报”的权衡曲线。

输出：
- output/supplementary/chance_baseline_time_shift_summary.csv
- output/supplementary/chance_baseline_time_shift_samples.csv
- output/supplementary/molchan_curves.csv
- output/supplementary/fig_chance_baseline_time_shift.pdf
- output/supplementary/fig_molchan_diagram.pdf
- paper/manuscript/table_chance_baseline.tex（供 SI \input）
- paper/manuscript/fig_chance_baseline_time_shift.pdf（供 SI \includegraphics）
- paper/manuscript/fig_molchan_diagram.pdf（供 SI \includegraphics）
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
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "paper"))

from viz_style import apply_publication_style, review_and_save_figure, get_color_palette, add_panel_labels

# Apply publication style at import
apply_publication_style('nature')

from anomaly_detection import merge_continuous_anomalies, validate_prediction
from earthquakes import AssociationRule, associate_earthquakes_to_station
from config.stations import station_slug


OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = OUTPUT_DIR / "supplementary"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PAPER_MANUSCRIPT_DIR = PROJECT_ROOT / "paper" / "manuscript"


STATIONS = ["甘孜", "姑咱海子", "昭觉", "盐源", "攀枝花05井", "西昌32井"]

# 站点–地震关联（与主结果一致）：Dobrovolsky strain radius（uncapped）
ASSOCIATION_RULE = AssociationRule(rule_type="dobrovolsky_uncapped", cap_km=None)

STATION_PAPER_NAME = {
    "甘孜": "Ganzi",
    "姑咱海子": "GuzanHaizi",
    "昭觉": "Zhaojue",
    "盐源": "Yanyuan",
    "攀枝花05井": "Panzhihua05",
    "西昌32井": "Xichang32",
}


# 与 exp1_no_time_features.py 保持一致（仅用于训练概率；告警参数由 no_time_features_results.csv 提供）
BEST_CONFIGS = {
    "甘孜": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
    },
    "姑咱海子": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
    },
    "昭觉": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
    },
    "盐源": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
    },
    "攀枝花05井": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
    },
    "西昌32井": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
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


DEFAULT_P_THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 6: chance baseline + Molchan diagram")
    parser.add_argument(
        "--n-iter",
        type=int,
        default=1000,
        help="时移零模型重复次数（每站）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--max-gap-days",
        type=int,
        default=3,
        help="合并异常日为异常段的最大间隔天数（需与主文口径一致）",
    )
    return parser.parse_args()


def load_earthquake_catalog(min_magnitude: float = 5.0) -> pd.DataFrame:
    df = pd.read_csv(OUTPUT_DIR / "earthquake_catalog.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df[df["magnitude"] >= min_magnitude].copy()


def filter_station_earthquakes(eq_catalog: pd.DataFrame, station_name: str) -> pd.DataFrame:
    return associate_earthquakes_to_station(eq_catalog, station_name, rule=ASSOCIATION_RULE, min_magnitude=0.0)


def load_station_data(station_name: str) -> pd.DataFrame | None:
    feature_file = OUTPUT_DIR / f"features_{station_slug(station_name)}.csv"
    if not feature_file.exists():
        return None
    df = pd.read_csv(feature_file)
    df["date"] = pd.to_datetime(df["date"])
    return df


def create_earthquake_labels(
    df: pd.DataFrame,
    eq_catalog: pd.DataFrame,
    station_name: str,
    precursor_window_days: int = 30,
) -> np.ndarray:
    labels = np.zeros(len(df), dtype=int)
    station_eq = filter_station_earthquakes(eq_catalog, station_name)

    for _, eq in station_eq.iterrows():
        eq_date = pd.to_datetime(eq["date"])
        start_date = eq_date - timedelta(days=precursor_window_days)
        mask = (df["date"] >= start_date) & (df["date"] < eq_date)
        labels[mask] = 1

    return labels


def add_lof_score(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    df_work = df.copy()
    basic_features = ["value", "zscore", "residual_15d"]
    valid_basic = [f for f in basic_features if f in df_work.columns]

    if len(valid_basic) < 2:
        df_work["lof_score"] = 0.0
        return df_work

    X_lof = df_work[valid_basic].fillna(0).values
    scaler_lof = StandardScaler()
    X_lof_scaled = scaler_lof.fit_transform(X_lof)

    lof = LocalOutlierFactor(
        n_neighbors=config["lof_n_neighbors"],
        contamination=config["lof_contamination"],
        novelty=False,
    )
    lof.fit_predict(X_lof_scaled)
    df_work["lof_score"] = -lof.negative_outlier_factor_
    return df_work


def train_calendar_free_proba(
    df: pd.DataFrame,
    eq_catalog: pd.DataFrame,
    station_name: str,
    config: dict,
) -> tuple[np.ndarray, pd.Series]:
    df_work = add_lof_score(df, config)
    labels = create_earthquake_labels(df_work, eq_catalog, station_name, precursor_window_days=30)

    valid_features = [
        f for f in NO_TIME_FEATURES if f in df_work.columns and df_work[f].notna().mean() > 0.5
    ]
    if len(valid_features) < 5:
        raise ValueError(f"站点 {station_name} 有效特征不足：{len(valid_features)}")

    X = df_work[valid_features].fillna(0).values
    y = labels

    pos_ratio = float(y.mean())
    if pos_ratio < 0.01 or pos_ratio > 0.5:
        raise ValueError(f"站点 {station_name} 标签比例异常：pos_ratio={pos_ratio:.4f}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GradientBoostingClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        learning_rate=config["learning_rate"],
        random_state=42,
    )
    model.fit(X_scaled, y)

    proba = model.predict_proba(X_scaled)[:, 1]
    return proba, df_work["date"]


def load_primary_alarm_params() -> pd.DataFrame:
    results_csv = RESULTS_DIR / "no_time_features_results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(
            f"缺少 {results_csv}，请先运行 scripts/experiments/exp1_no_time_features.py 生成主结果。"
        )
    df = pd.read_csv(results_csv)
    needed = {"station", "p_threshold_no_time", "M_no_time"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{results_csv} 缺少列：{sorted(missing)}")
    return df[["station", "p_threshold_no_time", "M_no_time"]].copy()


def shift_dates_no_wrap(
    dates: list[pd.Timestamp],
    shift_days: int,
) -> list[pd.Timestamp]:
    return [pd.to_datetime(d) + timedelta(days=int(shift_days)) for d in dates]


def compute_prediction_windows(
    anomaly_dates: list[pd.Timestamp],
    response_threshold_days: int,
    max_gap_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    periods = merge_continuous_anomalies(anomaly_dates, max_gap_days=max_gap_days)
    windows = []
    for _, end in periods:
        start = pd.to_datetime(end)
        window_end = start + timedelta(days=int(response_threshold_days))
        windows.append((start, window_end))
    return windows


def compute_alarm_fraction_union(
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    monitoring_start: pd.Timestamp,
    monitoring_end: pd.Timestamp,
) -> float:
    if monitoring_end < monitoring_start:
        raise ValueError("monitoring_end 必须 >= monitoring_start")
    monitoring_duration = (monitoring_end - monitoring_start).days + 1
    if monitoring_duration <= 0:
        return 0.0
    if not windows:
        return 0.0

    clipped = []
    for start, end in windows:
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
        if end < monitoring_start or start > monitoring_end:
            continue
        clipped.append((max(start, monitoring_start), min(end, monitoring_end)))

    if not clipped:
        return 0.0

    clipped.sort(key=lambda x: x[0])
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cur_start, cur_end = clipped[0]
    for start, end in clipped[1:]:
        if start <= cur_end + timedelta(days=1):
            cur_end = max(cur_end, end)
            continue
        merged.append((cur_start, cur_end))
        cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))

    covered_days = sum((end - start).days + 1 for start, end in merged)
    return float(covered_days) / float(monitoring_duration)


def run_time_shift_baseline_for_station(
    station: str,
    proba: np.ndarray,
    dates: pd.Series,
    station_eq: pd.DataFrame,
    p_threshold: float,
    response_threshold_days: int,
    max_gap_days: int,
    n_iter: int,
    rng: np.random.Generator,
) -> tuple[dict, pd.DataFrame]:
    anomaly_dates = dates[proba >= p_threshold].tolist()
    monitoring_start = pd.to_datetime(dates.min())
    monitoring_end = pd.to_datetime(dates.max())

    observed = validate_prediction(
        anomaly_dates=anomaly_dates,
        earthquake_catalog=station_eq,
        response_threshold_days=response_threshold_days,
        min_magnitude=5.0,
        max_gap_days=max_gap_days,
    )
    observed = dict(observed)
    observed["station"] = station
    observed["p_threshold"] = float(p_threshold)
    observed["response_threshold_days"] = int(response_threshold_days)

    if not anomaly_dates:
        samples = pd.DataFrame(
            {
                "station": [station] * n_iter,
                "shift_days": [0] * n_iter,
                "R_score": [float("nan")] * n_iter,
            }
        )
        summary = {
            **observed,
            "shift_min_days": 0,
            "shift_max_days": 0,
            "null_mean_R": float("nan"),
            "null_std_R": float("nan"),
            "null_q05_R": float("nan"),
            "null_q95_R": float("nan"),
            "p_value_geq": float("nan"),
            "obs_percentile": float("nan"),
            "n_iter": int(n_iter),
        }
        return summary, samples

    min_anomaly = pd.to_datetime(min(anomaly_dates))
    max_anomaly = pd.to_datetime(max(anomaly_dates))

    shift_min = int((monitoring_start - min_anomaly).days)
    shift_max = int((monitoring_end - max_anomaly).days)

    if shift_min > shift_max:
        raise ValueError(f"{station} shift range invalid: [{shift_min}, {shift_max}]")

    shift_days = rng.integers(low=shift_min, high=shift_max + 1, size=n_iter, endpoint=False)

    r_null = np.zeros(n_iter, dtype=float)
    for i, d in enumerate(shift_days):
        shifted_dates = shift_dates_no_wrap(anomaly_dates, int(d))
        metrics = validate_prediction(
            anomaly_dates=shifted_dates,
            earthquake_catalog=station_eq,
            response_threshold_days=response_threshold_days,
            min_magnitude=5.0,
            max_gap_days=max_gap_days,
        )
        r_null[i] = float(metrics["R_score"])

    r_obs = float(observed["R_score"])
    p_value_geq = float((np.sum(r_null >= r_obs) + 1) / (len(r_null) + 1))
    obs_percentile = float(np.mean(r_null <= r_obs))

    summary = {
        **observed,
        "shift_min_days": shift_min,
        "shift_max_days": shift_max,
        "null_mean_R": float(np.mean(r_null)),
        "null_std_R": float(np.std(r_null, ddof=1)) if len(r_null) > 1 else 0.0,
        "null_q05_R": float(np.quantile(r_null, 0.05)),
        "null_q95_R": float(np.quantile(r_null, 0.95)),
        "p_value_geq": p_value_geq,
        "obs_percentile": obs_percentile,
        "n_iter": int(n_iter),
    }

    samples = pd.DataFrame(
        {
            "station": station,
            "shift_days": shift_days.astype(int),
            "R_score": r_null,
        }
    )
    return summary, samples


def make_baseline_table_tex(summary_df: pd.DataFrame) -> str:
    lines = []
    lines.append("\\begin{table}[htbp]\n")
    lines.append("\\centering\n")
    lines.append(
        "\\caption{Chance baseline using a time-shift null model (station-wise; "
        "fixed $N_{\\mathrm{alarm}}$ and $M$). $p$ values are one-sided: "
        "$\\Pr(R_{\\mathrm{null}}\\ge R_{\\mathrm{obs}})$.}\n"
    )
    lines.append("\\label{tab:si_chance_baseline}\n")
    lines.append("\\begin{tabular}{lrrrr}\n")
    lines.append("\\toprule\n")
    lines.append("Station & $R_{\\mathrm{obs}}$ & $\\mu(R_{\\mathrm{null}})$ & [5\\%,95\\%] & $p$ \\\\\n")
    lines.append("\\midrule\n")

    for _, row in summary_df.iterrows():
        station = STATION_PAPER_NAME[row["station"]]
        r_obs = float(row["R_score"])
        null_mean = float(row["null_mean_R"])
        q05 = float(row["null_q05_R"])
        q95 = float(row["null_q95_R"])
        pval = float(row["p_value_geq"])
        lines.append(f"{station} & {r_obs:.3f} & {null_mean:.3f} & [{q05:.3f},{q95:.3f}] & {pval:.3f} \\\\\n")

    lines.append("\\bottomrule\n")
    lines.append("\\end{tabular}\n")
    lines.append("\\end{table}\n")
    return "".join(lines)


def plot_chance_baseline(
    summary_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot time-shift null model results with publication style."""
    colors = get_color_palette()
    stations = summary_df["station"].tolist()

    # Nature-style figure size (double column ~180mm width)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8))
    axes = axes.flatten()

    for ax, station in zip(axes, stations):
        sample = samples_df[samples_df["station"] == station]["R_score"].astype(float).values
        r_obs = float(summary_df.loc[summary_df["station"] == station, "R_score"].iloc[0])
        p_val = float(summary_df.loc[summary_df["station"] == station, "p_value_geq"].iloc[0])

        # Histogram with Okabe-Ito color
        ax.hist(sample, bins=30, color=colors[1], alpha=0.7, density=True, edgecolor='white', linewidth=0.3)

        # Observed value line
        ax.axvline(r_obs, color=colors[5], lw=1.5, label=f"Observed R = {r_obs:.2f}")

        # Chance line at zero
        ax.axvline(0.0, color='black', lw=0.8, ls="--", alpha=0.6)

        # Station title and p-value annotation
        ax.set_title(STATION_PAPER_NAME[station])
        ax.text(0.95, 0.95, f"p = {p_val:.3f}", transform=ax.transAxes,
                ha='right', va='top', fontsize=6, style='italic')

        ax.set_xlabel("R-score")
        ax.set_ylabel("Density")
        ax.legend(loc="upper left", fontsize=5)

    # Hide unused axes
    for ax in axes[len(stations):]:
        ax.set_visible(False)

    # Add panel labels (A-F) in Nature/Science style
    add_panel_labels(axes[:len(stations)])

    # Common x-label for bottom row
    fig.supxlabel("R-score (null distribution)", fontsize=8)

    # Save using viz_style
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_files, result = review_and_save_figure(
        fig,
        out_path.with_suffix(''),
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Time-shift null model validation: histograms of R-score null distributions for each station with observed values marked. Tests statistical significance of earthquake prediction skill against random chance.',
        threshold=9.0,
        on_fail='warn'
    )
    plt.close(fig)
    return result


def plot_molchan_diagram(
    molchan_df: pd.DataFrame,
    best_params: dict[str, dict],
    out_path: Path,
) -> None:
    """Plot Molchan error diagram with publication style."""
    colors = get_color_palette()

    # Nature-style figure size (2 rows x 3 columns)
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.5), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, (ax, station) in enumerate(zip(axes, STATIONS)):
        station_df = molchan_df[molchan_df["station"] == station].sort_values("alarm_fraction")

        # Main curve
        ax.plot(
            station_df["alarm_fraction"],
            station_df["miss_rate"],
            color=colors[4],  # Blue
            lw=1.2,
            marker="o",
            ms=3,
            markeredgecolor='white',
            markeredgewidth=0.3,
        )

        # Random chance diagonal
        ax.plot([0, 1], [1, 0], color='black', ls="--", lw=0.8, alpha=0.6, label="Random")

        # Mark best operating point
        best = best_params[station]
        best_point = station_df[np.isclose(station_df["p_threshold"], best["p_threshold"])]
        if len(best_point) == 1:
            ax.scatter(
                best_point["alarm_fraction"],
                best_point["miss_rate"],
                s=50,
                marker="*",
                color=colors[5],  # Vermillion
                zorder=3,
                edgecolors='white',
                linewidths=0.5,
                label=f"Best (p={best['p_threshold']:.2f})",
            )
            ax.legend(frameon=False, fontsize=5, loc="upper right")

        # Station title
        ax.set_title(STATION_PAPER_NAME[station], fontsize=7)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)

    # Hide unused axes
    for ax in axes[len(STATIONS):]:
        ax.axis("off")

    # Add panel labels (A-F) in Nature/Science style
    add_panel_labels(axes[:len(STATIONS)])

    # Common axis labels
    fig.text(0.5, 0.02, "Alarm fraction", ha='center', fontsize=8)
    fig.text(0.02, 0.5, "Miss rate (1 - Sn)", va='center', rotation='vertical', fontsize=8)

    # Output directory for paper figures
    out_dir = PROJECT_ROOT / "paper" / "paper-final" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_files, result = review_and_save_figure(
        fig,
        out_dir / "fig_molchan_diagram",
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Molchan error diagram showing miss rate vs alarm fraction trade-off for each station. Diagonal line represents random chance. Star markers indicate optimal operating points.',
        threshold=9.0,
        on_fail='warn',
    )
    plt.close(fig)
    return result


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(int(args.seed))

    eq_catalog = load_earthquake_catalog(min_magnitude=5.0)
    alarm_params_df = load_primary_alarm_params()

    best_params: dict[str, dict] = {}
    for _, row in alarm_params_df.iterrows():
        best_params[row["station"]] = {
            "p_threshold": float(row["p_threshold_no_time"]),
            "M": int(row["M_no_time"]),
        }

    summaries = []
    all_samples = []
    molchan_rows = []

    for station in STATIONS:
        df = load_station_data(station)
        if df is None:
            print(f"Skip {station}: station feature file not found.")
            continue

        config = BEST_CONFIGS[station]
        station_eq = filter_station_earthquakes(eq_catalog, station)

        proba, dates = train_calendar_free_proba(
            df=df,
            eq_catalog=eq_catalog,
            station_name=station,
            config=config,
        )

        p_threshold = best_params[station]["p_threshold"]
        response_threshold_days = best_params[station]["M"]

        summary, samples = run_time_shift_baseline_for_station(
            station=station,
            proba=proba,
            dates=dates,
            station_eq=station_eq,
            p_threshold=p_threshold,
            response_threshold_days=response_threshold_days,
            max_gap_days=int(args.max_gap_days),
            n_iter=int(args.n_iter),
            rng=rng,
        )
        summaries.append(summary)
        all_samples.append(samples)

        monitoring_start = pd.to_datetime(dates.min())
        monitoring_end = pd.to_datetime(dates.max())

        for p_th in DEFAULT_P_THRESHOLD_GRID:
            anomaly_dates = dates[proba >= p_th].tolist()
            metrics = validate_prediction(
                anomaly_dates=anomaly_dates,
                earthquake_catalog=station_eq,
                response_threshold_days=response_threshold_days,
                min_magnitude=5.0,
                max_gap_days=int(args.max_gap_days),
            )
            windows = compute_prediction_windows(
                anomaly_dates=anomaly_dates,
                response_threshold_days=response_threshold_days,
                max_gap_days=int(args.max_gap_days),
            )
            alarm_fraction = compute_alarm_fraction_union(
                windows=windows,
                monitoring_start=monitoring_start,
                monitoring_end=monitoring_end,
            )
            molchan_rows.append(
                {
                    "station": station,
                    "p_threshold": float(p_th),
                    "M": int(response_threshold_days),
                    "R_score": float(metrics["R_score"]),
                    "Sn": float(metrics["Sn"]),
                    "FAR": float(metrics["FAR"]),
                    "miss_rate": float(1.0 - float(metrics["Sn"])),
                    "alarm_fraction": float(alarm_fraction),
                    "N_alarm": int(metrics.get("total_predictions", 0)),
                    "N_eq": int(metrics.get("total_earthquakes", 0)),
                }
            )

        print(
            f"[{station}] R_obs={summary['R_score']:.3f}, p={summary['p_value_geq']:.3f}, "
            f"null_mean={summary['null_mean_R']:.3f}"
        )

    summary_df = pd.DataFrame(summaries)
    samples_df = pd.concat(all_samples, ignore_index=True) if all_samples else pd.DataFrame()
    molchan_df = pd.DataFrame(molchan_rows)

    summary_csv = RESULTS_DIR / "chance_baseline_time_shift_summary.csv"
    samples_csv = RESULTS_DIR / "chance_baseline_time_shift_samples.csv"
    molchan_csv = RESULTS_DIR / "molchan_curves.csv"

    summary_df.to_csv(summary_csv, index=False)
    samples_df.to_csv(samples_csv, index=False)
    molchan_df.to_csv(molchan_csv, index=False)

    # Output to paper-final/figures directory
    PAPER_FIGURES_DIR = PROJECT_ROOT / "paper" / "paper-final" / "figures"
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig_baseline_out = PAPER_FIGURES_DIR / "fig_chance_baseline_time_shift.pdf"

    review_result = plot_chance_baseline(summary_df, samples_df, fig_baseline_out)
    molchan_result = plot_molchan_diagram(molchan_df, best_params, PAPER_FIGURES_DIR / "fig_molchan_diagram.pdf")

    (PAPER_MANUSCRIPT_DIR / "table_chance_baseline.tex").write_text(
        make_baseline_table_tex(summary_df), encoding="utf-8"
    )
    (PAPER_MANUSCRIPT_DIR / "fig_chance_baseline_time_shift.pdf").write_bytes(
        fig_baseline_out.read_bytes()
    )
    (PAPER_MANUSCRIPT_DIR / "fig_molchan_diagram.pdf").write_bytes(
        (PAPER_FIGURES_DIR / "fig_molchan_diagram.pdf").read_bytes()
    )

    print(f"Saved: {summary_csv}")
    print(f"Saved: {samples_csv}")
    print(f"Saved: {molchan_csv}")
    print(f"Saved: {fig_baseline_out}")
    print(f"Saved: {PAPER_FIGURES_DIR / 'fig_molchan_diagram.pdf'}")
    print(f"Saved: {PAPER_MANUSCRIPT_DIR / 'table_chance_baseline.tex'}")
    print(f"Saved: {PAPER_MANUSCRIPT_DIR / 'fig_chance_baseline_time_shift.pdf'}")
    print(f"Saved: {PAPER_MANUSCRIPT_DIR / 'fig_molchan_diagram.pdf'}")


if __name__ == "__main__":
    main()
