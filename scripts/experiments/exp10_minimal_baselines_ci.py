"""
实验10: 最小基线 + 不确定度（bootstrap CI）

目标（审稿人关心点）：
1) 给出“可解释且简单”的最小基线（规则阈值/IQR）与经典异常检测（IForest/One-Class SVM）
2) 在与主模型一致的事件级验证口径下输出 Sn/FAR/R-score
3) 通过 bootstrap（事件层面重采样）给出 95% CI，并报告相对增益 ΔR 的 CI

实现原则（保守少假设）：
- 不引入 STL / statsmodels；用现成的 detrended residual（residual_15d）+ IQR fence
- 不改变主文的验证口径：异常日→异常段（max_gap_days）→告警窗（M）→一对一匹配
- 基线允许在同一验证口径下做小网格校准（hindcast upper bound），并额外保留固定 k=2.0 规则

输出：
- output/supplementary/minimal_baselines_station_metrics.csv
- output/supplementary/minimal_baselines_summary.csv
- output/supplementary/minimal_baselines_bootstrap_means.csv
"""

from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import dataclass
from datetime import timedelta
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomaly_detection import merge_continuous_anomalies
from earthquakes import AssociationRule, associate_earthquakes_to_station
from config.stations import station_slug


OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = OUTPUT_DIR / "supplementary"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


STATIONS = ["甘孜", "姑咱海子", "昭觉", "盐源", "攀枝花05井", "西昌32井"]

STATION_PAPER_NAME = {
    "甘孜": "Ganzi",
    "姑咱海子": "GuzanHaizi",
    "昭觉": "Zhaojue",
    "盐源": "Yanyuan",
    "攀枝花05井": "Panzhihua05",
    "西昌32井": "Xichang32",
}

# 站点–地震关联（与主结果一致）：Dobrovolsky strain radius（uncapped）
ASSOCIATION_RULE = AssociationRule(rule_type="dobrovolsky_uncapped", cap_km=None)

# 与 exp1_no_time_features.py / exp6_chance_baseline_molchan.py 保持一致：仅用于训练概率（主结果阈值来自 no_time_features_results.csv）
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

DEFAULT_RESPONSE_THRESHOLD_GRID = [15, 20, 25, 30, 40, 50, 60]

Z_THRESHOLD_FIXED = 2.0
Z_THRESHOLD_GRID = [2.0, 2.5, 3.0]

IQR_C_FIXED = 1.5
IQR_C_GRID = [1.5, 2.0, 2.5]

IFOREST_CONTAM_GRID = [0.03, 0.05, 0.08, 0.10]
OCSVM_NU_GRID = [0.03, 0.05, 0.08, 0.10]

DETECTOR_FEATURES = ["value", "zscore", "residual_15d"]


def _strip_bom_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lstrip("\ufeff") for c in df.columns]
    return df


def load_station_data(station: str) -> pd.DataFrame:
    f = OUTPUT_DIR / f"features_{station_slug(station)}.csv"
    if not f.exists():
        raise FileNotFoundError(f"Missing station feature file: {f}")
    df = pd.read_csv(f)
    df = _strip_bom_columns(df)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_earthquake_catalog(min_magnitude: float = 5.0) -> pd.DataFrame:
    f = OUTPUT_DIR / "earthquake_catalog.csv"
    if not f.exists():
        raise FileNotFoundError(
            "Missing earthquake catalog. Run scripts/pipeline/earthquake_catalog.py first."
        )
    df = pd.read_csv(f)
    df = _strip_bom_columns(df)
    df["date"] = pd.to_datetime(df["date"])
    return df[df["magnitude"].astype(float) >= float(min_magnitude)].copy()


def filter_station_earthquakes(eq_catalog: pd.DataFrame, station: str) -> pd.DataFrame:
    return associate_earthquakes_to_station(
        eq_catalog, station, rule=ASSOCIATION_RULE, min_magnitude=0.0
    )


def create_earthquake_labels(
    df: pd.DataFrame,
    station_eq: pd.DataFrame,
    precursor_window_days: int = 30,
) -> np.ndarray:
    labels = np.zeros(len(df), dtype=int)
    if station_eq is None or len(station_eq) == 0:
        return labels

    for _, eq in station_eq.iterrows():
        eq_date = pd.to_datetime(eq["date"])
        start_date = eq_date - timedelta(days=int(precursor_window_days))
        mask = (df["date"] >= start_date) & (df["date"] < eq_date)
        labels[mask] = 1
    return labels


def add_lof_score(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    df_work = df.copy()
    basic = [f for f in ["value", "zscore", "residual_15d"] if f in df_work.columns]
    if len(basic) < 2:
        df_work["lof_score"] = 0.0
        return df_work

    X = df_work[basic].fillna(0.0).values
    X_scaled = StandardScaler().fit_transform(X)
    lof = LocalOutlierFactor(
        n_neighbors=int(config["lof_n_neighbors"]),
        contamination=float(config["lof_contamination"]),
        novelty=False,
    )
    lof.fit_predict(X_scaled)
    df_work["lof_score"] = -lof.negative_outlier_factor_
    return df_work


def train_calendar_free_proba(
    df: pd.DataFrame,
    station_eq: pd.DataFrame,
    station: str,
    config: dict,
) -> tuple[np.ndarray, pd.Series]:
    df_work = add_lof_score(df, config)
    labels = create_earthquake_labels(df_work, station_eq, precursor_window_days=30)

    valid_features = [
        f for f in NO_TIME_FEATURES if f in df_work.columns and df_work[f].notna().mean() > 0.5
    ]
    if len(valid_features) < 5:
        raise ValueError(f"站点 {station} 有效特征不足：{len(valid_features)}")

    X = df_work[valid_features].fillna(0.0).values
    y = labels.astype(int)

    pos_ratio = float(y.mean()) if len(y) else 0.0
    if pos_ratio < 0.01 or pos_ratio > 0.5:
        raise ValueError(f"站点 {station} 标签比例异常：pos_ratio={pos_ratio:.4f}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    from sklearn.ensemble import GradientBoostingClassifier

    model = GradientBoostingClassifier(
        n_estimators=int(config["n_estimators"]),
        max_depth=int(config["max_depth"]),
        learning_rate=float(config["learning_rate"]),
        random_state=42,
    )
    model.fit(X_scaled, y)
    proba = model.predict_proba(X_scaled)[:, 1]
    return proba, df_work["date"]


def load_primary_alarm_params() -> pd.DataFrame:
    results_csv = RESULTS_DIR / "no_time_features_results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(
            f"Missing {results_csv}. Run scripts/experiments/exp1_no_time_features.py first."
        )
    df = pd.read_csv(results_csv)
    needed = {"station", "p_threshold_no_time", "M_no_time"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{results_csv} missing columns: {sorted(missing)}")
    return df[["station", "p_threshold_no_time", "M_no_time"]].copy()


def build_prediction_windows_from_periods(
    periods: list[tuple[pd.Timestamp, pd.Timestamp]],
    response_threshold_days: int,
) -> list[tuple[np.datetime64, np.datetime64]]:
    windows: list[tuple[np.datetime64, np.datetime64]] = []
    for _, end in periods:
        start = pd.to_datetime(end)
        window_end = start + timedelta(days=int(response_threshold_days))
        windows.append((start.to_datetime64(), window_end.to_datetime64()))
    windows.sort(key=lambda x: x[0])
    return windows


def match_one_to_one(
    prediction_windows: list[tuple[np.datetime64, np.datetime64]],
    earthquake_dates_sorted: np.ndarray,
) -> tuple[int, int, int]:
    tp = 0
    fp = 0
    eq_ptr = 0
    n_eq = int(len(earthquake_dates_sorted))

    for start, end in prediction_windows:
        while eq_ptr < n_eq and earthquake_dates_sorted[eq_ptr] < start:
            eq_ptr += 1
        if eq_ptr < n_eq and earthquake_dates_sorted[eq_ptr] <= end:
            tp += 1
            eq_ptr += 1
        else:
            fp += 1

    fn = n_eq - tp
    return tp, fp, fn


def match_one_to_one_flags(
    prediction_windows: list[tuple[np.datetime64, np.datetime64]],
    earthquake_dates_sorted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (window_is_tp, eq_is_detected) 的布尔数组。"""
    n_win = int(len(prediction_windows))
    n_eq = int(len(earthquake_dates_sorted))

    win_tp = np.zeros(n_win, dtype=bool)
    eq_detected = np.zeros(n_eq, dtype=bool)

    eq_ptr = 0
    for i, (start, end) in enumerate(prediction_windows):
        while eq_ptr < n_eq and earthquake_dates_sorted[eq_ptr] < start:
            eq_ptr += 1
        if eq_ptr < n_eq and earthquake_dates_sorted[eq_ptr] <= end:
            win_tp[i] = True
            eq_detected[eq_ptr] = True
            eq_ptr += 1
    return win_tp, eq_detected


def compute_metrics_from_windows(
    prediction_windows: list[tuple[np.datetime64, np.datetime64]],
    earthquake_dates_sorted: np.ndarray,
) -> dict:
    tp, fp, fn = match_one_to_one(prediction_windows, earthquake_dates_sorted)
    n_eq = int(len(earthquake_dates_sorted))
    n_pred = int(len(prediction_windows))

    sn = tp / n_eq if n_eq > 0 else 0.0
    far = fp / (tp + fp) if (tp + fp) > 0 else 1.0
    r_score = float(sn - far)
    win_tp, eq_detected = match_one_to_one_flags(prediction_windows, earthquake_dates_sorted)
    return {
        "Sn": float(sn),
        "FAR": float(far),
        "R_score": float(r_score),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "total_earthquakes": int(n_eq),
        "total_predictions": int(n_pred),
        "_window_is_tp": win_tp,
        "_eq_is_detected": eq_detected,
    }


def _pick_best_by_rscore(candidates: list[dict]) -> dict:
    def score_key(c: dict) -> tuple:
        return (
            float(c["R_score"]),
            -float(c["FAR"]),
            float(c["Sn"]),
            -int(c.get("total_predictions", 0)),
            -int(c.get("response_threshold_days", 0)),
        )

    return max(candidates, key=score_key)


def anomaly_dates_residual_zscore(df: pd.DataFrame, k: float) -> list[pd.Timestamp]:
    if "residual_zscore" not in df.columns:
        return []
    s = pd.to_numeric(df["residual_zscore"], errors="coerce")
    mask = s.notna() & (s.abs() >= float(k))
    return df.loc[mask, "date"].tolist()


def anomaly_dates_iqr(df: pd.DataFrame, c: float) -> list[pd.Timestamp]:
    if "residual_15d" not in df.columns:
        return []
    s = pd.to_numeric(df["residual_15d"], errors="coerce")
    s_valid = s.dropna()
    if len(s_valid) == 0:
        return []
    q1 = float(np.quantile(s_valid, 0.25))
    q3 = float(np.quantile(s_valid, 0.75))
    iqr = float(q3 - q1)
    if not np.isfinite(iqr) or iqr <= 0:
        return []
    lo = q1 - float(c) * iqr
    hi = q3 + float(c) * iqr
    mask = s.notna() & ((s < lo) | (s > hi))
    return df.loc[mask, "date"].tolist()


def anomaly_dates_iforest(df: pd.DataFrame, contamination: float) -> list[pd.Timestamp]:
    cols = [c for c in DETECTOR_FEATURES if c in df.columns]
    if len(cols) < 2:
        return []
    X = df[cols].fillna(0.0).values
    X_scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(
        n_estimators=200,
        contamination=float(contamination),
        random_state=42,
        n_jobs=-1,
    )
    pred = model.fit_predict(X_scaled)
    return df.loc[pred == -1, "date"].tolist()


def anomaly_dates_ocsvm(df: pd.DataFrame, nu: float) -> list[pd.Timestamp]:
    cols = [c for c in DETECTOR_FEATURES if c in df.columns]
    if len(cols) < 2:
        return []
    X = df[cols].fillna(0.0).values
    X_scaled = StandardScaler().fit_transform(X)
    model = OneClassSVM(nu=float(nu), kernel="rbf", gamma="scale")
    pred = model.fit_predict(X_scaled)
    return df.loc[pred == -1, "date"].tolist()


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    method_name: str


def evaluate_method(
    *,
    method: MethodSpec,
    anomaly_periods: list[tuple[pd.Timestamp, pd.Timestamp]],
    num_anomaly_days: int,
    earthquake_dates_sorted: np.ndarray,
    response_threshold_days: int,
    max_gap_days: int,
    extra: dict,
) -> dict:
    windows = build_prediction_windows_from_periods(
        periods=anomaly_periods, response_threshold_days=response_threshold_days
    )
    metrics = compute_metrics_from_windows(windows, earthquake_dates_sorted)
    return {
        "method_id": method.method_id,
        "method": method.method_name,
        "response_threshold_days": int(response_threshold_days),
        "max_gap_days": int(max_gap_days),
        "num_anomaly_days": int(num_anomaly_days),
        **metrics,
        **extra,
        "_prediction_windows": windows,
    }


def format_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "--"
    mean_s = f"{mean:.{digits}f}"
    lo_s = f"{lo:.{digits}f}" if np.isfinite(lo) else "--"
    hi_s = f"{hi:.{digits}f}" if np.isfinite(hi) else "--"
    return f"{mean_s} [{lo_s}, {hi_s}]"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 10: minimal baselines + bootstrap CI")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap次数（事件层面重采样）")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--max-gap-days", type=int, default=3, help="合并异常日为异常段的最大间隔天数")
    p.add_argument("--min-magnitude", type=float, default=5.0, help="地震最小震级阈值")
    return p.parse_args()


def _stable_int_seed(key: str) -> int:
    # 使用稳定 hash（避免 Python hash 随机化导致跨进程不一致）
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(int(args.seed))

    eq_catalog = load_earthquake_catalog(min_magnitude=float(args.min_magnitude))
    alarm_params_df = load_primary_alarm_params()
    alarm_params = {
        row["station"]: {"p_th": float(row["p_threshold_no_time"]), "M": int(row["M_no_time"])}
        for _, row in alarm_params_df.iterrows()
    }

    methods = [
        MethodSpec("full_lof_gb", "LOF+GB (primary; calibrated $p_{th},M$)"),
        MethodSpec("z_fixed", "Rule: $|z_{res}|\\ge 2$ (fixed $k=2$, $M=30$)"),
        MethodSpec("z_tuned", "Rule: $|z_{res}|\\ge k$ (tuned $k,M$)"),
        MethodSpec("iqr_fixed", "Rule: residual + IQR (fixed $c=1.5$, $M=30$)"),
        MethodSpec("iqr_tuned", "Rule: residual + IQR (tuned $c,M$)"),
        MethodSpec("iforest_tuned", "Isolation Forest (tuned $contamination,M$)"),
        MethodSpec("ocsvm_tuned", "One-Class SVM (tuned $\\nu,M$)"),
    ]

    station_rows: list[dict] = []
    boot_mean_rows: list[dict] = []

    # paired bootstrap：每个 station 生成一次 earthquake resampling 索引，所有方法共享（用于 Sn）
    station_boot_cache: dict[str, dict] = {}

    for station in STATIONS:
        df_station = load_station_data(station)
        station_eq = filter_station_earthquakes(eq_catalog, station)
        eq_dates = pd.to_datetime(station_eq["date"]).sort_values()
        eq_dates_arr = eq_dates.to_numpy(dtype="datetime64[ns]")

        n_eq = int(len(eq_dates_arr))
        rng_eq = np.random.default_rng(int(args.seed) + _stable_int_seed(f"eq|{station}"))
        boot_indices = (
            rng_eq.integers(low=0, high=n_eq, size=(int(args.n_boot), n_eq), endpoint=False)
            if n_eq > 0
            else np.zeros((int(args.n_boot), 0), dtype=int)
        )
        station_boot_cache[station] = {
            "eq_dates_arr": eq_dates_arr,
            "boot_indices": boot_indices,
            "n_eq": n_eq,
        }

        # ===== 主模型（用主结果阈值）=====
        if station not in alarm_params:
            raise ValueError(f"Missing alarm params for station: {station}")
        p_th = float(alarm_params[station]["p_th"])
        M_full = int(alarm_params[station]["M"])

        cfg = BEST_CONFIGS[station]
        proba, dates = train_calendar_free_proba(
            df=df_station, station_eq=station_eq, station=station, config=cfg
        )
        anomaly_dates_full = dates[proba >= p_th].tolist()
        periods_full = merge_continuous_anomalies(
            anomaly_dates_full, max_gap_days=int(args.max_gap_days)
        )

        full_row = evaluate_method(
            method=methods[0],
            anomaly_periods=periods_full,
            num_anomaly_days=len(anomaly_dates_full),
            earthquake_dates_sorted=eq_dates_arr,
            response_threshold_days=M_full,
            max_gap_days=int(args.max_gap_days),
            extra={
                "station": station,
                "station_name": STATION_PAPER_NAME[station],
                "p_th": p_th,
                "k": np.nan,
                "c": np.nan,
                "contamination": np.nan,
                "nu": np.nan,
            },
        )
        station_rows.append(full_row)

        # ===== 规则基线：residual_zscore =====
        # 固定 k=2, M=30
        anomaly_dates_z_fixed = anomaly_dates_residual_zscore(df_station, k=Z_THRESHOLD_FIXED)
        periods_z_fixed = merge_continuous_anomalies(
            anomaly_dates_z_fixed, max_gap_days=int(args.max_gap_days)
        )
        station_rows.append(
            evaluate_method(
                method=methods[1],
                anomaly_periods=periods_z_fixed,
                num_anomaly_days=len(anomaly_dates_z_fixed),
                earthquake_dates_sorted=eq_dates_arr,
                response_threshold_days=30,
                max_gap_days=int(args.max_gap_days),
                extra={
                    "station": station,
                    "station_name": STATION_PAPER_NAME[station],
                    "p_th": np.nan,
                    "k": float(Z_THRESHOLD_FIXED),
                    "c": np.nan,
                    "contamination": np.nan,
                    "nu": np.nan,
                },
            )
        )

        # tuned k,M
        candidates = []
        for k in Z_THRESHOLD_GRID:
            anomaly_dates_k = anomaly_dates_residual_zscore(df_station, k=k)
            periods_k = merge_continuous_anomalies(
                anomaly_dates_k, max_gap_days=int(args.max_gap_days)
            )
            for M in DEFAULT_RESPONSE_THRESHOLD_GRID:
                row = evaluate_method(
                    method=methods[2],
                    anomaly_periods=periods_k,
                    num_anomaly_days=len(anomaly_dates_k),
                    earthquake_dates_sorted=eq_dates_arr,
                    response_threshold_days=int(M),
                    max_gap_days=int(args.max_gap_days),
                    extra={
                        "station": station,
                        "station_name": STATION_PAPER_NAME[station],
                        "p_th": np.nan,
                        "k": float(k),
                        "c": np.nan,
                        "contamination": np.nan,
                        "nu": np.nan,
                    },
                )
                candidates.append(row)
        best = _pick_best_by_rscore(candidates)
        station_rows.append(best)

        # ===== 规则基线：residual_15d + IQR fence =====
        anomaly_dates_iqr_fixed = anomaly_dates_iqr(df_station, c=IQR_C_FIXED)
        periods_iqr_fixed = merge_continuous_anomalies(
            anomaly_dates_iqr_fixed, max_gap_days=int(args.max_gap_days)
        )
        station_rows.append(
            evaluate_method(
                method=methods[3],
                anomaly_periods=periods_iqr_fixed,
                num_anomaly_days=len(anomaly_dates_iqr_fixed),
                earthquake_dates_sorted=eq_dates_arr,
                response_threshold_days=30,
                max_gap_days=int(args.max_gap_days),
                extra={
                    "station": station,
                    "station_name": STATION_PAPER_NAME[station],
                    "p_th": np.nan,
                    "k": np.nan,
                    "c": float(IQR_C_FIXED),
                    "contamination": np.nan,
                    "nu": np.nan,
                },
            )
        )

        candidates = []
        for c in IQR_C_GRID:
            anomaly_dates_c = anomaly_dates_iqr(df_station, c=c)
            periods_c = merge_continuous_anomalies(
                anomaly_dates_c, max_gap_days=int(args.max_gap_days)
            )
            for M in DEFAULT_RESPONSE_THRESHOLD_GRID:
                row = evaluate_method(
                    method=methods[4],
                    anomaly_periods=periods_c,
                    num_anomaly_days=len(anomaly_dates_c),
                    earthquake_dates_sorted=eq_dates_arr,
                    response_threshold_days=int(M),
                    max_gap_days=int(args.max_gap_days),
                    extra={
                        "station": station,
                        "station_name": STATION_PAPER_NAME[station],
                        "p_th": np.nan,
                        "k": np.nan,
                        "c": float(c),
                        "contamination": np.nan,
                        "nu": np.nan,
                    },
                )
                candidates.append(row)
        best = _pick_best_by_rscore(candidates)
        station_rows.append(best)

        # ===== 经典异常检测：IForest =====
        candidates = []
        for cont in IFOREST_CONTAM_GRID:
            anomaly_dates_det = anomaly_dates_iforest(df_station, contamination=float(cont))
            periods_det = merge_continuous_anomalies(
                anomaly_dates_det, max_gap_days=int(args.max_gap_days)
            )
            for M in DEFAULT_RESPONSE_THRESHOLD_GRID:
                row = evaluate_method(
                    method=methods[5],
                    anomaly_periods=periods_det,
                    num_anomaly_days=len(anomaly_dates_det),
                    earthquake_dates_sorted=eq_dates_arr,
                    response_threshold_days=int(M),
                    max_gap_days=int(args.max_gap_days),
                    extra={
                        "station": station,
                        "station_name": STATION_PAPER_NAME[station],
                        "p_th": np.nan,
                        "k": np.nan,
                        "c": np.nan,
                        "contamination": float(cont),
                        "nu": np.nan,
                    },
                )
                candidates.append(row)
        best = _pick_best_by_rscore(candidates)
        station_rows.append(best)

        # ===== 经典异常检测：One-Class SVM =====
        candidates = []
        for nu in OCSVM_NU_GRID:
            anomaly_dates_det = anomaly_dates_ocsvm(df_station, nu=float(nu))
            periods_det = merge_continuous_anomalies(
                anomaly_dates_det, max_gap_days=int(args.max_gap_days)
            )
            for M in DEFAULT_RESPONSE_THRESHOLD_GRID:
                row = evaluate_method(
                    method=methods[6],
                    anomaly_periods=periods_det,
                    num_anomaly_days=len(anomaly_dates_det),
                    earthquake_dates_sorted=eq_dates_arr,
                    response_threshold_days=int(M),
                    max_gap_days=int(args.max_gap_days),
                    extra={
                        "station": station,
                        "station_name": STATION_PAPER_NAME[station],
                        "p_th": np.nan,
                        "k": np.nan,
                        "c": np.nan,
                        "contamination": np.nan,
                        "nu": float(nu),
                    },
                )
                candidates.append(row)
        best = _pick_best_by_rscore(candidates)
        station_rows.append(best)

        print(f"[{station}] N_eq={n_eq}")

    # ===== 汇总与 CI（paired bootstrap）=====
    station_df = pd.DataFrame(station_rows).copy()
    # internal字段：避免 pandas 自动展开
    for col in ["_prediction_windows", "_window_is_tp", "_eq_is_detected"]:
        station_df[col] = station_df[col].astype(object)

    # 先计算每个 station+method 的 bootstrap 分布（Sn 共享 earthquake resampling；FAR 用 windows 的 FP 率）
    station_boot: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (station, method_id), g in station_df.groupby(["station", "method_id"]):
        cache = station_boot_cache[station]
        boot_indices = cache["boot_indices"]
        n_eq = int(cache["n_eq"])

        eq_detected = np.asarray(g["_eq_is_detected"].iloc[0], dtype=bool)
        fp = int(g["FP"].iloc[0])
        n_win = int(g["total_predictions"].iloc[0])

        if n_eq > 0:
            sn_boot = eq_detected[boot_indices].mean(axis=1).astype(float)
        else:
            sn_boot = np.zeros(int(args.n_boot), dtype=float)

        if n_win > 0:
            far_rate = float(fp) / float(n_win)
            rng_far = np.random.default_rng(
                int(args.seed) + _stable_int_seed(f"far|{station}|{method_id}")
            )
            fp_boot = rng_far.binomial(n=n_win, p=far_rate, size=int(args.n_boot)).astype(float)
            far_boot = fp_boot / float(n_win)
        else:
            far_boot = np.ones(int(args.n_boot), dtype=float)

        r_boot = sn_boot - far_boot
        station_boot[(station, method_id)] = {"Sn": sn_boot, "FAR": far_boot, "R_score": r_boot}

    # mean across stations for each boot_id and method_id
    boot_mean_rows = []
    for method in methods:
        arrays = [
            station_boot[(s, method.method_id)]
            for s in STATIONS
            if (s, method.method_id) in station_boot
        ]
        sn_stack = np.vstack([a["Sn"] for a in arrays])
        far_stack = np.vstack([a["FAR"] for a in arrays])
        r_stack = np.vstack([a["R_score"] for a in arrays])

        sn_mean = sn_stack.mean(axis=0)
        far_mean = far_stack.mean(axis=0)
        r_mean = r_stack.mean(axis=0)

        for b in range(int(args.n_boot)):
            boot_mean_rows.append(
                {
                    "boot_id": b,
                    "method_id": method.method_id,
                    "Sn": float(sn_mean[b]),
                    "FAR": float(far_mean[b]),
                    "R_score": float(r_mean[b]),
                }
            )
    boot_mean_df = pd.DataFrame(boot_mean_rows)

    # 生成 summary（mean + CI）
    summary_rows = []
    for method in methods:
        obs = station_df[station_df["method_id"] == method.method_id]
        boot = boot_mean_df[boot_mean_df["method_id"] == method.method_id].copy()

        r_mean = float(obs["R_score"].mean())
        sn_mean = float(obs["Sn"].mean())
        far_mean = float(obs["FAR"].mean())

        r_lo, r_hi = np.quantile(boot["R_score"].astype(float), [0.025, 0.975])
        sn_lo, sn_hi = np.quantile(boot["Sn"].astype(float), [0.025, 0.975])
        far_lo, far_hi = np.quantile(boot["FAR"].astype(float), [0.025, 0.975])

        summary_rows.append(
            {
                "method_id": method.method_id,
                "method": method.method_name,
                "R_mean": r_mean,
                "R_ci_low": float(r_lo),
                "R_ci_high": float(r_hi),
                "Sn_mean": sn_mean,
                "Sn_ci_low": float(sn_lo),
                "Sn_ci_high": float(sn_hi),
                "FAR_mean": far_mean,
                "FAR_ci_low": float(far_lo),
                "FAR_ci_high": float(far_hi),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # ΔR: full - baseline（paired by boot_id）
    full_boot = boot_mean_df[boot_mean_df["method_id"] == "full_lof_gb"][
        ["boot_id", "R_score"]
    ].rename(columns={"R_score": "R_full"})
    delta_rows = []
    for method in methods:
        if method.method_id == "full_lof_gb":
            continue
        base_boot = boot_mean_df[boot_mean_df["method_id"] == method.method_id][
            ["boot_id", "R_score"]
        ].rename(columns={"R_score": "R_base"})
        merged = full_boot.merge(base_boot, on="boot_id", how="inner")
        d = (merged["R_full"] - merged["R_base"]).astype(float).values
        lo, hi = np.quantile(d, [0.025, 0.975])
        delta_rows.append(
            {
                "method_id": method.method_id,
                "dR_mean": float(np.mean(d)),
                "dR_ci_low": float(lo),
                "dR_ci_high": float(hi),
            }
        )
    delta_df = pd.DataFrame(delta_rows)
    summary_df = summary_df.merge(delta_df, on="method_id", how="left")

    # ===== 输出 =====
    # station-level：不输出 prediction_windows（太大），只保留统计字段
    station_out = station_df.drop(
        columns=["_prediction_windows", "_window_is_tp", "_eq_is_detected"]
    ).copy()
    station_csv = RESULTS_DIR / "minimal_baselines_station_metrics.csv"
    summary_csv = RESULTS_DIR / "minimal_baselines_summary.csv"
    boot_mean_csv = RESULTS_DIR / "minimal_baselines_bootstrap_means.csv"

    station_out.to_csv(station_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    boot_mean_df.to_csv(boot_mean_csv, index=False)

    print(f"Saved: {station_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {boot_mean_csv}")

    # ===== 打印 LaTeX 表（便于粘贴进 SI；本仓库约定表格写入 .tex 源文件）=====
    order = [
        "full_lof_gb",
        "z_fixed",
        "z_tuned",
        "iqr_fixed",
        "iqr_tuned",
        "iforest_tuned",
        "ocsvm_tuned",
    ]
    summary_df = summary_df.set_index("method_id").reindex(order).reset_index()

    lines = []
    lines.append("\\begin{table}[htbp]\n")
    lines.append("\\centering\n")
    lines.append(
        "\\caption{Rule-based and classical anomaly-detection baselines under the same hindcast "
        "benchmark (mean across stations). Metrics use the same event-based one-to-one alarm-window "
        "matching rule. 95\\% CIs are computed by bootstrap resampling of station-associated earthquakes "
        f"(B={int(args.n_boot)}) via event-level resampling while holding each method's alarm windows fixed. "
        "$\\Delta R$ reports the paired "
        "difference relative to the primary LOF+GB model (mean across stations).}\n"
    )
    lines.append("\\label{tab:si_minimal_baselines_ci}\n")
    lines.append("\\begin{tabular}{lcccc}\n")
    lines.append("\\toprule\n")
    lines.append(
        "Method & $R$ (mean [CI]) & Sn (mean [CI]) & FAR (mean [CI]) & $\\Delta R$ (mean [CI]) \\\\\n"
    )
    lines.append("\\midrule\n")

    for _, row in summary_df.iterrows():
        method = row["method"]
        r_cell = format_ci(row["R_mean"], row["R_ci_low"], row["R_ci_high"], digits=3)
        sn_cell = format_ci(row["Sn_mean"], row["Sn_ci_low"], row["Sn_ci_high"], digits=3)
        far_cell = format_ci(row["FAR_mean"], row["FAR_ci_low"], row["FAR_ci_high"], digits=3)
        if pd.isna(row.get("dR_mean", np.nan)):
            d_cell = "--"
        else:
            d_cell = format_ci(row["dR_mean"], row["dR_ci_low"], row["dR_ci_high"], digits=3)
        lines.append(f"{method} & {r_cell} & {sn_cell} & {far_cell} & {d_cell} \\\\\n")

    lines.append("\\bottomrule\n")
    lines.append("\\end{tabular}\n")
    lines.append("\\end{table}\n")

    latex_path = RESULTS_DIR / "table_minimal_baselines_ci.tex"
    latex_path.write_text("".join(lines), encoding="utf-8")
    print(f"Saved LaTeX table snippet: {latex_path}")


if __name__ == "__main__":
    main()
