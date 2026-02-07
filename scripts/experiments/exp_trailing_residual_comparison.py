"""
Experiment: Centered vs Trailing Residual Hindcast Comparison
-------------------------------------------------------------
Quantifies the contribution of centered-window leakage to hindcast R-score
by replacing the centered 15-day MA residual with a trailing (causal) one,
then re-running the full hindcast pipeline (same calibration grid).

Output:
  - output/supplementary/trailing_residual_comparison.csv
  - Console summary table
"""
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from datetime import timedelta

from anomaly_detection import validate_prediction
from earthquakes import AssociationRule, associate_earthquakes_to_station
from config.stations import station_slug, STATION_CONFIG
from config.paths import DATA_DIR, OUTPUT_DIR

# ---------- constants (mirrors exp3_ablation.py) ----------
STATIONS = ['甘孜', '姑咱海子', '昭觉', '盐源', '攀枝花05井', '西昌32井']
ASSOCIATION_RULE = AssociationRule(rule_type="dobrovolsky_uncapped", cap_km=None)
P_THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
RESPONSE_THRESHOLD_GRID = [15, 20, 25, 30, 40, 50, 60]
MAX_GAP_DAYS = 3

BEST_CONFIGS = {
    '甘孜':       {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1,
                   'lof_contamination': 0.08, 'lof_n_neighbors': 20},
    '姑咱海子':   {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                   'lof_contamination': 0.08, 'lof_n_neighbors': 20},
    '昭觉':       {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                   'lof_contamination': 0.10, 'lof_n_neighbors': 30},
    '盐源':       {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                   'lof_contamination': 0.10, 'lof_n_neighbors': 30},
    '攀枝花05井': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                   'lof_contamination': 0.08, 'lof_n_neighbors': 20},
    '西昌32井':   {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                   'lof_contamination': 0.10, 'lof_n_neighbors': 30},
}

FULL_FEATURES = [
    'value', 'zscore', 'residual_15d', 'residual_zscore',
    'std_7d', 'std_15d', 'std_30d', 'daily_change_rate',
    'hurst_30d', 'hurst_60d', 'hurst_90d', 'lof_score',
]

# ---------- helpers ----------

def load_earthquake_catalog(min_magnitude: float = 5.0) -> pd.DataFrame:
    df = pd.read_csv(OUTPUT_DIR / 'earthquake_catalog.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df[df['magnitude'] >= min_magnitude]


def load_features(station_name: str) -> pd.DataFrame | None:
    """Load the existing centered-residual features CSV."""
    slug = station_slug(station_name)
    for cand in [OUTPUT_DIR / f"features_{station_name}.csv",
                 OUTPUT_DIR / f"features_{slug}.csv"]:
        if cand.exists():
            df = pd.read_csv(cand)
            df['date'] = pd.to_datetime(df['date'])
            return df
    return None


def replace_residual_with_trailing(df: pd.DataFrame) -> pd.DataFrame:
    """Swap centered residual with trailing (causal) residual."""
    df = df.copy()
    # Trailing 15-day MA (right-aligned = default pandas rolling)
    ma_trailing = df['value'].rolling(window=15, min_periods=1, center=False).mean()
    df['residual_15d'] = df['value'] - ma_trailing
    # Recompute residual z-score
    mu = df['residual_15d'].mean()
    sigma = df['residual_15d'].std()
    df['residual_zscore'] = (df['residual_15d'] - mu) / sigma if sigma > 0 else 0.0
    return df


def create_labels(df, eq_catalog, station_name, precursor_window=30):
    labels = np.zeros(len(df))
    station_eq = associate_earthquakes_to_station(
        eq_catalog, station_name, rule=ASSOCIATION_RULE, min_magnitude=0.0)
    for _, eq in station_eq.iterrows():
        eq_date = eq['date']
        start_date = eq_date - timedelta(days=precursor_window)
        mask = (df['date'] >= start_date) & (df['date'] < eq_date)
        labels[mask] = 1
    return labels


def run_hindcast(df: pd.DataFrame, eq_catalog: pd.DataFrame,
                 station_name: str, config: dict) -> dict | None:
    """Run a single hindcast with grid-search calibration (same as exp3_ablation Full Model)."""
    # LOF score
    basic_features = ['value', 'zscore', 'residual_15d']
    valid_basic = [f for f in basic_features if f in df.columns]
    if len(valid_basic) >= 2:
        X_lof = df[valid_basic].fillna(0).values
        scaler_lof = StandardScaler()
        X_lof_scaled = scaler_lof.fit_transform(X_lof)
        lof = LocalOutlierFactor(
            n_neighbors=config['lof_n_neighbors'],
            contamination=config['lof_contamination'],
            novelty=False)
        lof.fit_predict(X_lof_scaled)
        df = df.copy()
        df['lof_score'] = -lof.negative_outlier_factor_
    else:
        df = df.copy()
        df['lof_score'] = 0

    labels = create_labels(df, eq_catalog, station_name)
    valid_features = [f for f in FULL_FEATURES
                      if f in df.columns and df[f].notna().mean() > 0.5]
    if len(valid_features) < 3:
        return None

    X = df[valid_features].fillna(0).values
    y = labels
    pos_ratio = y.mean()
    if pos_ratio < 0.01 or pos_ratio > 0.5:
        return None

    station_eq = associate_earthquakes_to_station(
        eq_catalog, station_name, rule=ASSOCIATION_RULE, min_magnitude=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = GradientBoostingClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        random_state=42)
    model.fit(X_scaled, y)
    proba = model.predict_proba(X_scaled)[:, 1]
    dates = df['date']

    def score_key(m):
        p_th = m.get('p_threshold', 0.5)
        if p_th is None or (isinstance(p_th, float) and np.isnan(p_th)):
            p_th = 0.5
        return (float(m.get('R_score', -np.inf)),
                -float(m.get('FAR', 1.0)),
                float(m.get('Sn', 0.0)),
                -int(m.get('response_threshold_days', 0)),
                float(p_th))

    best = None
    for p_th in P_THRESHOLD_GRID:
        anomaly_mask = proba >= p_th
        anomaly_dates = dates[anomaly_mask].tolist()
        for m_days in RESPONSE_THRESHOLD_GRID:
            metrics = validate_prediction(
                anomaly_dates=anomaly_dates,
                earthquake_catalog=station_eq,
                response_threshold_days=m_days,
                min_magnitude=5.0,
                max_gap_days=MAX_GAP_DAYS)
            metrics = dict(metrics)
            metrics['p_threshold'] = float(p_th)
            metrics['response_threshold_days'] = int(m_days)
            if best is None or score_key(metrics) > score_key(best):
                best = metrics

    if best is None:
        return None
    best['station'] = station_name
    return best


# ---------- main ----------
def main():
    print("=" * 70)
    print("Centered vs Trailing Residual – Hindcast Comparison")
    print("=" * 70)

    eq_catalog = load_earthquake_catalog(min_magnitude=5.0)
    print(f"Loaded {len(eq_catalog)} earthquakes (M≥5.0)\n")

    rows = []
    for station in STATIONS:
        df = load_features(station)
        if df is None:
            print(f"[SKIP] {station}: features CSV not found")
            continue
        config = BEST_CONFIGS.get(station, BEST_CONFIGS['昭觉'])

        # --- centered (original) ---
        res_c = run_hindcast(df, eq_catalog, station, config)
        if res_c is None:
            print(f"[SKIP] {station}: centered hindcast failed")
            continue

        # --- trailing ---
        df_trailing = replace_residual_with_trailing(df)
        res_t = run_hindcast(df_trailing, eq_catalog, station, config)
        if res_t is None:
            print(f"[SKIP] {station}: trailing hindcast failed")
            continue

        slug = station_slug(station)
        delta_R = res_t['R_score'] - res_c['R_score']
        rows.append({
            'station': slug,
            'R_centered': res_c['R_score'],
            'Sn_centered': res_c['Sn'],
            'FAR_centered': res_c['FAR'],
            'pth_centered': res_c['p_threshold'],
            'M_centered': res_c['response_threshold_days'],
            'R_trailing': res_t['R_score'],
            'Sn_trailing': res_t['Sn'],
            'FAR_trailing': res_t['FAR'],
            'pth_trailing': res_t['p_threshold'],
            'M_trailing': res_t['response_threshold_days'],
            'delta_R': delta_R,
        })
        print(f"  {slug:15s}  Rc={res_c['R_score']:+.3f}  Rt={res_t['R_score']:+.3f}  ΔR={delta_R:+.3f}")

    if not rows:
        print("\nNo results produced.")
        return

    result_df = pd.DataFrame(rows)

    # summary
    mean_Rc = result_df['R_centered'].mean()
    mean_Rt = result_df['R_trailing'].mean()
    mean_dR = result_df['delta_R'].mean()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Mean R (centered):  {mean_Rc:+.4f}")
    print(f"  Mean R (trailing):  {mean_Rt:+.4f}")
    print(f"  Mean ΔR:            {mean_dR:+.4f}")
    if abs(mean_dR) < 0.05:
        print("  → Centered-window leakage has minimal impact on hindcast R-score.")
    else:
        print(f"  → Centered residual {'inflates' if mean_dR < 0 else 'reduces'} hindcast R by ~{abs(mean_dR):.3f}.")

    out_path = OUTPUT_DIR / 'supplementary' / 'trailing_residual_comparison.csv'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)
    print(f"\nResults saved: {out_path}")


if __name__ == '__main__':
    main()
