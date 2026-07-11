"""
实验2.2: 空间划分验证（留一法）
6折交叉验证：每次用5个站点训练，1个站点测试
验证模型的空间泛化能力
"""

import argparse
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'paper'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import timedelta
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor

from viz_style import apply_publication_style, review_and_save_figure, get_color_palette

# Apply publication style
apply_publication_style('nature')

from anomaly_detection import validate_prediction
from earthquakes import AssociationRule, associate_earthquakes_to_station
from config.stations import station_slug

OUTPUT_DIR = PROJECT_ROOT / 'output'
RESULTS_DIR = OUTPUT_DIR / 'supplementary'
RESULTS_DIR.mkdir(exist_ok=True)

STATIONS = ['甘孜', '姑咱海子', '昭觉', '盐源', '攀枝花05井', '西昌32井']

# 站点–地震关联（与主结果一致）：Dobrovolsky strain radius（uncapped）
ASSOCIATION_RULE = AssociationRule(rule_type="dobrovolsky_uncapped", cap_km=None)

# 使用统一的配置（不针对特定站点优化，测试泛化能力）
UNIFIED_CONFIG = {
    'n_estimators': 100,
    'max_depth': 4,
    'learning_rate': 0.1,
    'lof_contamination': 0.10,
    'lof_n_neighbors': 25,
    'response_threshold': 40
}

# 特征列表（无时间特征）
FEATURE_COLS = [
    'value', 'zscore', 'residual_15d', 'residual_zscore',
    'std_7d', 'std_15d', 'std_30d', 'daily_change_rate',
    'hurst_30d', 'hurst_60d', 'hurst_90d'
]


def load_earthquake_catalog(min_magnitude: float = 5.0) -> pd.DataFrame:
    df = pd.read_csv(OUTPUT_DIR / 'earthquake_catalog.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df[df['magnitude'] >= min_magnitude]


def load_station_data(station_name: str) -> pd.DataFrame:
    feature_file = OUTPUT_DIR / f"features_{station_slug(station_name)}.csv"
    if not feature_file.exists():
        return None
    df = pd.read_csv(feature_file)
    df['date'] = pd.to_datetime(df['date'])
    return df


def filter_station_earthquakes(eq_catalog: pd.DataFrame, station_name: str) -> pd.DataFrame:
    return associate_earthquakes_to_station(eq_catalog, station_name, rule=ASSOCIATION_RULE, min_magnitude=0.0)


def create_earthquake_labels(df: pd.DataFrame, eq_catalog: pd.DataFrame,
                            station_name: str, precursor_window: int = 30) -> np.ndarray:
    """Create earthquake precursor labels"""
    labels = np.zeros(len(df))
    station_eq = filter_station_earthquakes(eq_catalog, station_name)

    for _, eq in station_eq.iterrows():
        eq_date = eq['date']
        start_date = eq_date - timedelta(days=precursor_window)
        mask = (df['date'] >= start_date) & (df['date'] < eq_date)
        labels[mask] = 1

    return labels


def spatial_leave_one_out(test_station: str, eq_catalog: pd.DataFrame) -> dict:
    """Leave one station out for testing, train on others"""

    train_stations = [s for s in STATIONS if s != test_station]

    # Load and prepare training data from all train stations
    train_dfs = []
    for station in train_stations:
        df = load_station_data(station)
        if df is None:
            continue

        # Create labels for this station
        labels = create_earthquake_labels(df, eq_catalog, station, precursor_window=30)
        df['label'] = labels
        df['station'] = station

        train_dfs.append(df)

    if len(train_dfs) < 3:
        return None

    train_df = pd.concat(train_dfs, ignore_index=True)

    # Load test station data
    test_df = load_station_data(test_station)
    if test_df is None or len(test_df) < 100:
        return None

    test_labels = create_earthquake_labels(test_df, eq_catalog, test_station, precursor_window=30)
    test_df['label'] = test_labels

    # Select valid features
    valid_features = [f for f in FEATURE_COLS
                     if f in train_df.columns and train_df[f].notna().mean() > 0.5
                     and f in test_df.columns and test_df[f].notna().mean() > 0.5]

    if len(valid_features) < 5:
        return None

    # Prepare training data
    X_train = train_df[valid_features].fillna(0).values
    y_train = train_df['label'].values

    # Prepare test data
    X_test = test_df[valid_features].fillna(0).values
    y_test = test_df['label'].values

    # Compute LOF on training set
    scaler_lof = StandardScaler()
    X_train_lof = scaler_lof.fit_transform(X_train[:, :3])  # Use first 3 features for LOF
    X_test_lof = scaler_lof.transform(X_test[:, :3])

    lof = LocalOutlierFactor(
        n_neighbors=min(UNIFIED_CONFIG['lof_n_neighbors'], len(X_train_lof) - 1),
        contamination=UNIFIED_CONFIG['lof_contamination'],
        novelty=True
    )
    lof.fit(X_train_lof)

    train_lof_scores = -lof.negative_outlier_factor_
    test_lof_scores = -lof.score_samples(X_test_lof)

    # Add LOF scores to features
    X_train = np.column_stack([X_train, train_lof_scores])
    X_test = np.column_stack([X_test, test_lof_scores])

    # Check label distribution
    train_pos_ratio = y_train.mean()
    if train_pos_ratio < 0.005 or train_pos_ratio > 0.5:
        return None

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train GB model
    model = GradientBoostingClassifier(
        n_estimators=UNIFIED_CONFIG['n_estimators'],
        max_depth=UNIFIED_CONFIG['max_depth'],
        learning_rate=UNIFIED_CONFIG['learning_rate'],
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # Predict on test set
    test_predictions = model.predict(X_test_scaled)
    anomaly_dates = test_df.loc[test_predictions == 1, 'date'].tolist()

    # Get test station earthquakes
    station_eq = filter_station_earthquakes(eq_catalog, test_station)

    if len(anomaly_dates) == 0:
        return {
            'test_station': test_station,
            'train_stations': train_stations,
            'R_score': 0, 'Sn': 0, 'FAR': 1,
            'TP': 0, 'FP': 0, 'FN': len(station_eq),
            'train_samples': len(train_df),
            'test_samples': len(test_df),
            'test_earthquakes': len(station_eq),
            'num_predictions': 0
        }

    # Validate
    metrics = validate_prediction(
        anomaly_dates=anomaly_dates,
        earthquake_catalog=station_eq,
        response_threshold_days=UNIFIED_CONFIG['response_threshold'],
        min_magnitude=5.0
    )

    metrics['test_station'] = test_station
    metrics['train_stations'] = train_stations
    metrics['train_samples'] = len(train_df)
    metrics['test_samples'] = len(test_df)
    metrics['test_earthquakes'] = len(station_eq)
    metrics['num_predictions'] = int(sum(test_predictions))

    return metrics


def plot_results(results: list):
    """Generate publication-quality figures"""
    colors = get_color_palette()

    figure_dir = RESULTS_DIR

    stations = [r['test_station'] for r in results]
    r_scores = [r['R_score'] for r in results]
    sn_scores = [r['Sn'] for r in results]
    far_scores = [r['FAR'] for r in results]

    x = np.arange(len(stations))

    # Figure 1: R-score by test station (Nature style)
    fig1, ax1 = plt.subplots(figsize=(5.5, 3.5))

    # Use Okabe-Ito colors: green for positive, vermillion for negative
    bar_colors = [colors[2] if r > 0 else colors[5] if r < 0 else colors[7] for r in r_scores]
    bars = ax1.bar(x, r_scores, color=bar_colors, alpha=0.85, edgecolor='white', linewidth=0.5)

    ax1.set_xlabel('Test Station (Leave-One-Out)')
    ax1.set_ylabel('R-score')
    ax1.set_xticks(x)
    ax1.set_xticklabels([station_slug(s) for s in stations], rotation=45, ha='right')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.8)

    # Add value labels
    for bar, val in zip(bars, r_scores):
        offset = 0.02 if val >= 0 else -0.02
        va = 'bottom' if val >= 0 else 'top'
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                f'{val:.2f}', ha='center', va=va, fontsize=6)

    # Add mean line
    mean_r = np.mean(r_scores)
    ax1.axhline(y=mean_r, color=colors[4], linestyle='--', linewidth=1.0, alpha=0.8,
                label=f'Mean R = {mean_r:.2f}')
    ax1.legend(loc='upper right', fontsize=6)

    # Save with review
    saved_files, result = review_and_save_figure(
        fig1,
        figure_dir / 'fig_spatial_cv',
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Spatial cross-validation results: R-score for each station when used as test set (leave-one-station-out). Tests generalization ability of earthquake precursor models across different monitoring stations.',
        threshold=9.0,
        on_fail='warn'
    )
    plt.close(fig1)

    print(f"Figure saved: {figure_dir / 'fig_spatial_cv.pdf'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 2.2: leave-one-station-out spatial validation"
    )
    return parser.parse_args()


def main():
    parse_args()
    print("=" * 80)
    print("Experiment 2.2: Spatial Leave-One-Out Cross-Validation")
    print("Testing model generalization across different stations")
    print("=" * 80)

    # Load earthquake catalog
    eq_catalog = load_earthquake_catalog(min_magnitude=5.0)
    print(f"\nLoaded {len(eq_catalog)} earthquakes (M≥5.0)")

    print(f"\nUsing unified configuration (not station-optimized):")
    for k, v in UNIFIED_CONFIG.items():
        print(f"  {k}: {v}")

    # Perform leave-one-out CV
    results = []
    for test_station in STATIONS:
        train_stations = [s for s in STATIONS if s != test_station]
        print(f"\nTest: {test_station}")
        print(f"Train: {', '.join([s[:4] for s in train_stations])}")

        result = spatial_leave_one_out(test_station, eq_catalog)
        if result:
            results.append(result)
            print(f"  R={result['R_score']:.4f}, Sn={result['Sn']:.4f}, FAR={result['FAR']:.4f}")
            print(f"  Train samples: {result['train_samples']}, Test samples: {result['test_samples']}")
        else:
            print("  No valid result")

    if not results:
        print("No valid results!")
        return

    # Save results
    rows = []
    for r in results:
        rows.append({
            'test_station': r['test_station'],
            'train_stations': ', '.join([s[:4] for s in r['train_stations']]),
            'R_score': r['R_score'],
            'Sn': r['Sn'],
            'FAR': r['FAR'],
            'TP': r['TP'],
            'FP': r['FP'],
            'FN': r['FN'],
            'train_samples': r['train_samples'],
            'test_samples': r['test_samples'],
            'test_earthquakes': r['test_earthquakes']
        })

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / 'spatial_cv_results.csv', index=False)
    print(f"\nResults saved: {RESULTS_DIR / 'spatial_cv_results.csv'}")

    # Generate figures
    plot_results(results)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    mean_r = results_df['R_score'].mean()
    mean_sn = results_df['Sn'].mean()
    mean_far = results_df['FAR'].mean()

    print(f"\nMean R-score: {mean_r:.4f}")
    print(f"Mean Sensitivity: {mean_sn:.4f}")
    print(f"Mean FAR: {mean_far:.4f}")

    positive_count = sum(results_df['R_score'] > 0)
    print(f"\nStations with R > 0: {positive_count}/{len(results_df)}")

    # Key finding
    print("\n" + "=" * 80)
    print("KEY FINDING")
    print("=" * 80)

    if mean_r > 0:
        print(f"✓ Mean R-score = {mean_r:.4f} > 0")
        print("✓ Model shows some spatial generalization ability")
        print("✓ Knowledge learned from other stations can be transferred")
    else:
        print(f"△ Mean R-score = {mean_r:.4f}")
        print("△ Limited spatial generalization")
        print("  Each station may have unique precursor characteristics")
        print("  Station-specific models may be more effective")

    print("\n✅ Experiment 2.2 completed!")


if __name__ == "__main__":
    main()
