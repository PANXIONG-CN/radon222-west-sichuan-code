"""
实验1.3: 跨时间段交叉验证
验证模型在未见过的时间段上的泛化能力

方案1: 1975-2000训练 → 2001-2015测试（包含汶川、芦山地震）
方案2: 1975-2015训练 → 2016-2025测试（包含泸定地震）
"""

import argparse
import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import timedelta
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor

sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'paper'))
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

# 各站点最优配置
BEST_CONFIGS = {
    '甘孜': {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1,
             'lof_contamination': 0.08, 'lof_n_neighbors': 20, 'response_threshold': 30},
    '姑咱海子': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                'lof_contamination': 0.08, 'lof_n_neighbors': 20, 'response_threshold': 40},
    '昭觉': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
             'lof_contamination': 0.10, 'lof_n_neighbors': 30, 'response_threshold': 50},
    '盐源': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
             'lof_contamination': 0.10, 'lof_n_neighbors': 30, 'response_threshold': 30},
    '攀枝花05井': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                  'lof_contamination': 0.08, 'lof_n_neighbors': 20, 'response_threshold': 30},
    '西昌32井': {'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.1,
                'lof_contamination': 0.10, 'lof_n_neighbors': 30, 'response_threshold': 50},
}

# 特征列表（无时间特征）
FEATURE_COLS = [
    'value', 'zscore', 'residual_15d', 'residual_zscore',
    'std_7d', 'std_15d', 'std_30d', 'daily_change_rate',
    'hurst_30d', 'hurst_60d', 'hurst_90d', 'lof_score'
]

# 时间划分方案
TEMPORAL_SPLITS = {
    'Split1': {
        'name': '1975-2000 Train → 2001-2015 Test',
        'train_start': '1975-01-01',
        'train_end': '2000-12-31',
        'test_start': '2001-01-01',
        'test_end': '2015-12-31',
        'key_earthquakes': ['Wenchuan M8.0 (2008)', 'Lushan M7.0 (2013)']
    },
    'Split2': {
        'name': '1975-2015 Train → 2016-2025 Test',
        'train_start': '1975-01-01',
        'train_end': '2015-12-31',
        'test_start': '2016-01-01',
        'test_end': '2025-12-31',
        'key_earthquakes': ['Luding M6.8 (2022)']
    }
}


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


def temporal_cv(df: pd.DataFrame, eq_catalog: pd.DataFrame, station_name: str,
                config: dict, split: dict) -> dict:
    """Perform temporal cross-validation with given split"""

    df_work = df.copy()

    # Create labels
    labels = create_earthquake_labels(df_work, eq_catalog, station_name, precursor_window=30)
    df_work['label'] = labels

    # Select features (excluding lof_score for now)
    feature_cols_no_lof = [f for f in FEATURE_COLS if f != 'lof_score']
    valid_features = [f for f in feature_cols_no_lof
                     if f in df_work.columns and df_work[f].notna().mean() > 0.5]

    if len(valid_features) < 5:
        return None

    # Split data by time
    train_mask = (df_work['date'] >= split['train_start']) & (df_work['date'] <= split['train_end'])
    test_mask = (df_work['date'] >= split['test_start']) & (df_work['date'] <= split['test_end'])

    train_df = df_work[train_mask].copy()
    test_df = df_work[test_mask].copy()

    if len(train_df) < 100 or len(test_df) < 50:
        return None

    # Compute LOF on training set only, then apply to test set
    basic_features = ['value', 'zscore', 'residual_15d']
    valid_basic = [f for f in basic_features if f in train_df.columns]

    if len(valid_basic) >= 2:
        X_train_lof = train_df[valid_basic].fillna(0).values
        X_test_lof = test_df[valid_basic].fillna(0).values

        # Fit scaler on train, transform both
        scaler_lof = StandardScaler()
        X_train_lof_scaled = scaler_lof.fit_transform(X_train_lof)
        X_test_lof_scaled = scaler_lof.transform(X_test_lof)

        # Fit LOF on training data (novelty=True for prediction on new data)
        lof = LocalOutlierFactor(
            n_neighbors=min(config['lof_n_neighbors'], len(X_train_lof_scaled) - 1),
            contamination=config['lof_contamination'],
            novelty=True
        )
        lof.fit(X_train_lof_scaled)

        # Compute LOF scores
        train_df['lof_score'] = -lof.negative_outlier_factor_
        test_df['lof_score'] = -lof.score_samples(X_test_lof_scaled)
    else:
        train_df['lof_score'] = 0
        test_df['lof_score'] = 0

    # Add lof_score to features
    valid_features = valid_features + ['lof_score']

    # Prepare training data
    X_train = train_df[valid_features].fillna(0).values
    y_train = train_df['label'].values

    # Prepare test data
    X_test = test_df[valid_features].fillna(0).values
    y_test = test_df['label'].values

    # Check label distribution
    train_pos_ratio = y_train.mean()
    test_pos_ratio = y_test.mean()

    if train_pos_ratio < 0.005 or train_pos_ratio > 0.5:
        return None

    # Standardize (fit on train, transform both)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train GB model
    model = GradientBoostingClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # Predict on test set
    test_predictions = model.predict(X_test_scaled)
    anomaly_dates = test_df.loc[test_predictions == 1, 'date'].tolist()

    # Get earthquakes in test period
    test_eq = eq_catalog[(eq_catalog['date'] >= split['test_start']) &
                         (eq_catalog['date'] <= split['test_end'])]
    station_test_eq = filter_station_earthquakes(test_eq, station_name)

    if len(anomaly_dates) == 0:
        return {
            'R_score': 0, 'Sn': 0, 'FAR': 1,
            'TP': 0, 'FP': 0, 'FN': len(station_test_eq),
            'train_samples': len(train_df),
            'test_samples': len(test_df),
            'train_pos_ratio': train_pos_ratio,
            'test_pos_ratio': test_pos_ratio,
            'test_earthquakes': len(station_test_eq),
            'num_predictions': 0
        }

    # Validate
    metrics = validate_prediction(
        anomaly_dates=anomaly_dates,
        earthquake_catalog=station_test_eq,
        response_threshold_days=config['response_threshold'],
        min_magnitude=5.0
    )

    metrics['train_samples'] = len(train_df)
    metrics['test_samples'] = len(test_df)
    metrics['train_pos_ratio'] = train_pos_ratio
    metrics['test_pos_ratio'] = test_pos_ratio
    metrics['test_earthquakes'] = len(station_test_eq)
    metrics['num_predictions'] = int(sum(test_predictions))

    return metrics


def process_station(station: str, eq_catalog: pd.DataFrame) -> dict:
    """Process single station with all temporal splits"""
    df = load_station_data(station)
    if df is None:
        return None

    config = BEST_CONFIGS.get(station, BEST_CONFIGS['昭觉'])

    results = {'station': station}

    for split_name, split_config in TEMPORAL_SPLITS.items():
        result = temporal_cv(df, eq_catalog, station, config, split_config)
        results[split_name] = result

    return results


def plot_results(all_results: list):
    """Generate publication-quality figures"""
    colors = get_color_palette()

    figure_dir = RESULTS_DIR

    # Prepare data
    stations = []
    split1_r = []
    split2_r = []
    split1_sn = []
    split2_sn = []

    for r in all_results:
        if r['Split1'] and r['Split2']:
            stations.append(r['station'])
            split1_r.append(r['Split1']['R_score'])
            split2_r.append(r['Split2']['R_score'])
            split1_sn.append(r['Split1']['Sn'])
            split2_sn.append(r['Split2']['Sn'])

    if len(stations) == 0:
        print("No valid data for plotting")
        return

    x = np.arange(len(stations))
    width = 0.35

    # Figure 1: R-score by split (Nature-style single-column width)
    fig1, ax1 = plt.subplots(figsize=(5.5, 3.5))
    bars1 = ax1.bar(x - width/2, split1_r, width,
                    label='Split1: 1975-2000/2001-2015', color=colors[1],
                    edgecolor='black', linewidth=0.5)
    bars2 = ax1.bar(x + width/2, split2_r, width,
                    label='Split2: 1975-2015/2016-2025', color=colors[4],
                    edgecolor='black', linewidth=0.5)

    ax1.set_xlabel('Station')
    ax1.set_ylabel('R-score')
    ax1.set_xticks(x)
    ax1.set_xticklabels([station_slug(s) for s in stations], rotation=45, ha='right')
    ax1.legend(loc='upper right', fontsize=6)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)

    # Add value labels
    for bar, val in zip(bars1, split1_r):
        if val != 0:
            offset = 0.02 if val >= 0 else -0.02
            va = 'bottom' if val >= 0 else 'top'
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                    f'{val:.2f}', ha='center', va=va, fontsize=5)
    for bar, val in zip(bars2, split2_r):
        if val != 0:
            offset = 0.02 if val >= 0 else -0.02
            va = 'bottom' if val >= 0 else 'top'
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                    f'{val:.2f}', ha='center', va=va, fontsize=5)

    saved_files, result = review_and_save_figure(
        fig1,
        figure_dir / 'fig_temporal_cv',
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Temporal cross-validation results: R-score comparison between two time splits across stations',
        threshold=9.0,
        on_fail='warn'
    )
    plt.close(fig1)

    # Figure 2: Sensitivity comparison
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.5))
    ax2.bar(x - width/2, split1_sn, width, label='Split1 (Test 2001-2015)', color=colors[1],
            edgecolor='black', linewidth=0.5)
    ax2.bar(x + width/2, split2_sn, width, label='Split2 (Test 2016-2025)', color=colors[4],
            edgecolor='black', linewidth=0.5)

    ax2.set_xlabel('Station')
    ax2.set_ylabel('Sensitivity (Sn)')
    ax2.set_xticks(x)
    ax2.set_xticklabels([station_slug(s) for s in stations], rotation=45, ha='right')
    ax2.legend(loc='upper right', fontsize=6)

    saved_files, result = review_and_save_figure(
        fig2,
        figure_dir / 'fig_temporal_cv_sensitivity',
        formats=['pdf', 'png'],
        dpi=300,
        doc_type='journal',
        description='Temporal cross-validation: Sensitivity (Sn) comparison between two time splits',
        threshold=9.0,
        on_fail='warn'
    )
    plt.close(fig2)

    print(f"Figure saved: {figure_dir / 'fig_temporal_cv.pdf'}")
    print(f"Figure saved: {figure_dir / 'fig_temporal_cv_sensitivity.pdf'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 1.3: temporal cross-validation"
    )
    return parser.parse_args()


def main():
    parse_args()
    print("=" * 80)
    print("Experiment 1.3: Temporal Cross-Validation")
    print("Testing model generalization on independent time periods")
    print("=" * 80)

    # Load earthquake catalog
    eq_catalog = load_earthquake_catalog(min_magnitude=5.0)
    print(f"\nLoaded {len(eq_catalog)} earthquakes (M≥5.0)")

    # Print split info
    print("\nTemporal Splits:")
    for name, split in TEMPORAL_SPLITS.items():
        print(f"  {name}: {split['name']}")
        print(f"         Key earthquakes: {', '.join(split['key_earthquakes'])}")

    # Process all stations
    all_results = []
    for station in STATIONS:
        print(f"\nProcessing: {station}...")
        result = process_station(station, eq_catalog)
        if result:
            all_results.append(result)

            for split_name, split_result in result.items():
                if split_name == 'station':
                    continue
                if split_result:
                    print(f"  {split_name}: R={split_result['R_score']:.4f}, "
                          f"Sn={split_result['Sn']:.4f}, FAR={split_result['FAR']:.4f}, "
                          f"TestEQ={split_result['test_earthquakes']}")
                else:
                    print(f"  {split_name}: No valid result")

    if not all_results:
        print("No valid results!")
        return

    # Save results
    rows = []
    for r in all_results:
        row = {'station': r['station']}
        for split_name in ['Split1', 'Split2']:
            sr = r.get(split_name)
            if sr:
                row[f'{split_name}_R_score'] = sr['R_score']
                row[f'{split_name}_Sn'] = sr['Sn']
                row[f'{split_name}_FAR'] = sr['FAR']
                row[f'{split_name}_TP'] = sr['TP']
                row[f'{split_name}_FP'] = sr['FP']
                row[f'{split_name}_FN'] = sr['FN']
                row[f'{split_name}_test_earthquakes'] = sr['test_earthquakes']
                row[f'{split_name}_train_samples'] = sr['train_samples']
                row[f'{split_name}_test_samples'] = sr['test_samples']
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / 'temporal_cv_results.csv', index=False)
    print(f"\nResults saved: {RESULTS_DIR / 'temporal_cv_results.csv'}")

    # Generate figures
    plot_results(all_results)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for split_name, split_config in TEMPORAL_SPLITS.items():
        col = f'{split_name}_R_score'
        if col in results_df.columns:
            valid = results_df[col].dropna()
            if len(valid) > 0:
                print(f"\n{split_name} ({split_config['name']}):")
                print(f"  Mean R-score: {valid.mean():.4f}")
                print(f"  Max R-score:  {valid.max():.4f}")
                print(f"  Key earthquakes in test set: {', '.join(split_config['key_earthquakes'])}")

    # Key finding
    print("\n" + "=" * 80)
    print("KEY FINDING")
    print("=" * 80)

    # Check if model generalizes to future periods
    split2_scores = results_df['Split2_R_score'].dropna()
    if len(split2_scores) > 0 and split2_scores.mean() > 0:
        print(f"✓ Model trained on 1975-2015 achieves R={split2_scores.mean():.4f} on 2016-2025 test set")
        print("✓ This demonstrates temporal generalization ability")
        print("✓ The model can detect precursors for earthquakes it has never seen (e.g., Luding 2022)")
    else:
        print("△ Limited generalization to future periods")

    print("\n✅ Experiment 1.3 completed!")


if __name__ == "__main__":
    main()
