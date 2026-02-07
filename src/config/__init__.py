"""配置模块"""

from .paths import PROJECT_ROOT, DATA_DIR, OUTPUT_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR
from .stations import (
    STATION_CONFIG,
    STATION_NAMES,
    MAJOR_EARTHQUAKES,
    LABEL_STRATEGY,
    station_raw_filename,
    station_slug,
)
from .stations import calculate_earthquake_influence_radius, calculate_precursor_time_window
from .model_config import MODEL_CONFIG, LSTM_ATTENTION_CONFIG, TRANSFORMER_CONFIG, HYBRID_CONFIG, DATA_SPLIT_CONFIG

__all__ = [
    'PROJECT_ROOT', 'DATA_DIR', 'OUTPUT_DIR', 'FEATURES_DIR', 'MODELS_DIR', 'RESULTS_DIR', 'FIGURES_DIR',
    'STATION_CONFIG', 'STATION_NAMES', 'MAJOR_EARTHQUAKES', 'LABEL_STRATEGY',
    'station_raw_filename', 'station_slug',
    'calculate_earthquake_influence_radius', 'calculate_precursor_time_window',
    'MODEL_CONFIG', 'LSTM_ATTENTION_CONFIG', 'TRANSFORMER_CONFIG', 'HYBRID_CONFIG', 'DATA_SPLIT_CONFIG'
]
