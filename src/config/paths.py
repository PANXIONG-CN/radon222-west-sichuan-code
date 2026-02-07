"""路径配置模块"""

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data-Radon-222"

# 外部/协变量数据目录（不纳入版本控制）
EXOGENOUS_DIR = PROJECT_ROOT / "data-exogenous"
EXOGENOUS_20251229_DIR = EXOGENOUS_DIR / "20251229_joint_fund_fluid_data"

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "output"
FEATURES_DIR = OUTPUT_DIR / "features"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

# 确保目录存在
for dir_path in [OUTPUT_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
