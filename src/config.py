from pathlib import Path
# 路径
ROOT_DIR = Path(__file__).parent.parent
SRC_DIR = ROOT_DIR / 'src'
DATA_DIR = ROOT_DIR / 'data'
RUNS_DIR = ROOT_DIR / 'runs'
MODELS_DIR = ROOT_DIR / 'models'
# 参数
FEATURE_COLS  = ['Voltage', 'Current', 'Battery_Temp_degC']
WIN_SIZE = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCH_NUM = 10