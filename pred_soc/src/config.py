from pathlib import Path
# 路径
ROOT_DIR = Path(__file__).parent.parent
SRC_DIR = ROOT_DIR / 'src'
DATA_DIR = ROOT_DIR / 'data'
RUNS_DIR = ROOT_DIR / 'runs'
MODELS_DIR = ROOT_DIR / 'models'
TRAIN_FILES = ('25degC_UDDS.csv', '25degC_US06.csv')
TEST_FILES = ('25degC_HWFTa.csv', '25degC_LA92.csv')
DRIVE_MODEL_PATH = MODELS_DIR / 'soc_transformer_drive_25degC_learned_300.pt'
# 参数
FEATURE_COLS  = ['Voltage', 'Current', 'Battery_Temp_degC']
WIN_SIZE = 300
MAX_SAMPLE_GAP = 0.2
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCH_NUM = 10
# 网络参数
D_MODEL=32
NHEAD=4
NUM_LAYERS=2
DIM_FEEDFORWARD=32
DROPOUT=0.1
FUSION='learned'