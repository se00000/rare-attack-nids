"""프로젝트 전체 설정. 실험 조건을 바꿀 때는 이 파일만 고치면 된다.

데이터셋 선택 (환경변수, 기본값은 CICIoT2023 34클래스)
    NIDS_DATASET=ciciot2023 NIDS_LEVEL=34 python -m src.preprocess   # 34클래스 (공격 33종 + 정상)
    NIDS_DATASET=ciciot2023 NIDS_LEVEL=8  python -m src.preprocess   # 8클래스 (공격 7개 범주 + 정상)
    NIDS_DATASET=cicids2017 python -m src.preprocess                 # 이전 CIC-IDS2017 결과
데이터셋/라벨 단위마다 data/, models/, results/ 하위 폴더가 따로 생겨서 서로 덮어쓰지 않는다.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = os.environ.get("NIDS_DATASET", "ciciot2023")
LEVEL = os.environ.get("NIDS_LEVEL", "34")      # CICIoT2023 라벨 단위: "34" 또는 "8"
# NIDS_TAG=big : 학습 데이터 상한을 크게 잡은 버전 (test 세트는 기본 버전 것을 그대로 쓴다)
TAG = os.environ.get("NIDS_TAG", "")
_SUFFIX = f"_{TAG}" if TAG else ""

if DATASET == "cicids2017":                     # 처음 만든 결과 (경로 그대로 유지)
    RAW_DIR = ROOT / "data" / "raw"             # CIC-IDS2017 CSV 8개를 여기에 넣는다
    PROCESSED_DIR = ROOT / "data" / "processed"
    MODELS_DIR = ROOT / "models"
    RESULTS_DIR = ROOT / "results"
elif DATASET == "ciciot2023":
    RAW_DIR = ROOT / "data" / "ciciot2023"      # MERGED_CSV 의 MergedNN.csv 를 여기에 넣는다
    PROCESSED_DIR = ROOT / "data" / f"processed_ciciot2023_{LEVEL}{_SUFFIX}"
    MODELS_DIR = ROOT / "models" / f"ciciot2023_{LEVEL}{_SUFFIX}"
    RESULTS_DIR = ROOT / "results" / f"ciciot2023_{LEVEL}{_SUFFIX}"
    BASE_PROCESSED_DIR = ROOT / "data" / f"processed_ciciot2023_{LEVEL}"   # test 세트 기준
    BASE_RESULTS_DIR = ROOT / "results" / f"ciciot2023_{LEVEL}"
else:
    raise ValueError(f"알 수 없는 NIDS_DATASET: {DATASET}")
FIG_DIR = RESULTS_DIR / "figures"
DATASET_LABEL = "CIC-IDS2017" if DATASET == "cicids2017" else f"CICIoT2023 ({LEVEL} classes)"

SEED = 42

# ---------------------------------------------------------------------------
# 전처리
# ---------------------------------------------------------------------------
# [CIC-IDS2017]
# 데이터 누수(leakage) 방지: 모델이 '공격 패턴'이 아니라 'IP/시간'을 외우지 않도록 제거한다.
# (MachineLearningCSV 버전에는 Destination Port만 있고,
#  GeneratedLabelledFlows 버전에는 IP/Timestamp까지 있다. 존재하는 컬럼만 제거된다.)
# Destination Port는 공격마다 고정 포트(예: SSH=22, FTP=21)를 쓰기 때문에
# 포트만 보고 맞히는 지름길이 된다. 일반화 성능을 보기 위해 기본으로 제거한다.
DROP_COLUMNS = [
    "Flow ID", "Source IP", "Src IP", "Source Port", "Src Port",
    "Destination IP", "Dst IP", "Destination Port", "Dst Port", "Timestamp",
]

# 원본 라벨 15종 -> 7개 그룹
#   Benign / DoS / DDoS / PortScan / BruteForce / WebAttack / Bot
# Infiltration(36건), Heartbleed(11건)는 너무 적어서 학습/평가가 불가능하므로 제외한다.
EXCLUDE_LABELS = ["Infiltration", "Heartbleed"]

# 클래스별 최대 샘플 수
if DATASET == "cicids2017":     # 원본 약 280만 행, 그중 Benign이 80%
    MAX_PER_CLASS = {"Benign": 250_000}
    DEFAULT_MAX_PER_CLASS = 60_000
elif TAG == "big":              # 헷갈리는 흔한 클래스(DoS/DDoS/정상)의 학습 데이터를 3배로
    MAX_PER_CLASS = {"Benign": 300_000}
    DEFAULT_MAX_PER_CLASS = 60_000 if LEVEL == "34" else 180_000
elif LEVEL == "34":             # CICIoT2023: 공격이 97%이고 Flood 계열이 대부분. 희귀 클래스는 수백 건
    MAX_PER_CLASS = {"Benign": 100_000}
    DEFAULT_MAX_PER_CLASS = 20_000
else:
    MAX_PER_CLASS = {"Benign": 100_000}
    DEFAULT_MAX_PER_CLASS = 60_000

# 값이 완전히 같은 컬럼 제거 (CICIoT2023: AVG = Tot size, IPv = LLC 등). 2017 결과 재현을 위해 2017은 끔
DROP_DUPLICATE_COLUMNS = DATASET != "cicids2017"

TEST_SIZE = 0.15
VAL_SIZE = 0.15

# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
DEVICE = "auto"             # "auto"면 GPU(CUDA)가 있으면 GPU, 없으면 CPU. "cpu"/"cuda"로 고정 가능
NUM_THREADS = None          # None이면 CPU 코어 전부 사용 (CPU로 학습할 때만 의미 있음)
BATCH_SIZE = 1024
EPOCHS = 25
LR = 1e-3
PATIENCE = 8                # 검증 Macro-F1이 이만큼 개선되지 않으면 조기 종료

RF_TREES = 100

AE_EPOCHS = 100
AE_THRESHOLD_PERCENTILE = 99.0   # 검증용 '정상' 재구성 오차의 99% 지점 -> 오탐률 약 1% 목표

# RF + AE 하이브리드(데모)에서 쓰는 AE 임계값. 제로데이 실험(zd_03 그래프)에서
# 99 대비 오탐을 약 40% 줄이면서 처음 보는 공격 탐지율은 거의 유지한 지점.
HYBRID_AE_PERCENTILE = 99.5
