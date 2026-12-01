"""공통 유틸: 시드 고정, 데이터 로드, 지표 계산, 결과 저장."""
import json
import random

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    """config.DEVICE에 따라 학습에 쓸 장치를 고른다 ("auto"면 GPU가 있을 때만 GPU)."""
    import torch
    if config.DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.DEVICE)


def ensure_dirs() -> None:
    for d in (config.PROCESSED_DIR, config.MODELS_DIR, config.RESULTS_DIR, config.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def signed_log(X: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|).

    Flow Bytes/s 같은 피처는 0 ~ 10^9 까지 분포가 극단적으로 치우쳐 있어서
    신경망이 학습하기 어렵다. 로그 변환으로 스케일을 압축한 뒤 표준화한다.
    """
    return np.sign(X) * np.log1p(np.abs(X))


def save_json(path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset():
    path = config.PROCESSED_DIR / "dataset.npz"
    if not path.exists():
        raise SystemExit("전처리된 데이터가 없습니다. 먼저 `python -m src.preprocess` 를 실행하세요.")
    d = np.load(path)
    data = {k: d[k] for k in d.files}
    meta = load_json(config.PROCESSED_DIR / "meta.json")
    return data, meta


def binary_summary(y_true_bin, y_pred_bin) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    return {
        "binary_f1": f1_score(y_true_bin, y_pred_bin, zero_division=0),
        "detection_rate": tp / max(tp + fn, 1),   # 공격을 공격이라고 잡은 비율 (Recall)
        "fpr": fp / max(fp + tn, 1),              # 정상을 공격이라고 잘못 경보한 비율
    }


def print_summary(name: str, y_true, y_pred, benign: int) -> None:
    b = binary_summary((y_true != benign).astype(int), (y_pred != benign).astype(int))
    print(f"[{name}] accuracy={accuracy_score(y_true, y_pred):.4f}  "
          f"macro-F1={f1_score(y_true, y_pred, average='macro'):.4f}  "
          f"binary-F1={b['binary_f1']:.4f}  detection={b['detection_rate']:.4f}  FPR={b['fpr']:.4%}")


def save_predictions(name: str, **arrays) -> None:
    """evaluate.py가 모델별 결과를 모아서 비교할 수 있도록 테스트 예측을 저장한다.

    키: y_true, y_pred(다중분류, AE는 없음), y_true_bin, y_pred_bin, score(공격 점수),
        infer_ms_per_1k, train_sec
    """
    np.savez_compressed(config.RESULTS_DIR / f"preds_{name}.npz", **arrays)
