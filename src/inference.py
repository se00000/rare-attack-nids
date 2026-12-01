"""학습된 모델을 불러와 예측하는 공통 인터페이스 (데모 앱에서 사용)."""
import joblib
import numpy as np
import torch

import config
from src.models import AutoEncoder, build_model, predict_proba, reconstruction_error
from src.utils import load_json

MODEL_FILES = {"rf": "rf.joblib", "mlp": "mlp.pt", "cnn": "cnn.pt", "ae": "ae.pt"}
MODEL_LABELS = {"rf": "Random Forest", "mlp": "MLP", "cnn": "1D-CNN", "ae": "Autoencoder",
                "hybrid": "RF + AE 하이브리드"}


def available_models():
    models = [m for m, f in MODEL_FILES.items() if (config.MODELS_DIR / f).exists()]
    if {"rf", "ae"} <= set(models):
        models.append("hybrid")
    return models


def zeroday_rf_path(attack: str):
    """제로데이 실험에서 attack을 빼고 학습한 RF (python -m src.exp_zeroday 가 저장)."""
    return config.MODELS_DIR / "zeroday" / f"rf_without_{attack}.joblib"


def ae_threshold(model: AutoEncoder, percentile: float) -> float:
    """검증 세트 '정상' 재구성 오차의 백분위수 (train_ae.py와 같은 방식)."""
    d = np.load(config.PROCESSED_DIR / "dataset.npz")
    benign = load_json(config.PROCESSED_DIR / "meta.json")["benign_index"]
    err = reconstruction_error(model, d["X_val"][d["y_val"] == benign])
    return float(np.percentile(err, percentile))


class Detector:
    """predict(X) -> dict(pred_bin, pred_class, confidence)

    pred_class: 클래스 인덱스 (AE는 유형을 모르므로 -1)
    confidence: 지도학습 모델은 예측 클래스 확률, AE는 재구성 오차 / 임계값 (1 초과 = 공격)
    hybrid: RF와 AE(임계값 config.HYBRID_AE_PERCENTILE) 중 하나라도 공격이면 경보.
            RF가 경보하면 RF의 클래스, AE만 경보하면 -1 (유형 모름)
    rf_path: RF 대신 쓸 모델 파일 (제로데이 RF). name이 rf 또는 hybrid일 때만 쓴다.
    """

    def __init__(self, name: str, rf_path=None):
        self.name = name
        if name == "hybrid":
            self.rf = Detector("rf", rf_path)
            self.ae = Detector("ae")
            self.ae.threshold = ae_threshold(self.ae.model, config.HYBRID_AE_PERCENTILE)
            return
        path = rf_path if name == "rf" and rf_path else config.MODELS_DIR / MODEL_FILES[name]
        if name == "rf":
            self.model = joblib.load(path)
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if name == "ae":
                self.model = AutoEncoder(ck["n_features"])
                self.threshold = ck["threshold"]
            else:
                self.model = build_model(ck["model"], ck["n_features"], ck["n_classes"])
            self.model.load_state_dict(ck["state_dict"])
            self.model.eval()

    def predict(self, X: np.ndarray) -> dict:
        if self.name == "hybrid":
            r, a = self.rf.predict(X), self.ae.predict(X)
            ae_only = (r["pred_bin"] == 0) & (a["pred_bin"] == 1)
            return {"pred_bin": r["pred_bin"] | a["pred_bin"],
                    "pred_class": np.where(ae_only, -1, r["pred_class"]),
                    "confidence": np.where(ae_only, a["confidence"], r["confidence"])}
        if self.name == "ae":
            err = reconstruction_error(self.model, X)
            ratio = err / self.threshold
            return {"pred_bin": (ratio > 1).astype(int),
                    "pred_class": np.full(len(X), -1), "confidence": ratio}
        if self.name == "rf":
            proba = self.model.predict_proba(X)
            pred = self.model.classes_[proba.argmax(1)]   # 제로데이 RF는 빠진 클래스 열이 없다
        else:
            proba = predict_proba(self.model, X)
            pred = proba.argmax(1)
        return {"pred_bin": (pred != 0).astype(int), "pred_class": pred,
                "confidence": proba.max(1)}
