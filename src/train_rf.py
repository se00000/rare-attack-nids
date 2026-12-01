"""베이스라인: Random Forest.

    python -m src.train_rf [--trees 100]

딥러닝이 '이걸 이겨야 의미가 있다'는 비교 기준. 정형 플로우 데이터에서는 매우 강하다.
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

import config
from src.utils import ensure_dirs, load_dataset, print_summary, save_predictions, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    args = ap.parse_args()

    set_seed()
    ensure_dirs()
    d, meta = load_dataset()
    classes, benign = meta["classes"], meta["benign_index"]

    rf = RandomForestClassifier(
        n_estimators=args.trees,
        class_weight="balanced_subsample",   # 소수 클래스(Bot, WebAttack)에 가중치
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=config.SEED,
    )
    print(f"Random Forest 학습 중 (트리 {args.trees}개, 샘플 {len(d['y_train']):,})...")
    t0 = time.perf_counter()
    rf.fit(d["X_train"], d["y_train"])
    train_sec = time.perf_counter() - t0
    print(f"  학습 {train_sec:.1f}초")

    print_summary("RF val ", d["y_val"], rf.predict(d["X_val"]), benign)

    t0 = time.perf_counter()
    proba = rf.predict_proba(d["X_test"])
    infer_ms = (time.perf_counter() - t0) * 1000 / len(d["X_test"]) * 1000
    y_pred = proba.argmax(1)
    y_test = d["y_test"]
    print_summary("RF test", y_test, y_pred, benign)
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))

    save_predictions(
        "rf", y_true=y_test, y_pred=y_pred,
        y_true_bin=(y_test != benign).astype(int), y_pred_bin=(y_pred != benign).astype(int),
        score=1 - proba[:, benign], infer_ms_per_1k=infer_ms, train_sec=train_sec,
    )
    joblib.dump(rf, config.MODELS_DIR / "rf.joblib", compress=3)

    imp = pd.DataFrame({"feature": meta["features"], "importance": rf.feature_importances_})
    imp.sort_values("importance", ascending=False).to_csv(
        config.RESULTS_DIR / "rf_feature_importance.csv", index=False)
    print("저장 완료: models/rf.joblib, results/preds_rf.npz, results/rf_feature_importance.csv")


if __name__ == "__main__":
    main()
