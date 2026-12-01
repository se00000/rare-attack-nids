"""비지도 이상 탐지: Autoencoder.

    python -m src.train_ae [--epochs 40 --percentile 99]

- 학습: train 세트의 '정상(Benign)' 플로우만 사용. 공격 라벨은 전혀 쓰지 않는다.
- 판정: 재구성 오차 > 임계값 이면 공격.
- 임계값: 검증 세트 '정상' 플로우 재구성 오차의 99번째 백분위수 (오탐률 약 1% 목표).
  -> 학습 때 본 적 없는 공격(제로데이)도 '정상과 다르면' 잡아낼 수 있다는 것이 핵심 장점.
"""
import argparse
import copy
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src.models import AutoEncoder, reconstruction_error
from src.utils import (binary_summary, ensure_dirs, get_device, load_dataset, save_json,
                       save_predictions, set_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.AE_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--percentile", type=float, default=config.AE_THRESHOLD_PERCENTILE)
    args = ap.parse_args()

    set_seed()
    ensure_dirs()
    torch.set_num_threads(config.NUM_THREADS or os.cpu_count())
    device = get_device()

    d, meta = load_dataset()
    classes, benign = meta["classes"], meta["benign_index"]
    X_tr = d["X_train"][d["y_train"] == benign]
    X_va_benign = d["X_val"][d["y_val"] == benign]
    n_features = X_tr.shape[1]
    print(f"Autoencoder 학습: 정상 플로우 {len(X_tr):,}개만 사용, 장치 {device}")

    model = AutoEncoder(n_features).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr)), batch_size=args.batch_size, shuffle=True,
                        pin_memory=device.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    best, best_state, wait = np.inf, None, 0
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for (xb,) in loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = mse(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        val_loss = float(reconstruction_error(model, X_va_benign).mean())
        mark = ""
        if val_loss < best - 1e-5:
            best, best_state, wait, mark = val_loss, copy.deepcopy(model.state_dict()), 0, " *"
        else:
            wait += 1
        print(f"  epoch {epoch:2d}  train MSE {total / len(X_tr):.5f}  val(정상) MSE {val_loss:.5f}{mark}")
        if wait >= config.PATIENCE:
            print("  조기 종료")
            break
    train_sec = time.perf_counter() - t_start
    model.load_state_dict(best_state)

    threshold = float(np.percentile(reconstruction_error(model, X_va_benign), args.percentile))
    print(f"임계값 (검증 정상 오차 {args.percentile}백분위) = {threshold:.5f}")

    val_err = reconstruction_error(model, d["X_val"])
    b = binary_summary((d["y_val"] != benign).astype(int), (val_err > threshold).astype(int))
    print(f"[AE val ] binary-F1={b['binary_f1']:.4f}  detection={b['detection_rate']:.4f}  FPR={b['fpr']:.4%}")

    t0 = time.perf_counter()
    err = reconstruction_error(model, d["X_test"])
    infer_ms = (time.perf_counter() - t0) * 1000 / len(d["X_test"]) * 1000
    y_test = d["y_test"]
    y_true_bin = (y_test != benign).astype(int)
    y_pred_bin = (err > threshold).astype(int)
    b = binary_summary(y_true_bin, y_pred_bin)
    print(f"[AE test] binary-F1={b['binary_f1']:.4f}  detection={b['detection_rate']:.4f}  FPR={b['fpr']:.4%}")

    per_class = {}
    print("공격 유형별 탐지율 (AE는 이 공격들을 학습 중에 한 번도 보지 않았다):")
    for i, c in enumerate(classes):
        if i == benign:
            continue
        m = y_test == i
        per_class[c] = float(y_pred_bin[m].mean()) if m.any() else float("nan")
        print(f"  {c:<11} {per_class[c]:.2%}  ({m.sum():,}건)")

    # GPU에서 학습했어도 CPU 텐서로 저장 (GPU 없는 환경에서도 불러올 수 있게)
    best_state = {k: v.cpu() for k, v in best_state.items()}
    torch.save({"state_dict": best_state, "n_features": n_features, "threshold": threshold,
                "classes": classes}, config.MODELS_DIR / "ae.pt")
    save_predictions("ae", y_true=y_test, y_true_bin=y_true_bin, y_pred_bin=y_pred_bin,
                     score=err, threshold=threshold, infer_ms_per_1k=infer_ms, train_sec=train_sec)
    save_json(config.RESULTS_DIR / "ae_per_class_detection.json", per_class)
    print("저장 완료: models/ae.pt, results/preds_ae.npz")


if __name__ == "__main__":
    main()
