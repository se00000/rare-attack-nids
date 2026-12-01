"""지도학습 딥러닝: MLP / 1D-CNN.

    python -m src.train_nn --model mlp
    python -m src.train_nn --model cnn [--epochs 25 --batch-size 1024 --lr 1e-3]

- 클래스 불균형: 클래스 빈도의 역수(제곱근)로 손실 가중치
- 조기 종료: 검증 Macro-F1 기준 (Accuracy가 아니라 소수 클래스까지 반영)
"""
import argparse
import copy
import os
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src.models import build_model, predict_proba
from src.utils import (ensure_dirs, get_device, load_dataset, print_summary, save_json,
                       save_predictions, set_seed)


def fit_classifier(model_name, X_train, y_train, X_val, y_val, n_classes,
                   epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, lr=config.LR):
    """모델을 학습하고 (검증 Macro-F1이 가장 좋았던 모델, 학습 기록, 학습 시간)을 돌려준다."""
    set_seed()
    torch.set_num_threads(config.NUM_THREADS or os.cpu_count())
    device = get_device()
    n_features = X_train.shape[1]

    counts = np.bincount(y_train, minlength=n_classes)
    w = np.sqrt(counts.sum() / (n_classes * np.maximum(counts, 1)))
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                        batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda")

    model = build_model(model_name, n_features, n_classes).to(device)
    print(f"{model_name.upper()} 파라미터 {sum(p.numel() for p in model.parameters()):,}개, "
          f"장치 {device}, 클래스 가중치 {[round(float(v), 2) for v in w]}")
    criterion = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)

    history = {"train_loss": [], "val_macro_f1": []}
    best_f1, best_state, wait = -1.0, None, 0
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.perf_counter(), 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(loader.dataset)

        val_pred = predict_proba(model, X_val).argmax(1)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        sched.step(val_f1)
        history["train_loss"].append(train_loss)
        history["val_macro_f1"].append(val_f1)

        mark = ""
        if val_f1 > best_f1:
            best_f1, best_state, wait, mark = val_f1, copy.deepcopy(model.state_dict()), 0, " *"
        else:
            wait += 1
        print(f"  epoch {epoch:2d}  loss {train_loss:.4f}  val macro-F1 {val_f1:.4f}  "
              f"({time.perf_counter() - t0:.1f}s){mark}")
        if wait >= config.PATIENCE:
            print(f"  조기 종료 (최고 val macro-F1 {best_f1:.4f})")
            break

    model.load_state_dict(best_state)
    return model, history, time.perf_counter() - t_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "cnn"], required=True)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LR)
    args = ap.parse_args()

    set_seed()
    ensure_dirs()

    d, meta = load_dataset()
    classes, benign = meta["classes"], meta["benign_index"]
    n_features, n_classes = d["X_train"].shape[1], len(classes)

    model, history, train_sec = fit_classifier(
        args.model, d["X_train"], d["y_train"], d["X_val"], d["y_val"], n_classes,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    # GPU에서 학습했어도 CPU 텐서로 저장해야 GPU 없는 환경(데모 등)에서도 그대로 불러올 수 있다.
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state_dict, "model": args.model, "n_features": n_features,
                "n_classes": n_classes, "classes": classes},
               config.MODELS_DIR / f"{args.model}.pt")

    t0 = time.perf_counter()
    proba = predict_proba(model, d["X_test"])
    infer_ms = (time.perf_counter() - t0) * 1000 / len(d["X_test"]) * 1000
    y_pred, y_test = proba.argmax(1), d["y_test"]
    print_summary(f"{args.model.upper()} test", y_test, y_pred, benign)
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))

    save_predictions(
        args.model, y_true=y_test, y_pred=y_pred,
        y_true_bin=(y_test != benign).astype(int), y_pred_bin=(y_pred != benign).astype(int),
        score=1 - proba[:, benign], infer_ms_per_1k=infer_ms, train_sec=train_sec,
    )
    save_json(config.RESULTS_DIR / f"history_{args.model}.json", history)
    print(f"저장 완료: models/{args.model}.pt, results/preds_{args.model}.npz")


if __name__ == "__main__":
    main()
