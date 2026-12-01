"""클래스 불균형 완화 실험: 희귀 공격을 얼마나 '놓치지 않게' 만들 수 있나 (CICIoT2023, 같은 test 세트)

    NIDS_LEVEL=34 python -m src.exp_imbalance                 # 원본 피처 37개
    NIDS_LEVEL=34 python -m src.exp_imbalance --features all  # FE 피처(src/features.py)까지

비교하는 방법 (모두 train 세트에만 적용, test 는 마지막 평가에만 사용)
  [RF]
    R0 가중치 없음
    R1 클래스 가중치 (balanced_subsample)              ← 지금까지의 기준 모델
    R2 R1 + SMOTE           : 희귀 클래스를 train 에서 --smote-target 개까지 합성 (같은 클래스 이웃 사이 보간)
    R3 R1 + 언더샘플링       : 모든 클래스를 train 에서 --under-cap 개 이하로
    R4 R1 + SMOTE + 언더샘플링
  [MLP]
    M0 Cross-Entropy
    M1 가중 Cross-Entropy (빈도 역수의 제곱근)          ← 지금까지의 MLP
    M2 Focal loss (gamma=2, 같은 가중치)               : 이미 잘 맞히는 쉬운 샘플의 손실을 줄인다
    M3 Focal loss + SMOTE
  각 방법마다 '+ 검증 기준 조정' 행을 같이 낸다: 클래스별 log 확률에 더할 bias 를 검증 세트 Macro-F1 이
  최대가 되도록 정하고(src/exp_improve.tune_bias) test 에 그대로 적용한다. 재학습 없이 판정 기준만 바꾼다.

지표
  희귀 F1 / Recall / PR-AUC : train 비중 1% 미만 공격 7종의 평균
  희귀 경보율               : 희귀 공격 플로우 중 '정상'이 아닌 것(=어떤 공격이든 경보)으로 판정된 비율
  공격 탐지율 / 오탐률       : 공격 전체를 공격으로 / 정상을 공격으로 판정한 비율

출력: results/ciciot2023_<L>/imbalance_experiment[_fe]/  (summary.md, metrics.csv, per_class.csv, figures/)
"""
import argparse
import copy
import gc
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import config
from src import plot_style as ps
from src.exp_fe import build, restore_raw
from src.exp_improve import fast_macro_f1, tune_bias
from src.models import build_model, predict_proba
from src.utils import get_device, load_dataset, set_seed

plt = ps.plt
RARE_SHARE = 0.01


# ---------------------------------------------------------------------------
# 리샘플링 (train 에만)
# ---------------------------------------------------------------------------
def smote(X, y, up_classes, target, seed, k=5):
    """희귀 클래스마다 같은 클래스 k-최근접 이웃 사이를 무작위로 보간해 target 개까지 채운다."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for c in up_classes:
        Xc = X[y == c]
        need = target - len(Xc)
        if need <= 0 or len(Xc) <= k:
            continue
        nb = NearestNeighbors(n_neighbors=k + 1).fit(Xc).kneighbors(Xc, return_distance=False)[:, 1:]
        base = rng.integers(len(Xc), size=need)
        other = nb[base, rng.integers(k, size=need)]
        lam = rng.random((need, 1)).astype(np.float32)
        Xs.append(Xc[base] + lam * (Xc[other] - Xc[base]))
        ys.append(np.full(need, c, dtype=y.dtype))
    return np.concatenate(Xs), np.concatenate(ys)


def undersample(X, y, cap, seed):
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:cap] for c in np.unique(y)])
    keep.sort()
    return X[keep], y[keep]


# ---------------------------------------------------------------------------
# MLP (손실 함수만 바꿔 가며)
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight, self.gamma = weight, gamma

    def forward(self, logits, y):
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, y[:, None]).squeeze(1)
        w = self.weight[y] if self.weight is not None else 1.0
        return (-(1 - logpt.exp()) ** self.gamma * logpt * w).mean()


def fit_mlp(Xtr, ytr, Xva, yva, n, loss, seed, epochs, weighted=True):
    set_seed(seed)
    device = get_device()
    counts = np.bincount(ytr, minlength=n)
    w = np.sqrt(counts.sum() / (n * np.maximum(counts, 1)))
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device) if weighted else None
    crit = FocalLoss(w) if loss == "focal" else nn.CrossEntropyLoss(weight=w)
    model = build_model("mlp", Xtr.shape[1], n).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=config.BATCH_SIZE, shuffle=True, pin_memory=device.type == "cuda")
    best, state, wait = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        f = fast_macro_f1(yva, predict_proba(model, Xva).argmax(1), n)
        sched.step(f)
        if f > best:
            best, state, wait = f, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    model.load_state_dict(state)
    return model, ep + 1


# ---------------------------------------------------------------------------
def metrics(y, proba, pred, rare, benign=0):
    n = proba.shape[1]
    f1 = f1_score(y, pred, labels=range(n), average=None, zero_division=0)
    rec = recall_score(y, pred, labels=range(n), average=None, zero_division=0)
    ap = np.array([average_precision_score(y == c, proba[:, c]) if (y == c).any() else np.nan
                   for c in range(n)])
    atk, is_rare = y != benign, np.isin(y, np.where(rare)[0])
    alarm = np.array([(pred[y == c] != benign).mean() for c in range(n)])
    return {
        "rare_f1": f1[rare].mean(), "rare_recall": rec[rare].mean(),
        "rare_alarm": (pred[is_rare] != benign).mean(), "rare_pr_auc": np.nanmean(ap[rare]),
        "macro_f1": f1.mean(), "detection": (pred[atk] != benign).mean(),
        "fpr": (pred[~atk] != benign).mean(), "accuracy": (pred == y).mean(),
    }, f1, rec, alarm


COLS = [("rare_f1", "희귀 F1"), ("rare_recall", "희귀 Recall"), ("rare_alarm", "희귀 경보율"),
        ("rare_pr_auc", "희귀 PR-AUC"), ("macro_f1", "Macro-F1"), ("detection", "공격 탐지율"),
        ("fpr", "오탐률")]


def fig_tradeoff(df, out):
    """x = 오탐률, y = 희귀 공격 경보율. 왼쪽 위로 갈수록 좋다."""
    g = df.groupby(["model", "method", "bias"], sort=False)[["fpr", "rare_alarm", "rare_f1"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    palette = ps.SERIES + [ps.MUTED, ps.INK]
    for ax, ycol, ylab in [(axes[0], "rare_alarm", "Rare-attack alarm rate (not missed as benign)"),
                           (axes[1], "rare_f1", "Rare-attack mean F1 (exact class)")]:
        for i, (key, sub) in enumerate(g.groupby(["model", "method"], sort=False)):
            c = palette[i % len(palette)]
            raw, tuned = sub[~sub["bias"]], sub[sub["bias"]]
            ax.scatter(raw["fpr"] * 100, raw[ycol], color=c, marker="o", s=55, zorder=3,
                       label=key[1])
            ax.scatter(tuned["fpr"] * 100, tuned[ycol], color=c, marker="^", s=70, zorder=3,
                       edgecolor=ps.INK, linewidth=0.6)
            if len(raw) and len(tuned):
                ax.annotate("", (tuned["fpr"].iloc[0] * 100, tuned[ycol].iloc[0]),
                            (raw["fpr"].iloc[0] * 100, raw[ycol].iloc[0]),
                            arrowprops={"arrowstyle": "->", "color": c, "lw": 1})
        ax.set_xlabel("False positive rate on benign (%)")
        ax.set_ylabel(ylab)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(f"{config.DATASET_LABEL}: imbalance remedies  (o = raw, ▲ = + validation-tuned bias)")
    fig.savefig(out / "imb_01_tradeoff.png")
    plt.close(fig)


def fig_rare_classes(pc, rare_names, a, b, out):
    m = pc.groupby(["row", "class"])["alarm"].mean().unstack(0)[[a, b]].loc[rare_names]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rare_names) + 1.6))
    y = np.arange(len(rare_names))
    ax.barh(y - 0.2, m[a], 0.4, color=ps.MUTED, label=a)
    ax.barh(y + 0.2, m[b], 0.4, color=ps.SERIES[0], label=b)
    for yi, (va, vb) in enumerate(zip(m[a], m[b])):
        ax.text(max(va, vb) + 0.01, yi, f"{va:.0%} → {vb:.0%}", va="center", fontsize=9, color=ps.INK)
    ax.set_yticks(y, rare_names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of flows that raised an alarm (not classified as benign)")
    ax.set_title("Rare attacks: how many are no longer missed")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(out / "imb_02_rare_alarm.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["base", "all"], default="base")
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    ap.add_argument("--rf-seeds", type=int, default=3)
    ap.add_argument("--mlp-seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--smote-target", type=int, default=10_000)
    ap.add_argument("--under-cap", type=int, default=5_000)
    ap.add_argument("--only", choices=["rf", "mlp"], default=None)
    ap.add_argument("--subsample", type=int, default=0, help="train을 이만큼만 (빠른 동작 확인용)")
    ap.add_argument("--replot", action="store_true", help="학습 없이 저장된 metrics.csv로 그래프만 다시")
    args = ap.parse_args()
    if config.DATASET != "ciciot2023" or config.TAG:
        raise SystemExit("기본 CICIoT2023 데이터(NIDS_TAG 없이)에서 실행하세요.")

    out = config.RESULTS_DIR / ("imbalance_experiment" + ("_fe" if args.features == "all" else ""))
    (out / "figures").mkdir(parents=True, exist_ok=True)
    set_seed()
    ps.apply()
    if args.replot:
        fig_tradeoff(pd.read_csv(out / "metrics.csv"), out / "figures")
        return
    d, meta = load_dataset()
    classes, n = meta["classes"], len(meta["classes"])
    if args.features == "all":
        from src import features as fe
        scaler = joblib.load(config.MODELS_DIR / "preprocessor.joblib")["scaler"]
        X, _ = build(restore_raw(d, scaler, meta["features"]), list(fe.GROUPS))
        Xtr, Xva, Xte = X["train"], X["val"], X["test"]
    else:
        Xtr, Xva, Xte = d["X_train"], d["X_val"], d["X_test"]
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    if args.subsample:
        idx = np.random.default_rng(config.SEED).choice(len(ytr), args.subsample, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    share = np.bincount(ytr, minlength=n) / len(ytr)
    rare = np.array([c != 0 and share[c] < RARE_SHARE for c in range(n)])
    rare_idx, rare_names = np.where(rare)[0], [classes[c] for c in np.where(rare)[0]]
    print(f"피처 {Xtr.shape[1]}개, train {len(ytr):,} / val {len(yva):,} / test {len(yte):,}")
    print(f"희귀 공격 {len(rare_names)}종: {rare_names}")

    def data_for(resample, seed):
        X, y = Xtr, ytr
        if "under" in resample:
            X, y = undersample(X, y, args.under_cap, seed)
        if "smote" in resample:
            X, y = smote(X, y, rare_idx, args.smote_target if "under" not in resample
                         else min(args.smote_target, args.under_cap), seed)
        return X, y

    rows, pcs = [], []

    def record(model, method, seed, pva, pte, sec, n_train):
        lva, lte = np.log(np.maximum(pva, 1e-9)), np.log(np.maximum(pte, 1e-9))
        b, _ = tune_bias(lva, yva, n)
        for tuned, pred in ((False, pte.argmax(1)), (True, (lte + b).argmax(1))):
            m, f1, rec, alarm = metrics(yte, pte, pred, rare)
            name = method + (" + val bias" if tuned else "")
            rows.append({"model": model, "method": method, "bias": tuned, "row": name, "seed": seed,
                         "n_train": n_train, "train_sec": sec, **m})
            pcs.extend({"model": model, "row": name, "seed": seed, "class": c, "f1": f1[i],
                        "recall": rec[i], "alarm": alarm[i]} for i, c in enumerate(classes))
            print(f"  [{model}] {name:<36} s{seed}  희귀 F1 {m['rare_f1']:.3f}  Recall {m['rare_recall']:.3f}  "
                  f"경보율 {m['rare_alarm']:.3f}  PR-AUC {m['rare_pr_auc']:.3f}  Macro-F1 {m['macro_f1']:.4f}  "
                  f"탐지율 {m['detection']:.3f}  FPR {m['fpr']:.2%}", flush=True)

    rf_methods = [("R0 RF, no weight", None, ""), ("R1 RF, class weight", "balanced_subsample", ""),
                  ("R2 R1 + SMOTE", "balanced_subsample", "smote"),
                  ("R3 R1 + undersampling", "balanced_subsample", "under"),
                  ("R4 R1 + SMOTE + undersampling", "balanced_subsample", "under+smote")]
    mlp_methods = [("M0 MLP, cross-entropy", "ce", False, ""), ("M1 MLP, weighted CE", "ce", True, ""),
                   ("M2 MLP, focal loss", "focal", True, ""),
                   ("M3 MLP, focal + SMOTE", "focal", True, "smote")]

    if args.only != "mlp":
        for method, cw, rs in rf_methods:
            print(f"\n[{method}]")
            for seed in [config.SEED + i for i in range(args.rf_seeds)]:
                X, y = data_for(rs, seed)
                t = time.time()
                rf = RandomForestClassifier(n_estimators=args.trees, class_weight=cw, min_samples_leaf=2,
                                            n_jobs=-1, random_state=seed).fit(X, y)
                sec = time.time() - t
                record("RF", method, seed, rf.predict_proba(Xva), rf.predict_proba(Xte), sec, len(y))
                del rf, X, y
                gc.collect()
    if args.only != "rf":
        for method, loss, weighted, rs in mlp_methods:
            print(f"\n[{method}]")
            for seed in [config.SEED + i for i in range(args.mlp_seeds)]:
                X, y = data_for(rs, seed)
                t = time.time()
                model, eps = fit_mlp(X, y, Xva, yva, n, loss, seed, args.epochs, weighted)
                sec = time.time() - t
                print(f"  ({eps} epoch, {sec:.0f}s)")
                record("MLP", method, seed, predict_proba(model, Xva), predict_proba(model, Xte), sec, len(y))
                del model, X, y
                gc.collect()

    df, pc = pd.DataFrame(rows), pd.DataFrame(pcs)
    df.to_csv(out / "metrics.csv", index=False)
    pc.to_csv(out / "per_class.csv", index=False)
    fig_tradeoff(df, out / "figures")

    g = df.groupby("row", sort=False)
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    best = mean[mean.index.str.startswith("R")]["rare_f1"].idxmax() if args.only != "mlp" else mean["rare_f1"].idxmax()
    first = df["row"].iloc[0]
    fig_rare_classes(pc, rare_names, first, best, out / "figures")

    L = [f"# 클래스 불균형 완화 실험 ({config.DATASET_LABEL}, 피처: {args.features}, {Xtr.shape[1]}개)\n",
         f"같은 test 세트 {len(yte):,}행. RF 시드 {args.rf_seeds}개, MLP 시드 {args.mlp_seeds}개 평균"
         f"(± 표준편차). SMOTE 목표 {args.smote_target:,}개, 언더샘플링 상한 {args.under_cap:,}개 (train 에만).  ",
         f"희귀 공격 {len(rare_names)}종 = train 비중 1% 미만: {', '.join(rare_names)}  ",
         "'+ val bias' = 검증 세트 Macro-F1 최대가 되도록 정한 클래스별 판정 기준을 test 에 그대로 적용.\n",
         "## 방법별 성능\n",
         "| 방법 | train 행 수 | " + " | ".join(h for _, h in COLS) + " |",
         "|---|---|" + "---|" * len(COLS)]
    for name in mean.index:
        cells = [f"{mean.loc[name, c]:.2%}" if c == "fpr" else
                 f"{mean.loc[name, c]:.3f}" + (f" ± {std.loc[name, c]:.3f}" if std.loc[name, c] > 0 else "")
                 for c, _ in COLS]
        L.append(f"| {name} | {int(mean.loc[name, 'n_train']):,} | " + " | ".join(cells) + " |")
    m = pc.groupby(["row", "class"])[["f1", "alarm"]].mean()
    L += ["", f"## 희귀 공격 클래스별: {first} → {best}\n",
          "| 클래스 | test 건수 | F1 전 | F1 후 | 경보율 전 | 경보율 후 |", "|---|---|---|---|---|---|"]
    for c in rare_names:
        a, b = m.loc[(first, c)], m.loc[(best, c)]
        L.append(f"| {c} | {int((yte == classes.index(c)).sum())} | {a['f1']:.3f} | {b['f1']:.3f} | "
                 f"{a['alarm']:.1%} | {b['alarm']:.1%} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"저장 완료: {out}")


if __name__ == "__main__":
    main()
