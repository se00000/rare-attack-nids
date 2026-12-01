"""성능 개선 실험: 단계별로 무엇이 얼마나 기여했나 (CICIoT2023, 같은 test 세트)

    NIDS_TAG=big NIDS_LEVEL=34 python -m src.preprocess     # 학습 데이터를 늘린 버전 (test는 기본 버전 것)
    NIDS_TAG=big NIDS_LEVEL=34 python -m src.exp_improve

단계 (test 세트는 모두 기본 버전과 같다)
  1. RF, 기본 데이터        : 기본 버전에서 학습한 RF (results/ciciot2023_<L>/preds_rf.npz 재사용)
  2. RF, 학습 데이터 확대    : 헷갈리는 흔한 클래스(DoS/DDoS/정상 등)의 학습 상한을 3배로
  3. XGBoost (GPU)         : 같은 데이터, 부스팅 모델
  4. + 클래스별 판정 기준 조정 : 클래스마다 확률에 더하는 값(bias)을 '검증 세트' Macro-F1이 최대가 되도록 맞춤
  5. RF + XGBoost 앙상블 + 판정 기준 조정
판정 기준은 검증 세트로만 정하고 test 세트는 마지막 평가에만 쓴다.

출력: results/ciciot2023_<L>_big/improvement_experiment/  (summary.md, metrics.csv, figures/*.png)
"""
import argparse
import gc
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import config
from src import plot_style as ps
from src.utils import get_device, load_dataset, set_seed

OUT = config.RESULTS_DIR / "improvement_experiment"
FIG = OUT / "figures"
plt = ps.plt


def fast_macro_f1(y, p, n):
    cm = np.bincount(y * n + p, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0)))


def tune_bias(logp, y, n, grid=np.linspace(-3, 3, 25), passes=3):
    """클래스별로 log 확률에 더할 값을 하나씩 바꿔 가며 검증 Macro-F1을 최대로 (좌표 상승법)."""
    b = np.zeros(n)
    best = fast_macro_f1(y, (logp + b).argmax(1), n)
    for _ in range(passes):
        for c in range(n):
            for g in grid:
                trial = b.copy()
                trial[c] = g
                s = fast_macro_f1(y, (logp + trial).argmax(1), n)
                if s > best + 1e-6:
                    best, b = s, trial
    return b, best


def class_weights(y, n):
    counts = np.bincount(y, minlength=n)
    w = np.sqrt(counts.sum() / (n * np.maximum(counts, 1)))
    return (w / w.mean())[y]


def scores(name, y, p, classes, groups):
    n = len(classes)
    f1s = f1_score(y, p, labels=range(n), average=None, zero_division=0)
    row = {"step": name, "macro_f1": float(f1s.mean()), "accuracy": float((p == y).mean()),
           "fpr": float((p[y == 0] != 0).mean())}
    row.update({f"{g}_f1": float(f1s[idx].mean()) for g, idx in groups.items()})
    print(f"  {name:<44} Macro-F1 {row['macro_f1']:.4f}  정확도 {row['accuracy']:.4f}  "
          f"FPR {row['fpr']:.2%}  " + "  ".join(f"{g} {row[f'{g}_f1']:.3f}" for g in groups),
          flush=True)
    return row, f1s


def fig_steps(df):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(df) + 1.6))
    y = np.arange(len(df))
    base = df["macro_f1"].iloc[0]
    colors = [ps.MUTED] + [ps.SERIES[0]] * (len(df) - 1)
    ax.barh(y, df["macro_f1"], 0.6, color=colors, edgecolor=ps.SURFACE)
    for yi, v in zip(y, df["macro_f1"]):
        ax.text(v + 0.004, yi, f"{v:.3f}  ({v - base:+.3f})" if yi else f"{v:.3f}", va="center",
                fontsize=9, color=ps.INK_2)
    lo = np.floor((df["macro_f1"].min() - 0.03) * 20) / 20
    ax.set_xlim(lo, min(1.0, df["macro_f1"].max() + 0.06))
    ax.set_yticks(y, df["step"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro-F1 on the same test set")
    ax.set_title(f"{config.DATASET_LABEL}: what each step adds")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "imp_01_steps.png")
    plt.close(fig)
    print("  improvement_experiment/figures/imp_01_steps.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    args = ap.parse_args()
    if config.TAG != "big":
        raise SystemExit("NIDS_TAG=big 으로 전처리한 데이터에서 실행하세요 (README 참고).")

    set_seed()
    ps.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    d, meta = load_dataset()
    classes, n = meta["classes"], len(meta["classes"])
    Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ("X_train", "y_train", "X_val", "y_val",
                                                   "X_test", "y_test"))
    base = np.load(config.BASE_RESULTS_DIR / "preds_rf.npz")
    if not np.array_equal(base["y_true"], yte):
        raise SystemExit("기본 버전 RF 결과와 test 세트가 다릅니다. 기본 버전을 다시 학습하세요.")
    words = {"Web": ("BACKDOOR", "BROWSER", "COMMAND", "SQL", "XSS", "UPLOADING", "Web"),
             "Recon": ("RECON", "VULNERABILITY", "Recon"), "DoS/DDoS": ("DOS-", "DDOS-", "DoS", "DDoS")}
    groups = {g: [i for i, c in enumerate(classes) if c.startswith(w) or c == w[-1]]
              for g, w in words.items()}
    groups = {g: idx for g, idx in groups.items() if idx}
    print(f"train {len(ytr):,} / val {len(yva):,} / test {len(yte):,}")

    rows, per_class = [], {}

    def add(name, p):
        r, f = scores(name, yte, p, classes, groups)
        rows.append(r)
        per_class[name] = f

    # 메모리(WSL 7.6GB) 때문에 XGBoost를 먼저 학습한다. 34클래스 RF는 모델만 수 GB라
    # 그 뒤에 XGBoost를 올리면 메모리를 넘는다 (RF를 지워도 Python이 메모리를 바로 돌려주지 않음).
    t = time.time()
    device = "cuda" if get_device().type == "cuda" else "cpu"
    xg = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.1, max_depth=10, subsample=0.8,
                           colsample_bytree=0.8, tree_method="hist", device=device,
                           early_stopping_rounds=50, eval_metric="mlogloss",
                           random_state=config.SEED)
    xg.fit(Xtr, ytr, sample_weight=class_weights(ytr, n), eval_set=[(Xva, yva)], verbose=False)
    print(f"  (XGBoost 학습 {time.time() - t:.0f}초, 트리 {xg.best_iteration + 1}라운드)")
    xg_va, xg_te = (np.log(np.maximum(xg.predict_proba(X), 1e-9)) for X in (Xva, Xte))
    del xg
    gc.collect()

    t = time.time()
    # 트리마다 학습 행 전체를 쓰면 트리가 너무 커져 메모리를 넘는다 -> 트리당 30만 행 표본
    rf = RandomForestClassifier(n_estimators=args.trees, class_weight="balanced_subsample",
                                min_samples_leaf=2, max_samples=min(1.0, 300_000 / len(ytr)),
                                n_jobs=-1, random_state=config.SEED).fit(Xtr, ytr)
    print(f"  (RF 학습 {time.time() - t:.0f}초)")
    rf_va, rf_te = (np.log(np.maximum(rf.predict_proba(X), 1e-9)) for X in (Xva, Xte))
    del rf
    gc.collect()

    add("1. RF, base training data", base["y_pred"])
    add("2. RF, more training data", rf_te.argmax(1))
    add("3. XGBoost (GPU), more training data", xg_te.argmax(1))

    b, best = tune_bias(xg_va, yva, n)
    print(f"  (판정 기준 조정: 검증 Macro-F1 {fast_macro_f1(yva, xg_va.argmax(1), n):.4f} -> {best:.4f})")
    add("4. XGBoost + per-class decision bias", (xg_te + b).argmax(1))

    ens_va, ens_te = (np.logaddexp(a, c) - np.log(2) for a, c in ((rf_va, xg_va), (rf_te, xg_te)))
    b2, best2 = tune_bias(ens_va, yva, n)
    print(f"  (앙상블 판정 기준 조정: 검증 Macro-F1 -> {best2:.4f})")
    add("5. RF + XGBoost ensemble + decision bias", (ens_te + b2).argmax(1))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    print("\n그래프 생성:")
    fig_steps(df)

    L = [f"# 성능 개선 실험 ({config.DATASET_LABEL}, 같은 test 세트 {len(yte):,}행)\n",
         "판정 기준(클래스별 bias)은 검증 세트로만 정했다. 1단계는 기본 데이터, 2~5단계는 학습 데이터를 늘린 버전"
         f"(train {len(ytr):,}행)이다.\n",
         "## 단계별 성능\n",
         "| 단계 | Macro-F1 | 변화 | 정확도 | 오탐률 | " + " | ".join(f"{g} F1" for g in groups) + " |",
         "|---|---|---|---|---|" + "---|" * len(groups)]
    for _, r in df.iterrows():
        L.append(f"| {r['step']} | {r['macro_f1']:.4f} | {r['macro_f1'] - df['macro_f1'].iloc[0]:+.4f} | "
                 f"{r['accuracy']:.4f} | {r['fpr']:.2%} | " +
                 " | ".join(f"{r[f'{g}_f1']:.3f}" for g in groups) + " |")
    L += ["", "## 클래스별 F1\n", "| 클래스 | " + " | ".join(s.split(".")[0] + "단계" for s in per_class) + " |",
          "|---|" + "---|" * len(per_class)]
    L += [f"| {c} | " + " | ".join(f"{per_class[s][i]:.3f}" for s in per_class) + " |"
          for i, c in enumerate(classes)]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    main()
