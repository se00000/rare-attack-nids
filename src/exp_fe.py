"""피처 엔지니어링(FE) 실험: 도메인 지식 피처가 '희귀 공격' 탐지를 얼마나 끌어올리나

    NIDS_LEVEL=34 python -m src.exp_fe               # RF, 시드 3개
    NIDS_LEVEL=34 python -m src.exp_fe --xgb         # + XGBoost(GPU)로 기본 vs 전체 FE 비교

기본 전처리 결과(data/processed_ciciot2023_<L>/dataset.npz)를 그대로 쓴다.
저장된 값은 signed-log + StandardScaler 를 거친 값이라, 스케일러를 역으로 적용해 원본 값을 복원한 뒤
src/features.py 의 피처를 계산하고, 다시 signed-log + StandardScaler(train으로만 fit)를 적용한다.
(test 원본 값 X_test_raw 와 비교해 복원 오차를 출력한다.)  train / val / test 분할은 기존과 같다.

설정
  base            : 원본 피처 37개
  + <그룹>         : 그룹 하나만 추가 (flags / size / rate / ttl / protocol)
  all             : 5개 그룹 모두
  all + cleanup   : 모두 + 중복 정보 컬럼 제거 (Variance = Std^2, Tot sum = AVG * Number)

희귀 공격 = train 에서 비중이 1% 미만인 공격 클래스. 지표는 test 세트 기준이며,
RF 무작위성 때문에 시드 3개 평균 ± 표준편차를 보고한다.

출력: results/ciciot2023_<L>/fe_experiment/  (summary.md, metrics.csv, per_class.csv, figures/*.png)
"""
import argparse
import gc
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

import config
from src import features as fe
from src import plot_style as ps
from src.utils import get_device, load_dataset, set_seed, signed_log

OUT = config.RESULTS_DIR / "fe_experiment"
FIG = OUT / "figures"
plt = ps.plt
RARE_SHARE = 0.01


def inverse_signed_log(Y):
    return np.sign(Y) * np.expm1(np.abs(Y))


def restore_raw(d, scaler, features):
    """스케일된 값 -> 원본 값. test는 저장된 원본(X_test_raw)과 비교해 복원 오차를 확인한다."""
    raw = {}
    for s in ("train", "val", "test"):
        raw[s] = pd.DataFrame(inverse_signed_log(scaler.inverse_transform(d[f"X_{s}"].astype(np.float64))),
                              columns=features)
    ref = d["X_test_raw"].astype(np.float64)
    rel = np.abs(raw["test"].to_numpy() - ref) / np.maximum(np.abs(ref), 1.0)
    print(f"  원본 값 복원 오차(test, 상대): 최대 {rel.max():.2e}, 평균 {rel.mean():.2e}")
    raw["test"] = pd.DataFrame(ref, columns=features)          # test는 저장된 원본을 그대로 쓴다
    return raw


def build(raw, groups):
    """FE 피처를 붙이고 signed-log + StandardScaler (train으로만 fit)."""
    frames = {s: fe.add_features(raw[s], groups) for s in raw}
    cols = list(frames["train"].columns)
    arr = {s: np.nan_to_num(frames[s][cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
           for s in frames}
    scaler = StandardScaler().fit(signed_log(arr["train"]))
    return {s: scaler.transform(signed_log(a)).astype(np.float32) for s, a in arr.items()}, cols


def metrics(y, proba, rare, benign=0):
    n = proba.shape[1]
    p = proba.argmax(1)
    f1 = f1_score(y, p, labels=range(n), average=None, zero_division=0)
    rec = recall_score(y, p, labels=range(n), average=None, zero_division=0)
    ap = np.array([average_precision_score(y == c, proba[:, c]) if (y == c).any() else np.nan
                   for c in range(n)])
    atk = y != benign
    return {
        "macro_f1": f1.mean(),
        "rare_f1": f1[rare].mean(),
        "rare_recall": rec[rare].mean(),
        "rare_pr_auc": np.nanmean(ap[rare]),
        "macro_pr_auc": np.nanmean(ap),
        "detection": (p[atk] != benign).mean(),
        "fpr": (p[~atk] != benign).mean(),
        "accuracy": (p == y).mean(),
    }, f1, rec


def fit_rf(Xtr, ytr, seed, trees):
    return RandomForestClassifier(n_estimators=trees, class_weight="balanced_subsample",
                                  min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(Xtr, ytr)


def fit_xgb(Xtr, ytr, Xva, yva, n, seed):
    import xgboost as xgb
    from src.exp_improve import class_weights
    device = "cuda" if get_device().type == "cuda" else "cpu"
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.1, max_depth=10, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", device=device,
                          early_stopping_rounds=50, eval_metric="mlogloss", random_state=seed)
    m.fit(Xtr, ytr, sample_weight=class_weights(ytr, n), eval_set=[(Xva, yva)], verbose=False)
    return m


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
def fig_configs(df):
    rf = df[df["model"] == "RF"]
    g = rf.groupby("config", sort=False)
    names = list(g.groups)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(names) + 1.8), sharey=True)
    for ax, (col, title) in zip(axes, [("rare_f1", "Rare-attack mean F1"),
                                        ("macro_f1", "Macro-F1 (all 34 classes)")]):
        m, s = g[col].mean().loc[names], g[col].std().fillna(0).loc[names]
        y = np.arange(len(names))
        colors = [ps.MUTED] + [ps.SERIES[0]] * (len(names) - 1)
        ax.barh(y, m, 0.6, xerr=s, color=colors, edgecolor=ps.SURFACE,
                error_kw={"ecolor": ps.INK, "capsize": 3, "lw": 1})
        for yi, v in zip(y, m):
            ax.text(v + s.max() + 0.004, yi, f"{v:.3f}" + (f" ({v - m.iloc[0]:+.3f})" if yi else ""),
                    va="center", fontsize=9, color=ps.INK)
        lo = np.floor((m.min() - 0.05) * 20) / 20
        ax.set_xlim(max(0, lo), min(1.0, m.max() + 0.08))
        ax.set_yticks(y, names)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    axes[0].invert_yaxis()
    fig.suptitle(f"{config.DATASET_LABEL}: feature engineering ablation (RF, mean ± std of seeds)")
    fig.savefig(FIG / "fe_01_ablation.png")
    plt.close(fig)


def fig_rare_classes(pc, rare_names, a, b):
    sub = pc[pc["class"].isin(rare_names)]
    m = sub.groupby(["config", "class"])["f1"].mean().unstack(0)[[a, b]].loc[rare_names]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rare_names) + 1.6))
    y = np.arange(len(rare_names))
    ax.barh(y - 0.2, m[a], 0.4, color=ps.MUTED, label=a)
    ax.barh(y + 0.2, m[b], 0.4, color=ps.SERIES[0], label=b)
    for yi, (va, vb) in enumerate(zip(m[a], m[b])):
        ax.text(max(va, vb) + 0.01, yi, f"{vb - va:+.3f}", va="center", fontsize=9,
                color=ps.SERIES[2] if vb >= va else ps.CRITICAL)
    ax.set_yticks(y, rare_names)
    ax.invert_yaxis()
    ax.set_xlim(0, min(1.0, m.to_numpy().max() + 0.12))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 on test set (RF, mean of seeds)")
    ax.set_title("Rare attacks (<1% of training data): before vs after FE")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(FIG / "fe_02_rare_classes.png")
    plt.close(fig)


def fig_importance(imp, new_cols, top=20):
    imp = imp.sort_values("importance", ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(imp) + 1.4))
    y = np.arange(len(imp))
    colors = [ps.SERIES[1] if f in new_cols else ps.MUTED for f in imp["feature"]]
    ax.barh(y, imp["importance"], 0.65, color=colors)
    ax.set_yticks(y, imp["feature"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("RF impurity importance")
    ax.set_title(f"Top {top} features after FE (orange = engineered)")
    fig.savefig(FIG / "fe_03_importance.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--xgb", action="store_true", help="XGBoost로 base vs all+cleanup 도 비교")
    ap.add_argument("--subsample", type=int, default=0, help="train을 이만큼만 (빠른 동작 확인용)")
    args = ap.parse_args()
    if config.DATASET != "ciciot2023" or config.TAG:
        raise SystemExit("기본 CICIoT2023 데이터(NIDS_TAG 없이)에서 실행하세요.")

    set_seed()
    ps.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    d, meta = load_dataset()
    classes, features, n = meta["classes"], meta["features"], len(meta["classes"])
    scaler = joblib.load(config.MODELS_DIR / "preprocessor.joblib")["scaler"]
    y = {s: d[f"y_{s}"] for s in ("train", "val", "test")}
    print("원본 값 복원...")
    raw = restore_raw(d, scaler, features)
    if args.subsample:
        idx = np.random.default_rng(config.SEED).choice(len(y["train"]), args.subsample, replace=False)
        raw["train"], y["train"] = raw["train"].iloc[idx].reset_index(drop=True), y["train"][idx]

    share = np.bincount(y["train"], minlength=n) / len(y["train"])
    rare = np.array([c != 0 and share[c] < RARE_SHARE for c in range(n)])
    rare_names = [classes[c] for c in np.where(rare)[0]]
    print(f"희귀 공격 {rare.sum()}종 (train 비중 < {RARE_SHARE:.0%}): {rare_names}")

    configs = [("base", [])] + [(f"+ {g}", [g]) for g in fe.GROUPS] + \
              [("all", list(fe.GROUPS)), ("all + cleanup", list(fe.GROUPS) + ["cleanup"])]
    seeds = [config.SEED + i for i in range(args.seeds)]
    rows, pcs, imp_all = [], [], None

    def record(model, name, seed, proba, n_feat, sec):
        m, f1, rec = metrics(y["test"], proba, rare)
        rows.append({"model": model, "config": name, "seed": seed, "n_features": n_feat,
                     "train_sec": sec, **m})
        pcs.extend({"model": model, "config": name, "seed": seed, "class": c, "f1": f1[i],
                    "recall": rec[i]} for i, c in enumerate(classes))
        print(f"  [{model}] {name:<14} seed {seed}  희귀 F1 {m['rare_f1']:.4f}  희귀 Recall "
              f"{m['rare_recall']:.4f}  희귀 PR-AUC {m['rare_pr_auc']:.4f}  Macro-F1 {m['macro_f1']:.4f}  "
              f"FPR {m['fpr']:.2%}  ({sec:.0f}s)", flush=True)

    for name, groups in configs:
        X, cols = build(raw, groups)
        print(f"\n[{name}] 피처 {len(cols)}개")
        for seed in seeds:
            t = time.time()
            rf = fit_rf(X["train"], y["train"], seed, args.trees)
            sec = time.time() - t
            record("RF", name, seed, rf.predict_proba(X["test"]), len(cols), sec)
            if name == "all + cleanup" and seed == seeds[0]:
                imp_all = pd.DataFrame({"feature": cols, "importance": rf.feature_importances_})
            del rf
            gc.collect()
        if args.xgb and name in ("base", "all + cleanup"):
            t = time.time()
            xg = fit_xgb(X["train"], y["train"], X["val"], y["val"], n, config.SEED)
            record("XGBoost", name, config.SEED, xg.predict_proba(X["test"]), len(cols), time.time() - t)
            del xg
            gc.collect()
        del X

    df, pc = pd.DataFrame(rows), pd.DataFrame(pcs)
    df.to_csv(OUT / "metrics.csv", index=False)
    pc.to_csv(OUT / "per_class.csv", index=False)
    new_cols = set(imp_all["feature"]) - set(features)
    imp_all.sort_values("importance", ascending=False).to_csv(OUT / "importance_all.csv", index=False)

    print("\n그래프 생성...")
    rfpc = pc[pc["model"] == "RF"]
    fig_configs(df)
    fig_rare_classes(rfpc, rare_names, "base", "all + cleanup")
    fig_importance(imp_all, new_cols)

    # ---------------- summary.md ----------------
    cols_show = [("rare_f1", "희귀 F1"), ("rare_recall", "희귀 Recall"), ("rare_pr_auc", "희귀 PR-AUC"),
                 ("macro_f1", "Macro-F1"), ("detection", "공격 탐지율"), ("fpr", "오탐률")]
    L = [f"# 피처 엔지니어링 실험 ({config.DATASET_LABEL})\n",
         f"test {len(y['test']):,}행 (기존과 같은 분할). RF 시드 {len(seeds)}개 평균 ± 표준편차.  ",
         f"희귀 공격 {len(rare_names)}종 = train 비중 1% 미만 공격: {', '.join(rare_names)}\n",
         "## 설정별 성능 (RF)\n",
         "| 설정 | 피처 수 | " + " | ".join(h for _, h in cols_show) + " |",
         "|---|---|" + "---|" * len(cols_show)]
    g = df[df["model"] == "RF"].groupby("config", sort=False)
    base_m = g.mean(numeric_only=True).iloc[0]
    for name, sub in g:
        cells = []
        for c, _ in cols_show:
            m, s = sub[c].mean(), sub[c].std()
            if c == "fpr":
                cells.append(f"{m:.2%}")
            else:
                delta = f" ({m - base_m[c]:+.3f})" if name != "base" else ""
                cells.append(f"{m:.4f} ± {s:.4f}{delta}")
        L.append(f"| {name} | {int(sub['n_features'].iloc[0])} | " + " | ".join(cells) + " |")
    if args.xgb:
        L += ["", "## XGBoost (GPU, 시드 1개)\n", "| 설정 | " + " | ".join(h for _, h in cols_show) + " |",
              "|---|" + "---|" * len(cols_show)]
        for _, r in df[df["model"] == "XGBoost"].iterrows():
            L.append(f"| {r['config']} | " + " | ".join(
                f"{r[c]:.2%}" if c == "fpr" else f"{r[c]:.4f}" for c, _ in cols_show) + " |")
    m = rfpc.groupby(["config", "class"])[["f1", "recall"]].mean()
    L += ["", "## 희귀 공격 클래스별 (RF, 시드 평균)\n",
          "| 클래스 | test 건수 | F1 base | F1 all+cleanup | 변화 | Recall base | Recall all+cleanup |",
          "|---|---|---|---|---|---|---|"]
    for c in rare_names:
        a, b = m.loc[("base", c)], m.loc[("all + cleanup", c)]
        L.append(f"| {c} | {int((y['test'] == classes.index(c)).sum())} | {a['f1']:.3f} | {b['f1']:.3f} | "
                 f"{b['f1'] - a['f1']:+.3f} | {a['recall']:.3f} | {b['recall']:.3f} |")
    top = imp_all.sort_values("importance", ascending=False).head(15).reset_index(drop=True)
    L += ["", "## 중요도 상위 15개 피처 (all + cleanup, RF) — ★ = 새로 만든 피처\n",
          "| 순위 | 피처 | 중요도 |", "|---|---|---|"]
    L += [f"| {i + 1} | {'★ ' if r['feature'] in new_cols else ''}{r['feature']} | {r['importance']:.4f} |"
          for i, r in top.iterrows()]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    main()
