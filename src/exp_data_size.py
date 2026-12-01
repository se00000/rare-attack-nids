"""데이터 양 실험: 희귀 클래스의 학습 데이터를 늘리면 성능이 오르는가? (CICIoT2023)

    python -m src.exp_data_size                  # RF + MLP
    python -m src.exp_data_size --skip-mlp       # RF만
    python -m src.exp_data_size --base-files 10  # '적은 데이터' 조건의 파일 수 (기본 10)

CICIoT2023 전체 CSV(MergedNN.csv)로 전처리한 데이터에서, 같은 test 세트로 두 조건을 비교한다.
  - 적은 데이터: 희귀 클래스(상한에 걸리지 않아 전부 쓴 클래스)는 앞의 N개 파일에서 온 행만 학습
  - 전체 데이터: 희귀 클래스도 모든 파일의 행을 학습
흔한 클래스는 두 조건 모두 같은 행을 쓰므로, 차이는 '희귀 클래스 데이터 양' 하나뿐이다.

출력: results/<데이터셋>/data_size_experiment/  (summary.md, metrics.csv, figures/*.png)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import config
from src import plot_style as ps
from src.models import predict_proba
from src.train_nn import fit_classifier
from src.utils import load_dataset, load_json, set_seed

OUT = config.RESULTS_DIR / "data_size_experiment"
FIG = OUT / "figures"
plt = ps.plt


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  data_size_experiment/figures/{name}")


def evaluate(y_test, pred, n_classes):
    return {"macro_f1": f1_score(y_test, pred, average="macro"),
            "fpr": float((pred[y_test == 0] != 0).mean()),
            "per_class_f1": f1_score(y_test, pred, labels=range(n_classes), average=None,
                                     zero_division=0)}


def fig_rare_f1(results, settings, models, rare, classes, n_train):
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 0.5 * len(rare) + 1.8),
                             squeeze=False, sharey=True)
    y = np.arange(len(rare))
    h = 0.38
    for ax, m in zip(axes[0], models):
        for k, s in enumerate(settings):
            vals = [results[(m, s)]["per_class_f1"][classes.index(c)] for c in rare]
            ax.barh(y + (k - 0.5) * h, vals, h, color=ps.SERIES[k], edgecolor=ps.SURFACE,
                    label=f"{s} ({sum(n_train[s][c] for c in rare):,} rare-class train rows)")
            for yi, v in zip(y + (k - 0.5) * h, vals):
                ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7, color=ps.INK_2)
        ax.set_yticks(y, [f"{c}  ({n_train[settings[0]][c]:,} → {n_train[settings[1]][c]:,})"
                          for c in rare])
        ax.set_xlim(0, 1.08)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("F1 score (same test set)")
        ax.set_title(ps.MODEL_LABELS[m])
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("More training data for rare attacks: per-class F1", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "ds_01_rare_class_f1.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-files", type=int, default=10)
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    args = ap.parse_args()

    set_seed()
    ps.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    d, meta = load_dataset()
    S = np.load(config.PROCESSED_DIR / "sources.npz")
    classes = meta["classes"]
    n_files = len(meta["source_files"])
    if n_files <= args.base_files:
        raise SystemExit(f"파일이 {n_files}개뿐입니다. --base-files({args.base_files})보다 많은 "
                         f"CSV로 전처리해야 비교할 수 있습니다.")
    clean, used = meta["class_counts_clean"], meta["class_counts_used"]
    rare = [c for c in classes if used[c] == clean[c] and c != "Benign"]
    rare_idx = np.array([classes.index(c) for c in rare])
    few, full = f"{args.base_files} files", f"all {n_files} files"
    settings = [few, full]

    def mask(y, src):    # '적은 데이터': 희귀 클래스는 앞 N개 파일에서 온 행만
        return ~np.isin(y, rare_idx) | (src < args.base_files)

    masks = {few: (mask(d["y_train"], S["src_train"]), mask(d["y_val"], S["src_val"])),
             full: (np.ones(len(d["y_train"]), bool), np.ones(len(d["y_val"]), bool))}
    n_train = {s: {c: int((d["y_train"][masks[s][0]] == classes.index(c)).sum()) for c in rare}
               for s in settings}
    print(f"희귀 클래스 {len(rare)}개: " + ", ".join(f"{c} {n_train[few][c]}→{n_train[full][c]}"
                                                 for c in rare))

    models = ["rf"] + ([] if args.skip_mlp else ["mlp"])
    results = {}
    for s in settings:
        tr, va = masks[s]
        Xtr, ytr = d["X_train"][tr], d["y_train"][tr]
        for m in models:
            print(f"\n[{s}] {ps.MODEL_LABELS[m]} 학습 (train {tr.sum():,}행)")
            if m == "rf":
                rf = RandomForestClassifier(
                    n_estimators=args.trees, class_weight="balanced_subsample", min_samples_leaf=2,
                    n_jobs=-1, random_state=config.SEED).fit(Xtr, ytr)
                pred = rf.predict(d["X_test"])
            else:
                model, _, _ = fit_classifier("mlp", Xtr, ytr, d["X_val"][va], d["y_val"][va],
                                             len(classes), epochs=args.epochs)
                pred = predict_proba(model, d["X_test"]).argmax(1)
            r = results[(m, s)] = evaluate(d["y_test"], pred, len(classes))
            print(f"  macro-F1 {r['macro_f1']:.4f}  희귀 클래스 평균 F1 "
                  f"{r['per_class_f1'][rare_idx].mean():.4f}  FPR {r['fpr']:.2%}")

    rows = [{"model": ps.MODEL_LABELS[m], "setting": s, "macro_f1": results[(m, s)]["macro_f1"],
             "rare_mean_f1": results[(m, s)]["per_class_f1"][rare_idx].mean(),
             "fpr": results[(m, s)]["fpr"],
             **{f"f1_{c}": v for c, v in zip(classes, results[(m, s)]["per_class_f1"])}}
            for m in models for s in settings]
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)

    print("\n그래프 생성:")
    fig_rare_f1(results, settings, models, rare, classes, n_train)

    L = ["# 데이터 양 실험 결과\n",
         f"같은 test 세트({len(d['y_test']):,}행)로 비교. 흔한 클래스의 학습 데이터는 두 조건이 같고, "
         f"희귀 클래스(상한 미만이라 전부 사용한 {len(rare)}개)만 '{few}' vs '{full}'로 다르다.\n",
         "## 전체 성능\n", "| 모델 | 조건 | Macro-F1 | 희귀 클래스 평균 F1 | 오탐률 |", "|---|---|---|---|---|"]
    L += [f"| {r['model']} | {r['setting']} | {r['macro_f1']:.4f} | {r['rare_mean_f1']:.4f} | "
          f"{r['fpr']:.2%} |" for r in rows]
    L += ["", "## 희귀 클래스별 F1\n",
          "| 클래스 | 학습 행 수 | " + " | ".join(f"{ps.MODEL_LABELS[m]} {s}" for m in models
                                             for s in settings) + " |",
          "|---|---|" + "---|" * (len(models) * len(settings))]
    for c in rare:
        i = classes.index(c)
        vals = " | ".join(f"{results[(m, s)]['per_class_f1'][i]:.3f}" for m in models for s in settings)
        L.append(f"| {c} | {n_train[few][c]:,} → {n_train[full][c]:,} | {vals} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    main()
