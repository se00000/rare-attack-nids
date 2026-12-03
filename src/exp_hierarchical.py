"""계층형 분류 실험: 범주를 먼저 맞히고, 범주 안에서 세부 공격을 맞히면 나아지는가? (CICIoT2023 34클래스)

    NIDS_LEVEL=34 python -m src.exp_hierarchical [--trees 100]

비교 (모두 Random Forest, 같은 34클래스 train/test)
  - 평면(flat)   : 34클래스를 한 번에 분류 (기존 train_rf와 같은 설정)
  - 계층형       : 1단계 RF가 8개 범주(정상 + 공격 7범주)를 맞히고,
                   2단계에서 그 범주 전용 RF가 세부 공격을 맞힌다 (범주 안 클래스가 1개면 그대로)
  - 계층형(정답 범주): 2단계에 1단계 예측 대신 '정답 범주'를 넣은 경우.
                   1단계를 완벽하게 했다면 얼마나 될지(상한)와, 오류가 어느 단계에서 생기는지를 본다.

출력: results/ciciot2023_34/hierarchical_experiment/  (summary.md, metrics.csv, figures/*.png)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import config
from src import plot_style as ps
from src.preprocess import CICIOT_GROUPS
from src.utils import load_dataset, set_seed

OUT = config.RESULTS_DIR / "hierarchical_experiment"
FIG = OUT / "figures"
SETTINGS = ["Flat (34 classes at once)", "Hierarchical (category -> attack)",
            "Hierarchical, true category (upper bound)"]
SETTING_KO = dict(zip(SETTINGS, ["평면", "계층형", "계층형(정답 범주)"]))
plt = ps.plt


def group_of(name):
    if name == "Benign":
        return "Benign"
    return next(g for prefix, g in CICIOT_GROUPS.items() if name.startswith(prefix))


def rf(trees):
    return RandomForestClassifier(n_estimators=trees, class_weight="balanced_subsample",
                                  min_samples_leaf=2, n_jobs=-1, random_state=config.SEED)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  hierarchical_experiment/figures/{name}")


def fig_by_group(table, groups):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(groups))
    w = 0.8 / len(SETTINGS)
    for k, s in enumerate(SETTINGS):
        vals = [table.loc[g, s] for g in groups]
        bars = ax.bar(x + (k - 1) * w, vals, w, color=[ps.MUTED, ps.SERIES[0], ps.SERIES[2]][k],
                      label=s, edgecolor=ps.SURFACE)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7,
                    color=ps.INK_2)
    ax.set_xticks(x, [f"{g}\n({n} cls)" for g, n in zip(groups, table.loc[groups, "n_classes"])])
    ax.set_ylim(0, 1.1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean F1 of the attacks in the category")
    ax.set_title("Flat vs hierarchical classification, by attack category (Random Forest)")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.32))
    save(fig, "hc_01_f1_by_category.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    args = ap.parse_args()
    if config.DATASET != "ciciot2023" or config.LEVEL != "34":
        raise SystemExit("CICIoT2023 34클래스(NIDS_LEVEL=34)에서만 의미가 있는 실험입니다.")

    set_seed()
    ps.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    d, meta = load_dataset()
    classes = meta["classes"]
    groups = ["Benign"] + sorted({group_of(c) for c in classes} - {"Benign"})
    cls_group = np.array([groups.index(group_of(c)) for c in classes])   # 34클래스 -> 범주 번호
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    gtr, gte = cls_group[ytr], cls_group[yte]

    print("[1/3] 평면 RF (34클래스)")
    flat = rf(args.trees).fit(Xtr, ytr).predict(Xte)

    print("[2/3] 계층형: 1단계 범주 RF + 범주별 2단계 RF")
    stage1 = rf(args.trees).fit(Xtr, gtr).predict(Xte)
    experts = {}
    for gi, g in enumerate(groups):
        members = np.where(cls_group == gi)[0]
        if len(members) == 1:
            experts[gi] = members[0]
        else:
            m = gtr == gi
            experts[gi] = rf(args.trees).fit(Xtr[m], ytr[m])
            print(f"  {g}: 세부 클래스 {len(members)}개, 학습 {m.sum():,}행")

    def route(group_pred):
        out = np.empty(len(group_pred), dtype=np.int64)
        for gi, e in experts.items():
            m = group_pred == gi
            if m.any():
                out[m] = e if isinstance(e, (int, np.integer)) else e.predict(Xte[m])
        return out

    preds = {SETTINGS[0]: flat, SETTINGS[1]: route(stage1), SETTINGS[2]: route(gte)}

    print("[3/3] 평가")
    per_class = {s: f1_score(yte, p, labels=range(len(classes)), average=None, zero_division=0)
                 for s, p in preds.items()}
    rows = []
    for s, p in preds.items():
        rows.append({"setting": s, "macro_f1_34": f1_score(yte, p, average="macro"),
                     "accuracy": float((p == yte).mean()),
                     "category_macro_f1": f1_score(gte, cls_group[p], average="macro"),
                     "fpr": float((p[yte == 0] != 0).mean())})
        print(f"  {s:<42} 34클래스 Macro-F1 {rows[-1]['macro_f1_34']:.4f}  정확도 "
              f"{rows[-1]['accuracy']:.4f}  범주 Macro-F1 {rows[-1]['category_macro_f1']:.4f}  "
              f"FPR {rows[-1]['fpr']:.2%}")
    print(f"  1단계 범주 정확도 {float((stage1 == gte).mean()):.4f}")
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)

    table = pd.DataFrame({s: [per_class[s][cls_group == gi].mean() for gi in range(len(groups))]
                          for s in SETTINGS}, index=groups)
    table["n_classes"] = [int((cls_group == gi).sum()) for gi in range(len(groups))]
    print("\n범주별 세부 공격 평균 F1")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n그래프 생성:")
    fig_by_group(table, groups)

    L = ["# 계층형 분류 실험 결과 (CICIoT2023 34클래스, Random Forest)\n",
         "1단계에서 8개 범주(정상 + 공격 7범주)를 맞히고, 2단계에서 범주 전용 RF가 세부 공격을 맞힌다. "
         "'계층형(정답 범주)'는 1단계 대신 정답 범주를 넣은 상한이다.\n",
         "## 전체 성능\n", "| 방식 | 34클래스 Macro-F1 | 정확도 | 범주 Macro-F1 | 오탐률 |",
         "|---|---|---|---|---|"]
    L += [f"| {SETTING_KO[r['setting']]} | {r['macro_f1_34']:.4f} | {r['accuracy']:.4f} | "
          f"{r['category_macro_f1']:.4f} | {r['fpr']:.2%} |" for r in rows]
    L += ["", f"1단계 범주 분류 정확도: {float((stage1 == gte).mean()):.4f}\n",
          "## 범주별 세부 공격 평균 F1\n",
          "| 범주 | 클래스 수 | " + " | ".join(SETTING_KO[s] for s in SETTINGS) + " |",
          "|---|---|" + "---|" * len(SETTINGS)]
    L += [f"| {g} | {table.loc[g, 'n_classes']} | " +
          " | ".join(f"{table.loc[g, s]:.3f}" for s in SETTINGS) + " |" for g in groups]
    L += ["", "## 클래스별 F1\n", "| 클래스 | 범주 | " + " | ".join(SETTING_KO[s] for s in SETTINGS) + " |",
          "|---|---|" + "---|" * len(SETTINGS)]
    L += [f"| {c} | {groups[cls_group[i]]} | " + " | ".join(f"{per_class[s][i]:.3f}" for s in SETTINGS)
          + " |" for i, c in enumerate(classes)]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    main()
