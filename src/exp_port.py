"""포트 실험: 목적지 포트(Destination Port)는 '실력'일까 '지름길'일까?

    python -m src.exp_port                # RF + MLP (약 5분)
    python -m src.exp_port --skip-mlp     # RF만 (약 1분)

질문 1. 포트를 피처로 넣으면 성능이 오르는가?
질문 2. 그 성능은 진짜 실력인가?
        -> 공격자가 포트만 바꾸면(정상 트래픽이 흔히 쓰는 포트로 위장) 어떻게 되는가?

비교 조건 (train/val/test 행은 모두 같고, 포트 컬럼 하나만 다르다)
  A. Without port   : 포트 없이 학습한 기본 모델 (results/preds_rf.npz, preds_mlp.npz 재사용)
  B. With port      : 포트를 피처로 추가해 학습
  C. Port changed   : B 모델로, 테스트 세트 '공격' 플로우의 포트를 정상 트래픽 포트로 바꿔서 평가
     (A 모델은 포트를 보지 않으므로 포트를 바꿔도 결과가 A와 같다)

출력: results/port_experiment/  (summary.md, metrics.csv, figures/*.png)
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
from src.utils import binary_summary, load_dataset, set_seed, signed_log

OUT = config.RESULTS_DIR / "port_experiment"
FIG = OUT / "figures"
SETTINGS = ["Without port", "With port", "With port, attacker changes port"]
SETTING_KO = {"Without port": "포트 없음 (기본)", "With port": "포트 포함",
              "With port, attacker changes port": "포트 포함 + 공격자가 포트 변경"}
SETTING_COLORS = dict(zip(SETTINGS, ps.SERIES[:3]))
plt = ps.plt


def add_port(X, ports, mu, sd):
    col = ((signed_log(ports.astype(np.float32)) - mu) / sd).astype(np.float32)
    return np.hstack([X, col[:, None]])


def scores(y_true, y_pred, n_classes, benign=0):
    b = binary_summary((y_true != benign).astype(int), (y_pred != benign).astype(int))
    return {"macro_f1": f1_score(y_true, y_pred, average="macro"),
            "detection_rate": b["detection_rate"], "fpr": b["fpr"],
            "per_class_f1": f1_score(y_true, y_pred, labels=range(n_classes),
                                     average=None, zero_division=0)}


def port_table(ports, y, classes, top=3):
    rows = []
    for i, c in enumerate(classes):
        share = pd.Series(ports[y == i]).value_counts(normalize=True)
        rows.append({
            "class": c,
            "top_port": int(share.index[0]),
            "top_share": float(share.iloc[0]),
            "top_ports": ", ".join(f"{int(k)} ({v:.0%})" for k, v in share.head(top).items()),
            "unique_ports": int(len(share)),
        })
    return pd.DataFrame(rows)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  port_experiment/figures/{name}")


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
def fig_top_port_share(pt: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(pt))
    v = pt["top_share"].to_numpy() * 100
    ax.barh(y, v, 0.6, color=ps.SERIES[0])
    for yi, vi, port, n_unique in zip(y, v, pt["top_port"], pt["unique_ports"]):
        label = (f"port {port}  ({vi:.0f}%)" if vi >= 5
                 else f"spread over {n_unique:,} ports")
        ax.text(vi + 1.5, yi, label, va="center", fontsize=9, color=ps.INK_2)
    ax.set_yticks(y, pt["class"])
    ax.invert_yaxis()
    ax.set_xlim(0, 130)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of flows on the single most common destination port (%)")
    ax.set_title("How concentrated is each class on one destination port?")
    save(fig, "port_01_top_port_share.png")


def fig_summary(results, models):
    metrics = [("macro_f1", "Macro-F1"), ("detection_rate", "Detection rate")]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.2), squeeze=False)
    w = 0.26
    for ax, m in zip(axes[0], models):
        x = np.arange(len(metrics))
        for k, s in enumerate(SETTINGS):
            vals = [results[(m, s)][key] for key, _ in metrics]
            bars = ax.bar(x + (k - 1) * w, vals, w, color=SETTING_COLORS[s], label=s,
                          edgecolor=ps.SURFACE)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center",
                        fontsize=8, color=ps.INK_2)
        ax.set_xticks(x, [lbl for _, lbl in metrics])
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="x", visible=False)
        ax.set_title(ps.MODEL_LABELS[m])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Destination port: with, without, and when the attacker changes it",
                 x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "port_02_summary.png")


def fig_per_class(results, models, classes):
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.8), squeeze=False,
                             sharey=True)
    y = np.arange(len(classes))
    h = 0.26
    for ax, m in zip(axes[0], models):
        for k, s in enumerate(SETTINGS):
            ax.barh(y + (k - 1) * h, results[(m, s)]["per_class_f1"], h,
                    color=SETTING_COLORS[s], label=s, edgecolor=ps.SURFACE)
        ax.set_yticks(y, classes)
        ax.set_xlim(0, 1.0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("F1 score")
        ax.set_title(ps.MODEL_LABELS[m])
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Per-class F1: which attacks depended on the port?", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "port_03_per_class_f1.png")


def fig_importance(imp_df: pd.DataFrame, top=12):
    port_rank = int(np.where(imp_df["feature"] == "Destination Port")[0][0]) + 1
    shown = imp_df.head(top)
    if port_rank > top:
        shown = pd.concat([shown, imp_df.iloc[[port_rank - 1]]])
    labels = [f"{f}  (#{port_rank})" if f == "Destination Port" and port_rank > top else f
              for f in shown["feature"]]
    colors = [ps.SERIES[1] if f == "Destination Port" else ps.SERIES[0] for f in shown["feature"]]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(shown))
    ax.barh(y, shown["importance"], 0.65, color=colors)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Gini importance")
    ax.set_title(f"Random Forest with port: Destination Port ranks #{port_rank} "
                 f"of {len(imp_df)} features")
    save(fig, "port_04_rf_importance.png")
    return port_rank


# ---------------------------------------------------------------------------
def write_summary(pt, results, models, classes, port_rank, n_features):
    L = ["# 포트 실험 결과\n",
         "같은 train/val/test 데이터에서 **목적지 포트(Destination Port) 컬럼 하나만** 넣고 빼서 비교했다.",
         "'공격자가 포트 변경'은 테스트 세트의 공격 플로우 포트를 정상 트래픽이 쓰는 포트 중 하나로 "
         "무작위로 바꾼 것이다 (패킷 내용과 통계는 그대로).\n",
         "## 1. 공격 유형별 목적지 포트 (train)\n",
         "| 클래스 | 가장 많은 포트 (비율) | 서로 다른 포트 수 |", "|---|---|---|"]
    L += [f"| {r['class']} | {r['top_ports']} | {r['unique_ports']:,} |" for _, r in pt.iterrows()]
    L += ["", "## 2. 성능 비교\n", "| 모델 | 조건 | Macro-F1 | 탐지율 | 오탐률 |", "|---|---|---|---|---|"]
    for m in models:
        for s in SETTINGS:
            r = results[(m, s)]
            L.append(f"| {ps.MODEL_LABELS[m]} | {SETTING_KO[s]} | {r['macro_f1']:.4f} | "
                     f"{r['detection_rate']:.2%} | {r['fpr']:.2%} |")
    L += ["", "## 3. 클래스별 F1\n"]
    head = ["클래스"] + [f"{ps.MODEL_LABELS[m]} {SETTING_KO[s]}" for m in models for s in SETTINGS]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, c in enumerate(classes):
        vals = [f"{results[(m, s)]['per_class_f1'][i]:.3f}" for m in models for s in SETTINGS]
        L.append(f"| {c} | " + " | ".join(vals) + " |")
    L += ["", f"## 4. Random Forest(포트 포함)에서 Destination Port 중요도: "
              f"**{port_rank}위** / {n_features}개\n"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--trees", type=int, default=config.RF_TREES)
    args = ap.parse_args()

    set_seed()
    ps.apply()
    OUT.mkdir(parents=True, exist_ok=True)

    d, meta = load_dataset()
    pp = config.PROCESSED_DIR / "ports.npz"
    if not pp.exists():
        raise SystemExit("data/processed/ports.npz 가 없습니다. `python -m src.preprocess` 를 "
                         "한 번 다시 실행하세요 (학습 데이터는 똑같이 만들어지므로 기존 모델은 그대로 씁니다).")
    P = np.load(pp)
    if (P["port_test"] < 0).all():
        raise SystemExit("이 데이터에는 Destination Port 컬럼이 없습니다.")

    classes = meta["classes"]
    n_classes = len(classes)
    y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
    models = ["rf"] + ([] if args.skip_mlp else ["mlp"])

    baseline = {}
    for m in models:
        f = config.RESULTS_DIR / f"preds_{m}.npz"
        if not f.exists():
            raise SystemExit(f"기본 모델 결과({f.name})가 없습니다. 기본 모델을 먼저 학습하세요.")
        b = np.load(f)
        if len(b["y_true"]) != len(y_test) or not np.array_equal(b["y_true"], y_test):
            raise SystemExit(f"{f.name} 이 현재 데이터와 맞지 않습니다. `python run_all.py` 로 "
                             f"기본 모델을 다시 학습하세요.")
        baseline[m] = b["y_pred"]

    print("[1/4] 공격 유형별 목적지 포트 (train)")
    pt = port_table(P["port_train"], y_train, classes)
    print(pt[["class", "top_ports", "unique_ports"]].to_string(index=False))

    print("\n[2/4] 포트 피처 추가 + '공격자가 포트 변경' 테스트 세트 만들기")
    lp = signed_log(P["port_train"].astype(np.float32))
    mu, sd = float(lp.mean()), float(lp.std() or 1.0)
    X_tr = add_port(d["X_train"], P["port_train"], mu, sd)
    X_va = add_port(d["X_val"], P["port_val"], mu, sd)
    X_te = add_port(d["X_test"], P["port_test"], mu, sd)
    rng = np.random.default_rng(config.SEED)
    attack = y_test != 0
    changed = P["port_test"].copy()
    changed[attack] = rng.choice(P["port_test"][~attack], attack.sum())
    X_te_changed = add_port(d["X_test"], changed, mu, sd)
    print(f"  공격 플로우 {attack.sum():,}개의 포트를 정상 트래픽 포트로 교체")

    results, imp_df = {}, None
    for m in models:
        results[(m, SETTINGS[0])] = scores(y_test, baseline[m], n_classes)
        print(f"\n[3/4] {ps.MODEL_LABELS[m]} 포트 포함 학습...")
        if m == "rf":
            clf = RandomForestClassifier(
                n_estimators=args.trees, class_weight="balanced_subsample", min_samples_leaf=2,
                n_jobs=-1, random_state=config.SEED).fit(X_tr, y_train)
            pred, pred_changed = clf.predict(X_te), clf.predict(X_te_changed)
            order = np.argsort(clf.feature_importances_)[::-1]
            feats = np.array(meta["features"] + ["Destination Port"])
            imp_df = pd.DataFrame({"feature": feats[order],
                                   "importance": clf.feature_importances_[order]})
        else:
            model, _, _ = fit_classifier("mlp", X_tr, y_train, X_va, y_val, n_classes,
                                         epochs=args.epochs)
            pred = predict_proba(model, X_te).argmax(1)
            pred_changed = predict_proba(model, X_te_changed).argmax(1)
        results[(m, SETTINGS[1])] = scores(y_test, pred, n_classes)
        results[(m, SETTINGS[2])] = scores(y_test, pred_changed, n_classes)

    print("\n[4/4] 결과")
    rows = []
    for m in models:
        for s in SETTINGS:
            r = results[(m, s)]
            rows.append({"model": ps.MODEL_LABELS[m], "setting": s, "macro_f1": r["macro_f1"],
                         "detection_rate": r["detection_rate"], "fpr": r["fpr"],
                         **{f"f1_{c}": v for c, v in zip(classes, r["per_class_f1"])}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    print(df[["model", "setting", "macro_f1", "detection_rate", "fpr"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n그래프 생성:")
    fig_top_port_share(pt)
    fig_summary(results, models)
    fig_per_class(results, models, classes)
    port_rank = fig_importance(imp_df)
    print(f"\nRF(포트 포함)에서 Destination Port 중요도 {port_rank}위 / {len(imp_df)}개")

    write_summary(pt, results, models, classes, port_rank, len(imp_df))
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    main()
