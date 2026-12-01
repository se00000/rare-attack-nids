"""모든 모델 결과를 모아 비교표와 발표용 그래프를 만든다.

    python -m src.evaluate

출력
  results/metrics_summary.csv     모델 비교표
  results/summary.md              비교표 + 클래스별 리포트 (슬라이드에 옮겨 쓰기 좋음)
  results/figures/*.png           발표용 그래프
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)

import config
from src import plot_style as ps
from src.utils import binary_summary, load_json

plt = ps.plt


def load_preds():
    out = {}
    for name in ps.MODEL_ORDER:
        p = config.RESULTS_DIR / f"preds_{name}.npz"
        if p.exists():
            out[name] = dict(np.load(p))
    return out


def metrics_table(preds) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        yt, yp, score = p["y_true_bin"], p["y_pred_bin"], p["score"]
        row = {"model": ps.MODEL_LABELS[name]}
        if "y_pred" in p:
            row["accuracy"] = accuracy_score(p["y_true"], p["y_pred"])
            row["macro_f1"] = f1_score(p["y_true"], p["y_pred"], average="macro")
        else:
            row["accuracy"] = row["macro_f1"] = np.nan    # AE는 공격 '유형'을 분류하지 않음
        row.update(binary_summary(yt, yp))
        row["roc_auc"] = roc_auc_score(yt, score)
        row["pr_auc"] = average_precision_score(yt, score)
        row["infer_ms_per_1k"] = float(p["infer_ms_per_1k"])
        row["train_sec"] = float(p["train_sec"])
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    headers = ["Model", "Accuracy", "Macro-F1", "Binary-F1", "Detection", "FPR",
               "ROC-AUC", "PR-AUC", "ms / 1k flows", "Train (s)"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        def f(v, pct=False):
            if pd.isna(v):
                return "-"
            return f"{v:.2%}" if pct else f"{v:.4f}"
        lines.append("| " + " | ".join([
            r["model"], f(r["accuracy"]), f(r["macro_f1"]), f(r["binary_f1"]),
            f(r["detection_rate"]), f(r["fpr"], pct=True), f(r["roc_auc"]), f(r["pr_auc"]),
            f"{r['infer_ms_per_1k']:.1f}", f"{r['train_sec']:.0f}"]) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
def fig_class_distribution(meta):
    classes = meta["classes"]
    clean = [meta["class_counts_clean"][c] for c in classes]
    used = [meta["class_counts_used"][c] for c in classes]
    y = np.arange(len(classes))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8, max(4.2, 0.3 * len(classes))))
    ax.barh(y - h / 2, clean, h, color=ps.SERIES[0], label="After cleaning", edgecolor=ps.SURFACE)
    ax.barh(y + h / 2, used, h, color=ps.SERIES[1], label="Used for training (sampled)",
            edgecolor=ps.SURFACE)
    for yi, v in zip(y, used):
        ax.text(v * 1.08, yi + h / 2, f"{v:,}", va="center", fontsize=8, color=ps.INK_2)
    ax.set_xscale("log")
    ax.set_yticks(y, classes)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of flows (log scale)")
    ax.set_title(f"{config.DATASET_LABEL} class distribution: heavily imbalanced")
    ax.legend(loc="lower right")
    ps.save(fig, "01_class_distribution.png")


def fig_model_comparison(df: pd.DataFrame, names, n_classes):
    metrics = [("macro_f1", f"Macro-F1 ({n_classes} classes)"), ("binary_f1", "Binary F1"),
               ("detection_rate", "Detection rate"), ("pr_auc", "PR-AUC")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})

    ax = axes[0]
    vals = df[[m for m, _ in metrics]].to_numpy(dtype=float)
    lo = np.floor((np.nanmin(vals) - 0.01) * 20) / 20
    offsets = np.linspace(-0.24, 0.24, len(names))
    for k, (name, off) in enumerate(zip(names, offsets)):
        for j, (m, _) in enumerate(metrics):
            v = df.iloc[k][m]
            if pd.isna(v):
                continue
            ax.scatter(v, j + off, s=60, marker=ps.MODEL_MARKERS[name], color=ps.MODEL_COLORS[name],
                       edgecolor=ps.SURFACE, linewidth=1.5, zorder=3,
                       label=ps.MODEL_LABELS[name] if j == 0 or (name == "ae" and j == 1) else None)
    ax.set_yticks(range(len(metrics)), [lbl for _, lbl in metrics])
    ax.set_ylim(len(metrics) - 0.5, -0.5)
    ax.set_xlim(lo, 1.005)
    ax.grid(axis="y", visible=False)
    ax.set_title("Detection quality (higher is better)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(names))

    labels = [ps.MODEL_LABELS[n] for n in names]
    colors = [ps.MODEL_COLORS[n] for n in names]
    for ax, col, title, fmt in [
        (axes[1], "fpr", "False positive rate (%)", "{:.2f}%"),
        (axes[2], "infer_ms_per_1k", "Inference time (ms / 1k flows)", "{:.1f}"),
    ]:
        v = df[col].to_numpy(dtype=float) * (100 if col == "fpr" else 1)
        y = np.arange(len(names))
        ax.barh(y, v, 0.6, color=colors, edgecolor=ps.SURFACE)
        for yi, vi in zip(y, v):
            ax.text(vi + v.max() * 0.03, yi, fmt.format(vi), va="center", fontsize=9, color=ps.INK_2)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, v.max() * 1.3 if v.max() > 0 else 1)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title}\n(lower is better)", fontsize=11)
    fig.tight_layout()
    ps.save(fig, "02_model_comparison.png")


def fig_confusion(name, p, classes):
    cm = confusion_matrix(p["y_true"], p["y_pred"], labels=range(len(classes)))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(classes)
    big = n > 10                       # 34클래스는 칸마다 숫자를 쓰면 읽을 수 없어서 색만 표시
    fig, ax = plt.subplots(figsize=(13, 11.5) if big else (6.4, 5.4))
    im = ax.imshow(cmn, cmap=ps.BLUES, vmin=0, vmax=1)
    for i in range(n if not big else 0):
        for j in range(n):
            v = cmn[i, j]
            if cm[i, j] == 0:
                continue
            ax.text(j, i, f"{v:.1%}" if v >= 0.001 else "<0.1%", ha="center", va="center",
                    fontsize=8, color="white" if v > 0.55 else ps.INK)
    ax.set_xticks(range(n), classes, rotation=55 if big else 35, ha="right")
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Confusion matrix: {ps.MODEL_LABELS[name]} (row-normalized)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    ps.save(fig, f"03_confusion_{name}.png")


def fig_per_class_f1(preds, classes):
    sup = [n for n in preds if "y_pred" in preds[n]]
    if not sup:
        return
    y = np.arange(len(classes))
    h = 0.8 / len(sup)
    fig, ax = plt.subplots(figsize=(8, max(4.8, 0.38 * len(classes))))
    for k, n in enumerate(sup):
        f1s = f1_score(preds[n]["y_true"], preds[n]["y_pred"], labels=range(len(classes)),
                       average=None, zero_division=0)
        ax.barh(y + (k - (len(sup) - 1) / 2) * h, f1s, h, color=ps.MODEL_COLORS[n],
                label=ps.MODEL_LABELS[n], edgecolor=ps.SURFACE)
    ax.set_yticks(y, classes)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 score")
    ax.set_title("Per-class F1: minority classes are the hard part")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(sup))
    ps.save(fig, "04_per_class_f1.png")


def fig_learning_curves():
    hist = {n: config.RESULTS_DIR / f"history_{n}.json" for n in ("mlp", "cnn")}
    hist = {n: load_json(p) for n, p in hist.items() if p.exists()}
    if not hist:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for n, h in hist.items():
        ep = np.arange(1, len(h["train_loss"]) + 1)
        kw = dict(color=ps.MODEL_COLORS[n], marker=ps.MODEL_MARKERS[n], markersize=5,
                  label=ps.MODEL_LABELS[n])
        axes[0].plot(ep, h["train_loss"], **kw)
        axes[1].plot(ep, h["val_macro_f1"], **kw)
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    ps.save(fig, "05_learning_curves.png")


def fig_ae(p, classes):
    err = np.log10(p["score"] + 1e-12)
    thr = np.log10(float(p["threshold"]))
    yt = p["y_true_bin"]
    bins = np.linspace(np.percentile(err, 0.5), np.percentile(err, 99.8), 80)
    fig, ax = plt.subplots(figsize=(8, 4))
    for lab, m, c in [("Benign", yt == 0, ps.SERIES[0]), ("Attack", yt == 1, ps.SERIES[1])]:
        ax.hist(err[m], bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=c)
        ax.hist(err[m], bins=bins, density=True, histtype="step", linewidth=1.8, color=c, label=lab)
    ax.axvline(thr, color=ps.INK, linestyle="--", linewidth=1.5)
    ax.text(thr, ax.get_ylim()[1] * 0.95, "threshold  \n(99th pct. of benign)  ", va="top",
            ha="right", fontsize=9, color=ps.INK_2)
    ax.set_xlabel("Reconstruction error (log10)")
    ax.set_ylabel("Density")
    ax.set_title("Autoencoder: attacks are reconstructed poorly")
    ax.legend(loc="upper right")
    ps.save(fig, "06_ae_error_distribution.png")

    path = config.RESULTS_DIR / "ae_per_class_detection.json"
    if path.exists():
        det = load_json(path)
        names = list(det)
        v = np.array([det[n] for n in names]) * 100
        fig, ax = plt.subplots(figsize=(7, 3.8))
        y = np.arange(len(names))
        ax.barh(y, v, 0.6, color=ps.SERIES[0])
        for yi, vi in zip(y, v):
            ax.text(vi + 1.5, yi, f"{vi:.1f}%", va="center", fontsize=9, color=ps.INK_2)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Detection rate (%)")
        ax.set_title("Autoencoder detection by attack type\n(never saw any attack during training)")
        ps.save(fig, "07_ae_detection_by_type.png")


def fig_feature_importance(top=15):
    path = config.RESULTS_DIR / "rf_feature_importance.csv"
    if not path.exists():
        return
    imp = pd.read_csv(path).head(top)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(imp))
    ax.barh(y, imp["importance"], 0.65, color=ps.SERIES[0])
    ax.set_yticks(y, imp["feature"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Gini importance")
    ax.set_title(f"Top {top} features (Random Forest)")
    ps.save(fig, "08_feature_importance.png")


def main():
    ps.apply()
    meta = load_json(config.PROCESSED_DIR / "meta.json")
    classes = meta["classes"]
    preds = load_preds()
    if not preds:
        raise SystemExit("결과가 없습니다. 먼저 학습 스크립트를 실행하세요.")
    names = list(preds)

    df = metrics_table(preds)
    df.to_csv(config.RESULTS_DIR / "metrics_summary.csv", index=False)
    md = to_markdown(df)
    print("\n" + md + "\n")

    print("그래프 생성:")
    fig_class_distribution(meta)
    fig_model_comparison(df, names, len(classes))
    for n in names:
        if "y_pred" in preds[n]:
            fig_confusion(n, preds[n], classes)
    fig_per_class_f1(preds, classes)
    fig_learning_curves()
    if "ae" in preds:
        fig_ae(preds["ae"], classes)
    fig_feature_importance()

    parts = ["# 실험 결과 요약\n", f"테스트 세트: {meta['split_sizes']['test']:,} 플로우, "
             f"피처 {len(meta['features'])}개, 클래스 {len(classes)}개\n", md, ""]
    for n in names:
        if "y_pred" in preds[n]:
            rep = classification_report(preds[n]["y_true"], preds[n]["y_pred"],
                                        target_names=classes, digits=4)
            parts += [f"## {ps.MODEL_LABELS[n]} 클래스별 리포트\n", "```", rep, "```", ""]
    det_path = config.RESULTS_DIR / "ae_per_class_detection.json"
    if det_path.exists():
        parts.append("## Autoencoder 공격 유형별 탐지율\n")
        parts += [f"- {c}: {v:.2%}" for c, v in load_json(det_path).items()]
    (config.RESULTS_DIR / "summary.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n저장 완료: results/metrics_summary.csv, results/summary.md, results/figures/")


if __name__ == "__main__":
    main()
