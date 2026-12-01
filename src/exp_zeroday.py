"""제로데이 실험: 학습 때 한 번도 본 적 없는 공격도 잡을 수 있을까?

    python -m src.exp_zeroday                # RF + MLP (GPU 약 3~5분)
    python -m src.exp_zeroday --skip-mlp     # RF만

공격 유형 6개를 하나씩 '처음 보는 공격'으로 정하고 (leave-one-attack-out)
  1. 그 공격을 train/val에서 완전히 빼고 RF, MLP를 학습한다.
  2. 원래 test 세트(빠진 공격 포함)로 평가한다.
  3. 빠진 공격 플로우를 '공격'으로 경보했는지(탐지율)를 본다.
     다른 공격 유형으로 잘못 분류해도 경보는 울리므로 탐지로 센다.

비교 대상
  - RF (학습함)     : 모든 공격으로 학습한 기본 RF (results/preds_rf.npz 재사용)
  - RF / MLP (처음 봄): 그 공격을 빼고 학습
  - Autoencoder     : 원래 정상만 학습하므로 모든 공격이 '처음 보는 공격'이다 (results/preds_ae.npz 재사용)
  - RF + AE 하이브리드: 둘 중 하나라도 공격이라고 하면 경보 (아는 공격은 RF, 모르는 공격은 AE가 보완)

임계값 실험: 하이브리드는 AE의 오탐이 더해져 오탐률이 오른다. AE 임계값(검증 '정상' 오차의
백분위수)을 바꿔 가며 '처음 보는 공격 탐지율'과 '오탐률'이 어떻게 맞바뀌는지 본다.
임계값은 검증 세트로만 정하고, 탐지율과 오탐률은 test 세트로 잰다.

출력: results/zeroday_experiment/  (summary.md, metrics.csv, threshold_sweep.csv, figures/*.png)
      models/zeroday/rf_without_<공격>.joblib  (데모의 '제로데이 대결' 탭에서 사용)
"""
import argparse

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

import config
from src import plot_style as ps
from src.inference import zeroday_rf_path
from src.models import AutoEncoder, predict_proba, reconstruction_error
from src.train_nn import fit_classifier
from src.utils import load_dataset, set_seed

AE_PERCENTILES = [95, 98, 99, 99.5, 99.8, 99.9, 99.95, 99.99]

OUT = config.RESULTS_DIR / "zeroday_experiment"
FIG = OUT / "figures"
SETTINGS = ["RF (trained on it)", "RF (never seen)", "MLP (never seen)", "Autoencoder",
            "RF + AE hybrid"]
SETTING_KO = {"RF (trained on it)": "RF (학습함)", "RF (never seen)": "RF (처음 봄)",
              "MLP (never seen)": "MLP (처음 봄)", "Autoencoder": "Autoencoder",
              "RF + AE hybrid": "RF + AE 하이브리드"}
SETTING_COLORS = dict(zip(SETTINGS, [ps.MUTED] + ps.SERIES[:4]))
plt = ps.plt


def load_baseline(name, y_test, key):
    f = config.RESULTS_DIR / f"preds_{name}.npz"
    if not f.exists():
        raise SystemExit(f"기본 모델 결과({f.name})가 없습니다. 기본 모델을 먼저 학습하세요.")
    b = np.load(f)
    if len(b["y_true"]) != len(y_test) or not np.array_equal(b["y_true"], y_test):
        raise SystemExit(f"{f.name} 이 현재 데이터와 맞지 않습니다. `python run_all.py` 로 "
                         f"기본 모델을 다시 학습하세요.")
    return b[key]


def alert_scores(alert, y_test, unseen, benign=0):
    """alert: 플로우별 경보 여부(0/1). 처음 보는 공격 / 아는 공격 탐지율과 오탐률."""
    known = (y_test != benign) & (y_test != unseen)
    return {"detect_unseen": float(alert[y_test == unseen].mean()),
            "detect_known": float(alert[known].mean()),
            "fpr": float(alert[y_test == benign].mean())}


def threshold_sweep(rf_alerts, ae_test_err, ae_val_benign_err, y_test, classes, benign=0):
    """AE 임계값 백분위수별 하이브리드 성능. percentile=None 행은 AE 없이 RF만 쓴 경우."""
    rows = []
    for p in [None] + AE_PERCENTILES:
        thr = np.inf if p is None else float(np.percentile(ae_val_benign_err, p))
        ae_alert = (ae_test_err > thr).astype(int)
        for a, rf_alert in rf_alerts.items():
            r = alert_scores(rf_alert | ae_alert, y_test, classes.index(a), benign)
            rows.append({"percentile": p, "threshold": thr, "unseen_attack": a, **r})
    return pd.DataFrame(rows)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  zeroday_experiment/figures/{name}")


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
def fig_detection(results, attacks, settings):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(attacks))
    w = 0.8 / len(settings)
    for k, s in enumerate(settings):
        vals = [results[(a, s)]["detect_unseen"] for a in attacks]
        bars = ax.bar(x + (k - (len(settings) - 1) / 2) * w, vals, w, color=SETTING_COLORS[s],
                      label=s, edgecolor=ps.SURFACE)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center",
                    fontsize=7, color=ps.INK_2)
    ax.set_xticks(x, attacks)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Detection rate of the attack")
    ax.set_title("Zero-day test: can the model detect an attack type it never saw in training?")
    ax.legend(loc="lower center", ncol=len(settings), bbox_to_anchor=(0.5, -0.22))
    save(fig, "zd_01_detection_unseen.png")


def fig_where_unseen_went(where, attacks, classes):
    """RF(처음 봄)가 처음 보는 공격을 무엇으로 분류했나: 정상(놓침) vs 다른 공격(경보는 울림)."""
    fig, ax = plt.subplots(figsize=(8.5, 4))
    y = np.arange(len(attacks))
    left = np.zeros(len(attacks))
    colors = {c: col for c, col in zip(classes[1:], ps.SERIES)}
    colors[classes[0]] = ps.CRITICAL
    for c in classes:
        vals = np.array([where[a].get(c, 0.0) for a in attacks])
        if not vals.any():
            continue
        label = f"{c} (missed)" if c == classes[0] else c
        ax.barh(y, vals, 0.6, left=left, color=colors[c], label=label, edgecolor=ps.SURFACE)
        for yi, l, v in zip(y, left, vals):
            if v >= 0.08:
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white")
        left += vals
    ax.set_yticks(y, attacks)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of the never-seen attack's test flows")
    ax.set_title("Random Forest (never seen): what did it call the new attack?")
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.38))
    save(fig, "zd_02_rf_where_unseen_went.png")


def sweep_curves(sweep):
    """백분위수별: 오탐률(공격 6회 평균), 처음 보는 공격 탐지율(공격별 + 6종 평균)."""
    key = sweep["percentile"].fillna(np.inf)
    g = sweep.assign(key=key)
    fpr = g.groupby("key")["fpr"].mean()
    det = g.pivot(index="key", columns="unseen_attack", values="detect_unseen")
    det["Average (6 attacks)"] = det.mean(axis=1)
    return fpr, det


def fig_tradeoff(sweep, highlight=("DoS", "DDoS", "PortScan")):
    fpr, det = sweep_curves(sweep)
    order = fpr.sort_values().index          # RF만(inf) -> 높은 백분위 -> 낮은 백분위
    x = fpr[order].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k, a in enumerate(highlight):
        ax.plot(x, det.loc[order, a], marker="o", ms=4, lw=1.4, color=ps.SERIES[k + 1], label=a)
    avg = det.loc[order, "Average (6 attacks)"].to_numpy()
    ax.plot(x, avg, marker="o", ms=6, lw=2.6, color=ps.SERIES[0], label="Average (6 attacks)")
    for xi, yi, p in zip(x, avg, order):
        if np.isinf(p):      # 왼쪽 끝 점들은 서로 붙어 있어서 RF만 왼쪽에 따로 표시
            ax.annotate("RF only", (xi, yi), textcoords="offset points", xytext=(-8, 0),
                        ha="right", va="center", fontsize=8, color=ps.INK_2)
        elif p <= 99.9:
            ax.annotate(f"p{p:g}", (xi, yi), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=8, color=ps.INK_2)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 6.5)
    ticks = [0.2, 0.5, 1, 2, 5]
    ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-0.05, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("False positive rate on benign test flows (log scale)")
    ax.set_ylabel("Detection rate of the never-seen attack")
    ax.set_title("RF + AE hybrid: AE threshold trades false alarms for zero-day detection")
    ax.legend(loc="upper left")
    save(fig, "zd_03_threshold_tradeoff.png")


# ---------------------------------------------------------------------------
def write_summary(results, attacks, settings, where, n_test, sweep):
    L = ["# 제로데이 실험 결과\n",
         "공격 유형 6개를 하나씩 **train/val에서 완전히 빼고** 학습한 뒤, 원래 test 세트로 평가했다 "
         "(leave-one-attack-out).",
         "탐지율 = 빠진 공격의 test 플로우 중 '공격'으로 경보한 비율. 다른 공격 유형으로 분류해도 "
         "경보는 울리므로 탐지로 센다.",
         "Autoencoder는 원래 정상 트래픽만 학습하므로 모든 공격이 처음 보는 공격이다. "
         "하이브리드는 RF(처음 봄)와 AE 중 하나라도 공격이라고 하면 경보한다.\n",
         "## 1. 처음 보는 공격 탐지율\n",
         "| 처음 보는 공격 | test 건수 | " + " | ".join(SETTING_KO[s] for s in settings) + " |",
         "|---|---|" + "---|" * len(settings)]
    for a in attacks:
        vals = " | ".join(f"{results[(a, s)]['detect_unseen']:.1%}" for s in settings)
        L.append(f"| {a} | {n_test[a]:,} | {vals} |")
    L += ["", "## 2. 오탐률 (정상을 공격으로 경보한 비율)\n",
          "| 처음 보는 공격 | " + " | ".join(SETTING_KO[s] for s in settings) + " |",
          "|---|" + "---|" * len(settings)]
    for a in attacks:
        L.append(f"| {a} | " + " | ".join(f"{results[(a, s)]['fpr']:.2%}" for s in settings) + " |")
    L += ["", "## 3. 아는 공격(나머지 5종) 탐지율\n",
          "| 처음 보는 공격 | " + " | ".join(SETTING_KO[s] for s in settings) + " |",
          "|---|" + "---|" * len(settings)]
    for a in attacks:
        L.append(f"| {a} | " + " | ".join(f"{results[(a, s)]['detect_known']:.1%}"
                                          for s in settings) + " |")
    L += ["", "## 4. RF(처음 봄)는 처음 보는 공격을 무엇으로 분류했나\n",
          "| 처음 보는 공격 | 분류 결과 (비율) |", "|---|---|"]
    for a in attacks:
        top = sorted(where[a].items(), key=lambda kv: -kv[1])[:3]
        L.append(f"| {a} | " + ", ".join(f"{c} {v:.0%}" for c, v in top) + " |")
    fpr, det = sweep_curves(sweep)
    L += ["", "## 5. 하이브리드: AE 임계값에 따른 탐지율과 오탐률\n",
          "AE 임계값 = 검증 세트 '정상' 재구성 오차의 백분위수 (기본 99). "
          "'RF만'은 AE 없이 RF(처음 봄)만 쓴 경우. 오탐률은 공격 6회 실험의 평균.\n",
          "| AE 임계값 | 오탐률 | " + " | ".join(attacks) + " | 6종 평균 |",
          "|---|---|" + "---|" * (len(attacks) + 1)]
    for p in fpr.sort_values().index:
        name = "RF만" if np.isinf(p) else f"{p:g} 백분위"
        vals = " | ".join(f"{det.loc[p, a]:.1%}" for a in attacks + ["Average (6 attacks)"])
        L.append(f"| {name} | {fpr[p]:.2%} | {vals} |")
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
    zeroday_rf_path("x").parent.mkdir(parents=True, exist_ok=True)

    d, meta = load_dataset()
    classes, benign = meta["classes"], meta["benign_index"]
    y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
    attacks = [c for i, c in enumerate(classes) if i != benign]
    settings = [s for s in SETTINGS if not (args.skip_mlp and s.startswith("MLP"))]

    rf_seen = (load_baseline("rf", y_test, "y_pred") != benign).astype(int)
    ae_alert = load_baseline("ae", y_test, "y_pred_bin").astype(int)
    ae_test_err = load_baseline("ae", y_test, "score")
    ck = torch.load(config.MODELS_DIR / "ae.pt", map_location="cpu", weights_only=False)
    ae = AutoEncoder(ck["n_features"])
    ae.load_state_dict(ck["state_dict"])
    ae_val_benign_err = reconstruction_error(ae, d["X_val"][y_val == benign])

    results, where, n_test, rf_alerts = {}, {}, {}, {}
    for k, a in enumerate(attacks, 1):
        unseen = classes.index(a)
        keep = [i for i in range(len(classes)) if i != unseen]     # 남은 클래스 (benign은 0 그대로)
        remap = np.full(len(classes), -1)
        remap[keep] = np.arange(len(keep))
        tr, va = y_train != unseen, y_val != unseen
        n_test[a] = int((y_test == unseen).sum())
        print(f"\n[{k}/{len(attacks)}] 처음 보는 공격 = {a}  "
              f"(train에서 {(~tr).sum():,}개 제거, test {n_test[a]:,}개)")

        # RF는 원래 라벨 그대로 학습 (빠진 클래스는 rf.classes_에 없을 뿐) -> 데모에서 그대로 쓸 수 있다
        rf = RandomForestClassifier(
            n_estimators=args.trees, class_weight="balanced_subsample", min_samples_leaf=2,
            n_jobs=-1, random_state=config.SEED).fit(d["X_train"][tr], y_train[tr])
        joblib.dump(rf, zeroday_rf_path(a), compress=3)
        rf_pred = rf.predict(d["X_test"])
        rf_alert = (rf_pred != benign).astype(int)
        rf_alerts[a] = rf_alert
        m = y_test == unseen
        where[a] = {classes[c]: float(v) for c, v in
                    pd.Series(rf_pred[m]).value_counts(normalize=True).items()}

        alerts = {"RF (trained on it)": rf_seen, "RF (never seen)": rf_alert,
                  "Autoencoder": ae_alert, "RF + AE hybrid": rf_alert | ae_alert}
        if not args.skip_mlp:
            model, _, _ = fit_classifier("mlp", d["X_train"][tr], remap[y_train[tr]],
                                         d["X_val"][va], remap[y_val[va]], len(keep),
                                         epochs=args.epochs)
            mlp_pred = np.array(keep)[predict_proba(model, d["X_test"]).argmax(1)]
            alerts["MLP (never seen)"] = (mlp_pred != benign).astype(int)

        for s in settings:
            results[(a, s)] = alert_scores(alerts[s], y_test, unseen, benign)
        print("  " + "  ".join(f"{s}: {results[(a, s)]['detect_unseen']:.1%}" for s in settings))

    print("\n결과 (처음 보는 공격 탐지율 / 오탐률)")
    rows = [{"unseen_attack": a, "setting": s, "n_test": n_test[a], **results[(a, s)]}
            for a in attacks for s in settings]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    print(df.pivot(index="unseen_attack", columns="setting", values="detect_unseen")[settings]
          .to_string(float_format=lambda v: f"{v:.1%}"))
    print(df.pivot(index="unseen_attack", columns="setting", values="fpr")[settings]
          .to_string(float_format=lambda v: f"{v:.2%}"))

    print("\n하이브리드 AE 임계값 실험 (오탐률 / 처음 보는 공격 탐지율)")
    sweep = threshold_sweep(rf_alerts, ae_test_err, ae_val_benign_err, y_test, classes, benign)
    sweep.to_csv(OUT / "threshold_sweep.csv", index=False)
    fpr, det = sweep_curves(sweep)
    print(det.assign(fpr=fpr).sort_values("fpr")
          .to_string(float_format=lambda v: f"{v:.1%}" if v < 1 else f"{v:g}"))

    print("\n그래프 생성:")
    fig_detection(results, attacks, settings)
    fig_where_unseen_went(where, attacks, classes)
    fig_tradeoff(sweep)
    write_summary(results, attacks, settings, where, n_test, sweep)
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    main()
