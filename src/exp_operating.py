"""운영 지점 분석: '오탐을 X%까지 허용하면 희귀 공격을 몇 % 잡나' (CICIoT2023, 같은 test 세트)

    NIDS_LEVEL=34 python -m src.exp_transformer      # 먼저 (models/ciciot2023_<L>/ft.pt 생성)
    NIDS_LEVEL=34 python -m src.exp_operating        # 시드 3개 (FT 시드 43, 44는 없으면 학습해서 저장)

모델마다 판정 규칙(argmax)에 따라 운영 지점(오탐률)이 다 달라서, 지금까지의 표만으로는 어느 모델이 나은지 말할 수 없다.
여기서는 모든 모델을 '같은 오탐률'에 맞춰 놓고 비교한다.

  경보 점수 = 1 - P(정상).  점수가 임계값을 넘으면 경보 (공격 종류는 따로 argmax 로 붙인다)
  임계값    = 검증 세트의 정상 트래픽 중 목표 비율(1% / 5% / 10%)만 경보가 울리도록 정한 값
             → test 에 그대로 적용 (test 의 실제 오탐률도 같이 보고한다)
  희귀 경보율 = 희귀 공격 7종(train 비중 1% 미만) 플로우 중 경보가 울린 비율
  곡선      = test 에서 임계값을 연속으로 바꿀 때의 (오탐률, 경보율), 시드 평균. 위에 있을수록 좋은 모델
  RF 대비 차이 = 같은 시드끼리 짝지어 계산 (시드별 값 + 평균).
               95% 신뢰구간은 시드 평균 경보에 대한 test 부트스트랩 1,000회

모델: RF 가중치 없음(R0), RF 클래스 가중치(R1), MLP 가중 CE(M1), FT-Transformer.
RF / MLP 는 불균형 실험과 같은 설정으로 시드마다 다시 학습한다. FT 는 models/ 에 저장된 모델을 쓰고,
없는 시드는 src/exp_transformer.py 와 같은 설정으로 학습해 ft_s<시드>.pt 로 저장한다.

출력: results/ciciot2023_<L>/operating_point/  (summary.md, metrics.csv, per_class.csv, figures/*.png)
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import config
from src import plot_style as ps
from src.exp_imbalance import RARE_SHARE, fit_mlp
from src.exp_transformer import fit_ft
from src.models import build_model, predict_proba
from src.utils import get_device, load_dataset, set_seed

OUT = config.RESULTS_DIR / "operating_point"
FIG = OUT / "figures"
plt = ps.plt
BUDGETS = [0.01, 0.05, 0.10]
MODELS = ["RF, no weight", "RF, class weight", "MLP, weighted CE", "FT-Transformer"]
REF = "RF, class weight"
FT_ARGS = argparse.Namespace(loss="ce", lr=2e-4, batch_size=1024, epochs=40, patience=8)
GRID = np.linspace(0, 0.4, 401)      # 곡선의 오탐률 축


def ft_probs(Xtr, ytr, Xva, yva, Xte, n, seed):
    path = config.MODELS_DIR / ("ft.pt" if seed == config.SEED else f"ft_s{seed}.pt")
    if path.exists():
        model = build_model("ft", Xtr.shape[1], n).to(get_device())
        model.load_state_dict(torch.load(path, map_location=get_device()))
        print(f"  FT-Transformer 시드 {seed}: 저장된 모델 사용 ({path.name})")
    else:
        print(f"  FT-Transformer 시드 {seed}: 학습 (저장 -> {path.name})", flush=True)
        model, _, sec = fit_ft(Xtr, ytr, Xva, yva, n, FT_ARGS, seed)
        torch.save(model.state_dict(), path)
        print(f"  FT-Transformer 시드 {seed}: 학습 {sec:.0f}초")
    out = predict_proba(model, Xva), predict_proba(model, Xte)
    del model
    torch.cuda.empty_cache()
    return out


def get_probs(name, seed, Xtr, ytr, Xva, yva, Xte, n):
    t = time.time()
    if name.startswith("RF"):
        cw = None if name == "RF, no weight" else "balanced_subsample"
        rf = RandomForestClassifier(n_estimators=config.RF_TREES, class_weight=cw, min_samples_leaf=2,
                                    n_jobs=-1, random_state=seed).fit(Xtr, ytr)
        out = rf.predict_proba(Xva), rf.predict_proba(Xte)
        del rf
    elif name.startswith("MLP"):
        mlp, _ = fit_mlp(Xtr, ytr, Xva, yva, n, "ce", seed, config.EPOCHS, weighted=True)
        out = predict_proba(mlp, Xva), predict_proba(mlp, Xte)
        del mlp
    else:
        return ft_probs(Xtr, ytr, Xva, yva, Xte, n, seed)
    print(f"  {name} 시드 {seed}: 학습 {time.time() - t:.0f}초", flush=True)
    return out


def tpr_at(score_neg, score_pos):
    """GRID 의 각 오탐률에서의 탐지율 (임계값 = 정상 점수의 분위수)."""
    thr = np.quantile(score_neg, 1 - GRID)
    return (score_pos[None, :] > thr[:, None]).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    set_seed()
    ps.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    d, meta = load_dataset()
    classes, n = meta["classes"], len(meta["classes"])
    Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
    share = np.bincount(ytr, minlength=n) / len(ytr)
    rare = [c for c in range(1, n) if share[c] < RARE_SHARE]
    rare_names = [classes[c] for c in rare]
    is_rare, is_atk, is_ben = np.isin(yte, rare), yte != 0, yte == 0
    common_atk = is_atk & ~is_rare
    seeds = [config.SEED + i for i in range(args.seeds)]

    rows, per_class = [], []
    curves = {m: {"rare": [], "common": []} for m in MODELS}
    alarms = {}                                   # (모델, 예산) -> 시드별 경보 배열 리스트
    for seed in seeds:
        print(f"\n[시드 {seed}]")
        for name in MODELS:
            pva, pte = get_probs(name, seed, Xtr, ytr, Xva, yva, Xte, n)
            s_va, s_te = 1 - pva[:, 0], 1 - pte[:, 0]
            am = pte.argmax(1) != 0
            rows.append({"model": name, "seed": seed, "rule": "argmax (기본 판정)", "budget": -1,
                         "fpr": am[is_ben].mean(), "rare_alarm": am[is_rare].mean(),
                         "common_alarm": am[common_atk].mean(), "detection": am[is_atk].mean(),
                         "rare_vs_benign_auc": np.nan})
            curves[name]["rare"].append(tpr_at(s_te[is_ben], s_te[is_rare]))
            curves[name]["common"].append(tpr_at(s_te[is_ben], s_te[common_atk]))
            auc = roc_auc_score(np.r_[np.zeros(is_ben.sum()), np.ones(is_rare.sum())],
                                np.r_[s_te[is_ben], s_te[is_rare]])
            for b in BUDGETS:
                al = s_te > np.quantile(s_va[yva == 0], 1 - b)
                alarms.setdefault((name, b), []).append(al)
                rows.append({"model": name, "seed": seed, "rule": f"검증 오탐 {b:.0%}", "budget": b,
                             "fpr": al[is_ben].mean(), "rare_alarm": al[is_rare].mean(),
                             "common_alarm": al[common_atk].mean(), "detection": al[is_atk].mean(),
                             "rare_vs_benign_auc": auc})
                per_class += [{"model": name, "seed": seed, "budget": b, "class": classes[c],
                               "alarm": al[yte == c].mean()} for c in rare]
            r = rows[-2]
            print(f"    → 오탐 5%: 희귀 경보율 {r['rare_alarm']:.1%}, 희귀 ROC-AUC {auc:.4f}", flush=True)
    df, pc = pd.DataFrame(rows), pd.DataFrame(per_class)
    df.to_csv(OUT / "metrics.csv", index=False)
    pc.to_csv(OUT / "per_class.csv", index=False)

    # ---------------- RF(클래스 가중치) 대비: 시드끼리 짝지은 차이 + 부트스트랩 ----------------
    rng = np.random.default_rng(config.SEED)
    rare_idx = np.where(is_rare)[0]
    boots = rng.integers(len(rare_idx), size=(args.boot, len(rare_idx)))
    ci = []
    for name in MODELS:
        if name == REF:
            continue
        for b in BUDGETS:
            per_seed = [a[rare_idx].mean() - r[rare_idx].mean()
                        for a, r in zip(alarms[(name, b)], alarms[(REF, b)])]
            a = np.mean(alarms[(name, b)], axis=0)[rare_idx]       # 시드 평균 경보 (0~1)
            r = np.mean(alarms[(REF, b)], axis=0)[rare_idx]
            diffs = a[boots].mean(1) - r[boots].mean(1)
            ci.append({"model": name, "budget": b, "diff": np.mean(per_seed), "per_seed": per_seed,
                       "lo": np.quantile(diffs, 0.025), "hi": np.quantile(diffs, 0.975)})
    ci = pd.DataFrame(ci)

    # ---------------- 그래프 ----------------
    colors = dict(zip(MODELS, [ps.MUTED, ps.SERIES[1], ps.SERIES[2], ps.SERIES[0]]))
    agg = df.groupby(["model", "budget"], sort=False)[["fpr", "rare_alarm", "common_alarm"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, k, col, title in ((axes[0], "rare", "rare_alarm", "Rare attacks (7 classes, <1% of training)"),
                              (axes[1], "common", "common_alarm", "Common attacks (26 classes)")):
        for name in MODELS:
            c = np.array(curves[name][k])
            ax.fill_between(GRID * 100, c.min(0), c.max(0), color=colors[name], alpha=0.15, lw=0)
            ax.plot(GRID * 100, c.mean(0), color=colors[name], lw=2, label=name)
            for b in BUDGETS:
                r = agg.loc[(name, b)]
                ax.scatter(r["fpr"] * 100, r[col], color=colors[name], s=30, zorder=3, edgecolor=ps.SURFACE)
        for b in BUDGETS:
            ax.axvline(b * 100, color=ps.GRID, lw=1, ls="--", zorder=0)
        ax.set_xlim(0, 30)
        ax.set_xlabel("False positive rate on benign (%)")
        ax.set_title(title)
    axes[0].set_ylabel("Alarm rate (attack flows not passed as benign)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"{config.DATASET_LABEL}: detection vs false alarms, mean of {len(seeds)} seeds "
                 "(band = seed range, dots = validation thresholds for 1/5/10% FPR)", fontsize=11)
    fig.savefig(FIG / "op_01_curves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    others = [m for m in MODELS if m != REF]
    w = 0.8 / len(others)
    x = np.arange(len(BUDGETS))
    for i, name in enumerate(others):
        sub = ci[ci["model"] == name]
        xs = x + (i - (len(others) - 1) / 2) * w
        ax.bar(xs, sub["diff"] * 100, w, color=colors[name], label=name)
        ax.errorbar(xs, sub["diff"] * 100, yerr=[(sub["diff"] - sub["lo"]) * 100, (sub["hi"] - sub["diff"]) * 100],
                    fmt="none", ecolor=ps.INK, capsize=3, lw=1)
        for xi, ps_ in zip(xs, sub["per_seed"]):
            ax.scatter([xi] * len(ps_), np.array(ps_) * 100, color=ps.INK, s=8, zorder=3)
    ax.axhline(0, color=ps.INK, lw=0.8)
    ax.set_xticks(x, [f"FPR budget {b:.0%}" for b in BUDGETS])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Rare-attack alarm rate vs RF (%p)")
    ax.set_title(f"Same false-alarm budget: gain over RF (class weight), {len(seeds)} seeds\n"
                 "(bar = mean, dots = each seed, whisker = 95% bootstrap CI)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "op_03_gain_vs_rf.png")
    plt.close(fig)

    b0 = 0.05
    m = pc[pc["budget"] == b0].groupby(["class", "model"])["alarm"].mean().unstack()[MODELS].loc[rare_names]
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(rare_names) + 1.6))
    w = 0.8 / len(MODELS)
    yy = np.arange(len(rare_names))
    for i, name in enumerate(MODELS):
        ax.barh(yy + (i - (len(MODELS) - 1) / 2) * w, m[name], w, color=colors[name], label=name)
    ax.set_yticks(yy, rare_names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Alarm rate at {b0:.0%} false positive budget (threshold from validation, mean of seeds)")
    ax.set_title("Rare attacks caught at the same false-alarm budget")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG / "op_02_rare_at_5pct.png")
    plt.close(fig)

    # ---------------- summary.md ----------------
    g = df.groupby(["model", "budget", "rule"], sort=False)
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    L = [f"# 운영 지점 분석 ({config.DATASET_LABEL}, test {len(yte):,}행, 시드 {len(seeds)}개)\n",
         "경보 점수 = 1 − P(정상). 임계값은 **검증 세트** 정상 트래픽의 오탐률이 1% / 5% / 10%가 되도록 정하고 test 에 그대로 적용했다.  ",
         f"희귀 공격 {len(rare)}종 ({is_rare.sum():,}플로우): {', '.join(rare_names)}  ",
         f"흔한 공격 = 나머지 공격 {n - 1 - len(rare)}종 ({common_atk.sum():,}플로우). 값은 시드 평균 ± 표준편차.\n",
         "## 같은 오탐 예산에서의 탐지율\n",
         "| 모델 | 판정 | test 오탐률 | 희귀 공격 경보율 | 흔한 공격 경보율 | 전체 공격 탐지율 |", "|---|---|---|---|---|---|"]
    for (name, _, rule), r in mean.iterrows():
        s = std.loc[(name, _, rule)]
        L.append(f"| {name} | {rule} | {r['fpr']:.2%} | {r['rare_alarm']:.1%} ± {s['rare_alarm']:.1%} | "
                 f"{r['common_alarm']:.1%} | {r['detection']:.1%} |")
    auc = df[df["budget"] == BUDGETS[0]].groupby("model", sort=False)["rare_vs_benign_auc"]
    L += ["", "## 희귀 공격 vs 정상 ROC-AUC (임계값과 무관한 경보 능력)\n", "| 모델 | ROC-AUC | 시드별 |", "|---|---|---|"]
    L += [f"| {k} | {v.mean():.4f} ± {v.std():.4f} | {', '.join(f'{x:.4f}' for x in v)} |" for k, v in auc]
    L += ["", f"## {REF} 대비 희귀 경보율 차이 (같은 시드끼리 비교)\n",
          f"95% CI = 시드 평균 경보에 대한 test 부트스트랩 {args.boot}회.\n",
          "| 모델 | 오탐 예산 | 평균 차이 | 시드별 차이 | 95% CI |", "|---|---|---|---|---|"]
    L += [f"| {r['model']} | {r['budget']:.0%} | {r['diff']:+.1%} | "
          f"{', '.join(f'{x:+.1%}' for x in r['per_seed'])} | [{r['lo']:+.1%}, {r['hi']:+.1%}] |"
          for _, r in ci.iterrows()]
    L += ["", "## 희귀 공격 클래스별 경보율 (오탐 예산 5%, 시드 평균)\n", "| 클래스 | " + " | ".join(MODELS) + " |",
          "|---|" + "---|" * len(MODELS)]
    L += [f"| {c} | " + " | ".join(f"{m.loc[c, k]:.1%}" for k in MODELS) + " |" for c in rare_names]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(open(OUT / "summary.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
