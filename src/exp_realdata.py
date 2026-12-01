"""진짜 데이터 vs 가짜(SMOTE) 데이터: 같은 오탐률에서 희귀 공격 탐지가 오르나 (CICIoT2023)

    NIDS_LEVEL=34 python -m src.exp_realdata

희귀 공격 7종(train 비중 1% 미만)의 학습 데이터만 바꾸고, 나머지 클래스와 val / test 는 그대로 둔다.
희귀 클래스 행이 어느 CSV 파일에서 왔는지(sources.npz)로 '진짜 데이터 양'을 조절한다.

  진짜 1/3  : 희귀 클래스는 30개 파일 중 앞 10개에서 온 행만
  진짜 2/3  : 앞 20개 파일
  진짜 전체 : 30개 파일 전부 (기본 데이터)
  1/3 + SMOTE : '진짜 1/3'에서 희귀 클래스를 SMOTE 로 '진짜 전체'와 같은 개수까지 합성
               → 진짜 전체와 행 수는 같고, 늘어난 부분만 가짜

모델은 RF(가중치 없음, 같은 오탐률에서 가장 강했던 설정), 시드 3개.
비교는 src/exp_operating.py 와 같다: 경보 점수 = 1 - P(정상), 임계값은 검증 세트 정상 트래픽의
오탐률이 1% / 5% / 10%가 되도록 정해 test 에 적용. 차이는 '진짜 1/3' 대비, 같은 시드끼리.

출력: results/ciciot2023_<L>/realdata_experiment/  (summary.md, metrics.csv, per_class.csv, figures/)
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import config
from src import plot_style as ps
from src.exp_imbalance import RARE_SHARE, smote
from src.utils import load_dataset, set_seed

OUT = config.RESULTS_DIR / "realdata_experiment"
FIG = OUT / "figures"
plt = ps.plt
BUDGETS = [0.01, 0.05, 0.10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    set_seed()
    ps.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    d, meta = load_dataset()
    src = np.load(config.PROCESSED_DIR / "sources.npz")["src_train"]
    classes, n = meta["classes"], len(meta["classes"])
    n_files = len(meta["source_files"])
    Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
    share = np.bincount(ytr, minlength=n) / len(ytr)
    rare = [c for c in range(1, n) if share[c] < RARE_SHARE]
    rare_names = [classes[c] for c in rare]
    is_rare_tr = np.isin(ytr, rare)
    is_rare, is_ben = np.isin(yte, rare), yte == 0
    full_counts = {c: int((ytr == c).sum()) for c in rare}

    def keep_files(k):
        return ~is_rare_tr | (src < k)

    third = n_files // 3
    conds = {f"진짜 1/3 ({third}개 파일)": keep_files(third),
             f"진짜 2/3 ({2 * third}개 파일)": keep_files(2 * third),
             f"진짜 전체 ({n_files}개 파일)": np.ones(len(ytr), bool),
             "1/3 + SMOTE (전체 개수까지 합성)": keep_files(third)}
    names = list(conds)
    base, smote_name = names[0], names[3]
    counts = {name: {c: int((ytr[m] == c).sum()) for c in rare} for name, m in conds.items()}
    counts[smote_name] = dict(full_counts)
    for name in names:
        print(f"{name}: 희귀 학습 행 {sum(counts[name].values()):,}  "
              + ", ".join(f"{classes[c]} {counts[name][c]}" for c in rare))

    rows, per_class, alarms = [], [], {}
    for seed in [config.SEED + i for i in range(args.seeds)]:
        print(f"\n[시드 {seed}]")
        for name in names:
            X, y = Xtr[conds[name]], ytr[conds[name]]
            if name == smote_name:
                for c in rare:
                    X, y = smote(X, y, [c], full_counts[c], seed)
            t = time.time()
            rf = RandomForestClassifier(n_estimators=config.RF_TREES, min_samples_leaf=2, n_jobs=-1,
                                        random_state=seed).fit(X, y)
            pva, pte = rf.predict_proba(Xva), rf.predict_proba(Xte)
            del rf
            s_va, s_te = 1 - pva[:, 0], 1 - pte[:, 0]
            auc = roc_auc_score(np.r_[np.zeros(is_ben.sum()), np.ones(is_rare.sum())],
                                np.r_[s_te[is_ben], s_te[is_rare]])
            for b in BUDGETS:
                al = s_te > np.quantile(s_va[yva == 0], 1 - b)
                alarms.setdefault((name, b), []).append(al)
                rows.append({"condition": name, "seed": seed, "budget": b, "n_rare_train": int(np.isin(y, rare).sum()),
                             "fpr": al[is_ben].mean(), "rare_alarm": al[is_rare].mean(), "rare_auc": auc})
                per_class += [{"condition": name, "seed": seed, "budget": b, "class": classes[c],
                               "alarm": al[yte == c].mean()} for c in rare]
            r = rows[-3]
            print(f"  {name:<28} 학습 {time.time() - t:.0f}초  희귀 ROC-AUC {auc:.4f}  "
                  f"오탐 1% 희귀 경보율 {r['rare_alarm']:.1%}  (5%: {rows[-2]['rare_alarm']:.1%}, "
                  f"10%: {rows[-1]['rare_alarm']:.1%})", flush=True)
    df, pc = pd.DataFrame(rows), pd.DataFrame(per_class)
    df.to_csv(OUT / "metrics.csv", index=False)
    pc.to_csv(OUT / "per_class.csv", index=False)

    rng = np.random.default_rng(config.SEED)
    ridx = np.where(is_rare)[0]
    boots = rng.integers(len(ridx), size=(args.boot, len(ridx)))
    ci = []
    for name in names[1:]:
        for b in BUDGETS:
            per_seed = [a[ridx].mean() - r[ridx].mean() for a, r in zip(alarms[(name, b)], alarms[(base, b)])]
            a, r = np.mean(alarms[(name, b)], 0)[ridx], np.mean(alarms[(base, b)], 0)[ridx]
            diffs = a[boots].mean(1) - r[boots].mean(1)
            ci.append({"condition": name, "budget": b, "diff": np.mean(per_seed), "per_seed": per_seed,
                       "lo": np.quantile(diffs, 0.025), "hi": np.quantile(diffs, 0.975)})
    ci = pd.DataFrame(ci)

    # ---------------- 그래프 ----------------
    labels = {names[0]: f"Real 1/3 ({third} files)", names[1]: f"Real 2/3 ({2 * third} files)",
              names[2]: f"Real, all ({n_files} files)", names[3]: "Real 1/3 + SMOTE to full size"}
    colors = {names[0]: ps.MUTED, names[1]: "#8FB3E3", names[2]: ps.SERIES[0], names[3]: ps.SERIES[1]}
    g = df.groupby(["condition", "budget"], sort=False)["rare_alarm"]
    mean, std = g.mean(), g.std()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(BUDGETS))
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        xs = x + (i - (len(names) - 1) / 2) * w
        v = [mean[(name, b)] * 100 for b in BUDGETS]
        ax.bar(xs, v, w, yerr=[std[(name, b)] * 100 for b in BUDGETS], color=colors[name],
               label=labels[name], error_kw={"ecolor": ps.INK, "capsize": 3, "lw": 1})
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 1.5, f"{vi:.1f}", ha="center", fontsize=8, color=ps.INK)
    ax.set_xticks(x, [f"FPR budget {b:.0%}" for b in BUDGETS])
    ax.set_ylabel("Rare-attack alarm rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"Real vs synthetic training data for rare attacks (RF, {args.seeds} seeds, same test set)")
    fig.savefig(FIG / "rd_01_real_vs_smote.png")
    plt.close(fig)

    # ---------------- summary.md ----------------
    auc = df[df["budget"] == BUDGETS[0]].groupby("condition", sort=False)["rare_auc"]
    L = [f"# 진짜 데이터 vs SMOTE ({config.DATASET_LABEL}, test {len(yte):,}행, RF 가중치 없음, 시드 {args.seeds}개)\n",
         f"희귀 공격 {len(rare)}종의 학습 데이터만 바꿨다 (나머지 클래스, val, test 는 같음): {', '.join(rare_names)}  ",
         "임계값은 검증 세트 정상 트래픽의 오탐률이 1 / 5 / 10%가 되도록 정했다. 값은 시드 평균 ± 표준편차.\n",
         "## 조건별 희귀 공격 학습 행 수\n", "| 조건 | 희귀 학습 행 (7종 합) | 그중 진짜 |", "|---|---|---|"]
    for name in names:
        real = sum(counts[names[0]].values()) if name == smote_name else sum(counts[name].values())
        L.append(f"| {name} | {sum(counts[name].values()):,} | {real:,} |")
    L += ["", "## 같은 오탐률에서의 희귀 공격 탐지율\n",
          "| 조건 | 오탐 1% | 오탐 5% | 오탐 10% | 희귀 vs 정상 ROC-AUC |", "|---|---|---|---|---|"]
    for name in names:
        cells = [f"{mean[(name, b)]:.1%} ± {std[(name, b)]:.1%}" for b in BUDGETS]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {auc.get_group(name).mean():.4f} |")
    fp = df.groupby("budget")["fpr"].agg(["min", "max"])
    L += ["", "test 실제 오탐률 범위: " + ", ".join(f"{b:.0%} → {fp.loc[b, 'min']:.2%}~{fp.loc[b, 'max']:.2%}"
                                         for b in BUDGETS),
          "", f"## '{base}' 대비 차이 (같은 시드끼리, 95% CI = test 부트스트랩 {args.boot}회)\n",
          "| 조건 | 오탐 예산 | 평균 차이 | 시드별 | 95% CI |", "|---|---|---|---|---|"]
    L += [f"| {r['condition']} | {r['budget']:.0%} | {r['diff']:+.1%} | "
          f"{', '.join(f'{x:+.1%}' for x in r['per_seed'])} | [{r['lo']:+.1%}, {r['hi']:+.1%}] |"
          for _, r in ci.iterrows()]
    m = pc[pc["budget"] == 0.05].groupby(["class", "condition"])["alarm"].mean().unstack()[names].loc[rare_names]
    L += ["", "## 희귀 공격 클래스별 탐지율 (오탐 5%, 시드 평균)\n", "| 클래스 | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names)]
    L += [f"| {c} | " + " | ".join(f"{m.loc[c, k]:.1%}" for k in names) + " |" for c in rare_names]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(open(OUT / "summary.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
