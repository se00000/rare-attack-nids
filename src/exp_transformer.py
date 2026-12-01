"""Transformer 실험: 모델을 키우면 희귀 공격 탐지가 좋아지나 (CICIoT2023, 같은 test 세트)

    NIDS_LEVEL=34 python -m src.exp_transformer                  # FT-Transformer, 가중 CE
    NIDS_LEVEL=34 python -m src.exp_transformer --features all   # FE 피처까지

모델: FT-Transformer (src/models.py). 테이블 데이터용 Transformer 의 대표 기준 모델로,
피처마다 토큰을 만들고 self-attention 으로 피처 사이의 관계를 학습한다.
학습 조건은 불균형 실험의 MLP(M1)와 같다: 빈도 역수 제곱근 가중 Cross-Entropy, 검증 Macro-F1 조기 종료.
판정 기준 조정('+ val bias')도 같은 방식(검증 세트로 정하고 test 에 적용).

비교 대상은 results/ciciot2023_<L>/imbalance_experiment/metrics.csv 의 RF(R1)와 MLP(M1) 결과
(같은 train / val / test 분할)를 그대로 읽어 온다.

출력: results/ciciot2023_<L>/transformer_experiment[_fe]/  (summary.md, metrics.csv, per_class.csv,
      history.json, figures/*.png),  models/ciciot2023_<L>/ft[_fe].pt
"""
import argparse
import copy
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src import plot_style as ps
from src.exp_fe import build, restore_raw
from src.exp_imbalance import COLS, RARE_SHARE, FocalLoss, metrics
from src.exp_improve import fast_macro_f1, tune_bias
from src.models import build_model, predict_proba
from src.utils import get_device, load_dataset, save_json, set_seed

plt = ps.plt


def fit_ft(Xtr, ytr, Xva, yva, n, args, seed):
    set_seed(seed)
    device = get_device()
    counts = np.bincount(ytr, minlength=n)
    w = np.sqrt(counts.sum() / (n * np.maximum(counts, 1)))
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    crit = FocalLoss(w) if args.loss == "focal" else nn.CrossEntropyLoss(weight=w)
    model = build_model("ft", Xtr.shape[1], n).to(device)
    print(f"  FT-Transformer 파라미터 {sum(p.numel() for p in model.parameters()):,}개, 장치 {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda",
                        drop_last=True)
    amp = device.type == "cuda"
    hist = {"train_loss": [], "val_macro_f1": [], "sec": []}
    best, state, wait = -1.0, None, 0
    t_all = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t, total = time.time(), 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = crit(model(xb).float(), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        f = fast_macro_f1(yva, predict_proba(model, Xva).argmax(1), n)
        sched.step(f)
        hist["train_loss"].append(total / (len(loader) * args.batch_size))
        hist["val_macro_f1"].append(f)
        hist["sec"].append(time.time() - t)
        mark = ""
        if f > best:
            best, state, wait, mark = f, copy.deepcopy(model.state_dict()), 0, " *"
        else:
            wait += 1
        print(f"  epoch {ep:2d}  loss {hist['train_loss'][-1]:.4f}  val Macro-F1 {f:.4f}  "
              f"lr {opt.param_groups[0]['lr']:.1e}  ({time.time() - t:.0f}s){mark}", flush=True)
        if wait >= args.patience:
            print(f"  조기 종료 (최고 val Macro-F1 {best:.4f})")
            break
    model.load_state_dict(state)
    return model, hist, time.time() - t_all


def fig_compare(df, out):
    show = [("rare_f1", "Rare F1"), ("rare_recall", "Rare recall"), ("rare_alarm", "Rare alarm rate"),
            ("rare_pr_auc", "Rare PR-AUC"), ("macro_f1", "Macro-F1"), ("fpr", "False positive rate")]
    rows = list(df.index)
    fig, axes = plt.subplots(1, len(show), figsize=(3.0 * len(show), 0.42 * len(rows) + 1.8), sharey=True)
    colors = [ps.MUTED if r.startswith(("RF", "MLP")) else ps.SERIES[0] for r in rows]
    y = np.arange(len(rows))
    for ax, (c, title) in zip(axes, show):
        v = df[c].to_numpy()
        ax.barh(y, v, 0.65, color=colors)
        for yi, vi in zip(y, v):
            ax.text(vi, yi, f" {vi:.1%}" if c in ("fpr", "rare_alarm") else f" {vi:.3f}",
                    va="center", fontsize=8, color=ps.INK)
        ax.set_xlim(0, v.max() * 1.35)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xticks([])
    axes[0].set_yticks(y, rows, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(f"{config.DATASET_LABEL}: does a Transformer catch rare attacks better? (blue = FT-Transformer)")
    fig.savefig(out / "ft_01_compare.png")
    plt.close(fig)


def fig_per_class(pc_rf, pc_ft, classes, out):
    d = (pc_ft - pc_rf).loc[classes]
    order = d.sort_values().index
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(order) + 1.5))
    yy = np.arange(len(order))
    ax.barh(yy, d.loc[order], 0.7, color=[ps.SERIES[2] if v >= 0 else ps.CRITICAL for v in d.loc[order]])
    ax.axvline(0, color=ps.INK, lw=0.8)
    ax.set_yticks(yy, order, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 difference (FT-Transformer − RF), test set")
    ax.set_title("Per-class F1: where the Transformer wins / loses vs RF")
    fig.savefig(out / "ft_02_per_class_delta.png")
    plt.close(fig)


def fig_history(hist, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(hist["val_macro_f1"]) + 1), hist["val_macro_f1"], color=ps.SERIES[0], marker="o", ms=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation Macro-F1")
    ax.set_title("FT-Transformer training")
    fig.savefig(out / "ft_03_history.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["base", "all"], default="base")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--subsample", type=int, default=0, help="train을 이만큼만 (빠른 동작 확인용)")
    args = ap.parse_args()
    if config.DATASET != "ciciot2023" or config.TAG:
        raise SystemExit("기본 CICIoT2023 데이터(NIDS_TAG 없이)에서 실행하세요.")

    sfx = "_fe" if args.features == "all" else ""
    out = config.RESULTS_DIR / f"transformer_experiment{sfx}"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    set_seed()
    ps.apply()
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
    rare_names = [classes[c] for c in np.where(rare)[0]]
    print(f"피처 {Xtr.shape[1]}개, train {len(ytr):,} / val {len(yva):,} / test {len(yte):,}")

    rows, pcs, hists = [], [], []
    label = "FT-Transformer" + (", focal" if args.loss == "focal" else ", weighted CE")
    for seed in [config.SEED + i for i in range(args.seeds)]:
        print(f"\n[{label}] seed {seed}")
        model, hist, sec = fit_ft(Xtr, ytr, Xva, yva, n, args, seed)
        hists.append(hist)
        pva, pte = predict_proba(model, Xva), predict_proba(model, Xte)
        b, _ = tune_bias(np.log(np.maximum(pva, 1e-9)), yva, n)
        for tuned, pred in ((False, pte.argmax(1)), (True, (np.log(np.maximum(pte, 1e-9)) + b).argmax(1))):
            m, f1, rec, alarm = metrics(yte, pte, pred, rare)
            name = label + (" + val bias" if tuned else "")
            rows.append({"model": "FT", "row": name, "seed": seed, "train_sec": sec,
                         "epochs": len(hist["val_macro_f1"]), **m})
            pcs.extend({"row": name, "seed": seed, "class": c, "f1": f1[i], "recall": rec[i],
                        "alarm": alarm[i]} for i, c in enumerate(classes))
            print(f"  {name:<40} 희귀 F1 {m['rare_f1']:.3f}  Recall {m['rare_recall']:.3f}  경보율 "
                  f"{m['rare_alarm']:.3f}  PR-AUC {m['rare_pr_auc']:.3f}  Macro-F1 {m['macro_f1']:.4f}  "
                  f"탐지율 {m['detection']:.3f}  FPR {m['fpr']:.2%}  ({sec:.0f}s)", flush=True)
        if seed == config.SEED and not args.subsample:
            torch.save(model.state_dict(), config.MODELS_DIR / f"ft{sfx}.pt")
        del model
        torch.cuda.empty_cache()

    df, pc = pd.DataFrame(rows), pd.DataFrame(pcs)
    df.to_csv(out / "metrics.csv", index=False)
    pc.to_csv(out / "per_class.csv", index=False)
    save_json(out / "history.json", hists)
    fig_history(hists[0], out / "figures")

    # ---------------- 비교 (불균형 실험의 RF / MLP) ----------------
    ref_dir = config.RESULTS_DIR / f"imbalance_experiment{sfx}"
    want = {"R1 RF, class weight": "RF, class weight",
            "R1 RF, class weight + val bias": "RF, class weight + val bias",
            "M1 MLP, weighted CE": "MLP, weighted CE", "M1 MLP, weighted CE + val bias": "MLP, weighted CE + val bias"}
    table = df.groupby("row", sort=False).mean(numeric_only=True)
    ref_pc = None
    if (ref_dir / "metrics.csv").exists():
        ref = pd.read_csv(ref_dir / "metrics.csv")
        ref = ref[ref["row"].isin(want)].groupby("row", sort=False).mean(numeric_only=True)
        ref.index = ref.index.map(want)
        table = pd.concat([ref, table])
        ref_pc = pd.read_csv(ref_dir / "per_class.csv")
        ref_pc = ref_pc[ref_pc["row"].isin(want)].assign(row=lambda x: x["row"].map(want))
        allpc = pd.concat([ref_pc, pc])
    else:
        print(f"  ! {ref_dir} 결과가 없어 RF/MLP 비교는 생략합니다.")
        allpc = pc
    fig_compare(table, out / "figures")
    m = allpc.groupby(["row", "class"])[["f1", "alarm"]].mean()
    ft_row = label + " + val bias"
    rf_row = "RF, class weight + val bias"
    if ref_pc is not None:
        fig_per_class(m.loc[rf_row]["f1"], m.loc[ft_row]["f1"], classes, out / "figures")

    L = [f"# Transformer 실험 ({config.DATASET_LABEL}, 피처: {args.features}, {Xtr.shape[1]}개)\n",
         f"같은 test 세트 {len(yte):,}행. FT-Transformer(d=192, 3층, 8헤드) 시드 {args.seeds}개, "
         f"lr {args.lr}, batch {args.batch_size}, 최대 {args.epochs} epoch (검증 Macro-F1 조기 종료). "
         f"학습 {df['train_sec'].mean():.0f}초, {df['epochs'].mean():.0f} epoch.  ",
         "RF/MLP 행은 불균형 실험(같은 분할)의 결과를 그대로 가져왔다. RF는 시드 3개 평균.\n",
         "## 모델 비교\n", "| 모델 | " + " | ".join(h for _, h in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for name, r in table.iterrows():
        L.append(f"| {name} | " + " | ".join(f"{r[c]:.2%}" if c == "fpr" else f"{r[c]:.3f}" for c, _ in COLS) + " |")
    if ref_pc is not None:
        L += ["", f"## 희귀 공격 클래스별 F1 / 경보율 ({rf_row} vs {ft_row})\n",
              "| 클래스 | test 건수 | RF F1 | FT F1 | RF 경보율 | FT 경보율 |", "|---|---|---|---|---|---|"]
        for c in rare_names:
            a, b = m.loc[(rf_row, c)], m.loc[(ft_row, c)]
            L.append(f"| {c} | {int((yte == classes.index(c)).sum())} | {a['f1']:.3f} | {b['f1']:.3f} | "
                     f"{a['alarm']:.1%} | {b['alarm']:.1%} |")
        dd = (m.loc[ft_row]["f1"] - m.loc[rf_row]["f1"]).loc[classes].sort_values()
        L += ["", "## 전체 클래스 F1 차이 (FT − RF, 둘 다 + val bias)\n", "| 클래스 | RF F1 | FT F1 | 차이 |",
              "|---|---|---|---|"]
        L += [f"| {c} | {m.loc[(rf_row, c), 'f1']:.3f} | {m.loc[(ft_row, c), 'f1']:.3f} | {v:+.3f} |"
              for c, v in dd.items()]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"저장 완료: {out}")


if __name__ == "__main__":
    main()
