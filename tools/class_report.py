"""클래스 분포와 클래스별 성능 리포트 (조언자 질문 Q1~Q3 답변용).

    NIDS_LEVEL=34 python tools/class_report.py

- split별 행 수와 클래스별 분포 (train / val / test)
- 클래스 크기와 성능의 관계: 모델별 precision / recall / F1, 예측 비율 / 실제 비율
- 한 번도 (거의) 맞히지 못하는 클래스가 있는지

출력: results/<데이터셋>/class_report.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

import config
from src.utils import load_dataset

d, meta = load_dataset()
classes = meta["classes"]
n = len(classes)
counts = pd.DataFrame({s: np.bincount(d[f"y_{s}"], minlength=n) for s in ("train", "val", "test")},
                      index=classes)
share = counts / counts.sum()
L = [f"# 클래스 분포와 클래스별 성능 ({config.DATASET_LABEL})\n",
     "## 1. split별 행 수\n", "| split | 행 수 | 비율 |", "|---|---|---|"]
tot = counts.to_numpy().sum()
L += [f"| {s} | {counts[s].sum():,} | {counts[s].sum() / tot:.1%} |" for s in counts]
L += ["", f"원본 정리 후(중복·모순 제거) 행 수와 샘플링 상한은 meta.json 참고. 클래스 상한: 정상 "
          f"{config.MAX_PER_CLASS.get('Benign', config.DEFAULT_MAX_PER_CLASS):,}, 그 외 "
          f"{config.DEFAULT_MAX_PER_CLASS:,}\n",
      "## 2. 클래스별 분포\n",
      f"가장 많은 클래스와 가장 적은 클래스의 차이(train): {counts['train'].max() / counts['train'].min():.0f}배. "
      "층화 분할이라 세 split의 클래스 비율은 같다.\n",
      "| 클래스 | train | val | test | 비율 | 원본 정리 후 |", "|---|---|---|---|---|---|"]
clean = meta["class_counts_clean"]
L += [f"| {c} | {counts.loc[c, 'train']:,} | {counts.loc[c, 'val']:,} | {counts.loc[c, 'test']:,} | "
      f"{share.loc[c, 'train']:.2%} | {clean[c]:,} |" for c in classes]

y = d["y_test"]
L += ["", "## 3. 클래스별 성능 (test)\n"]
rows = {}
for m in ("rf", "mlp", "cnn"):
    f = config.RESULTS_DIR / f"preds_{m}.npz"
    if not f.exists():
        continue
    p = np.load(f)["y_pred"]
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=range(n), zero_division=0)
    pred_share = np.bincount(p, minlength=n) / len(p)
    rows[m] = pd.DataFrame({"precision": pr, "recall": rc, "f1": f1,
                            "pred_to_true": pred_share / np.maximum(share["test"].to_numpy(), 1e-12)},
                           index=classes)
    rho = spearmanr(counts["train"], f1).statistic
    L += [f"### {m.upper()}\n",
          f"- Macro-F1 {f1.mean():.4f} / Weighted-F1 {f1_score(y, p, average='weighted'):.4f} / "
          f"Balanced accuracy {balanced_accuracy_score(y, p):.4f} / 정확도 {(p == y).mean():.4f}",
          f"- 한 번도 예측하지 않은 클래스: {[c for c, s in zip(classes, pred_share) if s == 0] or '없음'}",
          f"- recall 0.2 미만 클래스 {int((rc < 0.2).sum())}개: "
          f"{', '.join(f'{c} {r:.2f}' for c, r in zip(classes, rc) if r < 0.2) or '없음'}",
          f"- 학습 데이터 크기와 F1의 순위 상관(Spearman): {rho:.2f}", ""]

if "rf" in rows:
    r = rows["rf"].join(counts["train"]).sort_values("train")
    L += ["### RF 클래스별 상세 (train 행 수 오름차순)\n",
          "'예측/실제'는 그 클래스로 예측한 비율 / 실제 비율. 1보다 크면 과하게, 작으면 덜 예측한다.\n",
          "| 클래스 | train | precision | recall | F1 | 예측/실제 |", "|---|---|---|---|---|---|"]
    L += [f"| {c} | {v['train']:,} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | "
          f"{v['pred_to_true']:.2f} |" for c, v in r.iterrows()]
out = config.RESULTS_DIR / "class_report.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
