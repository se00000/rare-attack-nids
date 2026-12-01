# 실험 결과 요약

테스트 세트: 57,681 플로우, 피처 68개, 클래스 7개

| Model | Accuracy | Macro-F1 | Binary-F1 | Detection | FPR | ROC-AUC | PR-AUC | ms / 1k flows | Train (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.9973 | 0.9773 | 0.9964 | 0.9964 | 0.20% | 0.9999 | 0.9999 | 1.9 | 11 |
| MLP | 0.9950 | 0.9662 | 0.9933 | 0.9930 | 0.35% | 0.9998 | 0.9996 | 0.2 | 23 |
| 1D-CNN | 0.9947 | 0.9604 | 0.9929 | 0.9950 | 0.49% | 0.9999 | 0.9997 | 2.3 | 55 |
| Autoencoder | - | - | 0.6773 | 0.5215 | 0.99% | 0.9689 | 0.9443 | 0.3 | 57 |

## Random Forest 클래스별 리포트

```
              precision    recall  f1-score   support

      Benign     0.9981    0.9980    0.9980     37500
         Bot     0.8435    0.9238    0.8818       210
  BruteForce     0.9985    0.9956    0.9971      1373
        DDoS     0.9992    0.9989    0.9991      9000
         DoS     0.9963    0.9967    0.9965      9000
    PortScan     0.9963    0.9819    0.9891       277
   WebAttack     0.9936    0.9657    0.9795       321

    accuracy                         0.9973     57681
   macro avg     0.9751    0.9801    0.9773     57681
weighted avg     0.9974    0.9973    0.9974     57681

```

## MLP 클래스별 리포트

```
              precision    recall  f1-score   support

      Benign     0.9962    0.9965    0.9964     37500
         Bot     0.8810    0.8810    0.8810       210
  BruteForce     0.9940    0.9731    0.9834      1373
        DDoS     0.9989    0.9990    0.9989      9000
         DoS     0.9919    0.9932    0.9926      9000
    PortScan     0.9542    0.9783    0.9661       277
   WebAttack     0.9497    0.9408    0.9452       321

    accuracy                         0.9950     57681
   macro avg     0.9666    0.9660    0.9662     57681
weighted avg     0.9950    0.9950    0.9950     57681

```

## 1D-CNN 클래스별 리포트

```
              precision    recall  f1-score   support

      Benign     0.9973    0.9951    0.9962     37500
         Bot     0.8894    0.8810    0.8852       210
  BruteForce     0.9783    0.9862    0.9822      1373
        DDoS     0.9991    0.9987    0.9989      9000
         DoS     0.9911    0.9953    0.9932      9000
    PortScan     0.9644    0.9783    0.9713       277
   WebAttack     0.8492    0.9470    0.8954       321

    accuracy                         0.9947     57681
   macro avg     0.9527    0.9688    0.9604     57681
weighted avg     0.9948    0.9947    0.9947     57681

```

## Autoencoder 공격 유형별 탐지율

- Bot: 0.48%
- BruteForce: 0.07%
- DDoS: 37.98%
- DoS: 78.29%
- PortScan: 20.94%
- WebAttack: 0.00%
