# 클래스 분포와 클래스별 성능 (CICIoT2023 (34 classes))

## 1. split별 행 수

| split | 행 수 | 비율 |
|---|---|---|
| train | 422,689 | 70.0% |
| val | 90,577 | 15.0% |
| test | 90,577 | 15.0% |

원본 정리 후(중복·모순 제거) 행 수와 샘플링 상한은 meta.json 참고. 클래스 상한: 정상 100,000, 그 외 20,000

## 2. 클래스별 분포

가장 많은 클래스와 가장 적은 클래스의 차이(train): 169배. 층화 분할이라 세 split의 클래스 비율은 같다.

| 클래스 | train | val | test | 비율 | 원본 정리 후 |
|---|---|---|---|---|---|
| Benign | 70,000 | 15,000 | 15,000 | 16.56% | 299,079 |
| BACKDOOR_MALWARE | 1,076 | 231 | 231 | 0.25% | 1,538 |
| BROWSERHIJACKING | 1,897 | 407 | 407 | 0.45% | 2,711 |
| COMMANDINJECTION | 1,768 | 379 | 379 | 0.42% | 2,526 |
| DDOS-ACK_FRAGMENTATION | 14,000 | 3,000 | 3,000 | 3.31% | 59,932 |
| DDOS-HTTP_FLOOD | 9,567 | 2,050 | 2,050 | 2.26% | 13,667 |
| DDOS-ICMP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 41,538 |
| DDOS-ICMP_FRAGMENTATION | 14,000 | 3,000 | 3,000 | 3.31% | 59,962 |
| DDOS-PSHACK_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 46,414 |
| DDOS-RSTFINFLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 42,702 |
| DDOS-SLOWLORIS | 7,803 | 1,672 | 1,672 | 1.85% | 11,147 |
| DDOS-SYNONYMOUSIP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 33,420 |
| DDOS-SYN_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 36,041 |
| DDOS-TCP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 33,863 |
| DDOS-UDP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 39,225 |
| DDOS-UDP_FRAGMENTATION | 14,000 | 3,000 | 3,000 | 3.31% | 59,940 |
| DICTIONARYBRUTEFORCE | 4,351 | 932 | 932 | 1.03% | 6,215 |
| DNS_SPOOFING | 14,000 | 3,000 | 3,000 | 3.31% | 58,542 |
| DOS-HTTP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 33,877 |
| DOS-SYN_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 39,807 |
| DOS-TCP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 36,272 |
| DOS-UDP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 44,717 |
| MIRAI-GREETH_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 59,573 |
| MIRAI-GREIP_FLOOD | 14,000 | 3,000 | 3,000 | 3.31% | 59,701 |
| MIRAI-UDPPLAIN | 14,000 | 3,000 | 3,000 | 3.31% | 59,163 |
| MITM-ARPSPOOFING | 14,000 | 3,000 | 3,000 | 3.31% | 55,158 |
| RECON-HOSTDISCOVERY | 14,000 | 3,000 | 3,000 | 3.31% | 59,256 |
| RECON-OSSCAN | 14,000 | 3,000 | 3,000 | 3.31% | 45,438 |
| RECON-PINGSWEEP | 758 | 163 | 163 | 0.18% | 1,084 |
| RECON-PORTSCAN | 14,000 | 3,000 | 3,000 | 3.31% | 38,034 |
| SQLINJECTION | 1,789 | 383 | 383 | 0.42% | 2,555 |
| UPLOADING_ATTACK | 415 | 89 | 89 | 0.10% | 593 |
| VULNERABILITYSCAN | 14,000 | 3,000 | 3,000 | 3.31% | 59,788 |
| XSS | 1,265 | 271 | 271 | 0.30% | 1,807 |

## 3. 클래스별 성능 (test)

### RF

- Macro-F1 0.6478 / Weighted-F1 0.7558 / Balanced accuracy 0.6394 / 정확도 0.7630
- 한 번도 예측하지 않은 클래스: 없음
- recall 0.2 미만 클래스 6개: BACKDOOR_MALWARE 0.11, RECON-OSSCAN 0.20, RECON-PINGSWEEP 0.15, SQLINJECTION 0.08, UPLOADING_ATTACK 0.12, XSS 0.14
- 학습 데이터 크기와 F1의 순위 상관(Spearman): 0.59

### MLP

- Macro-F1 0.6132 / Weighted-F1 0.7234 / Balanced accuracy 0.6165 / 정확도 0.7362
- 한 번도 예측하지 않은 클래스: 없음
- recall 0.2 미만 클래스 6개: BACKDOOR_MALWARE 0.07, RECON-OSSCAN 0.11, RECON-PINGSWEEP 0.17, SQLINJECTION 0.05, UPLOADING_ATTACK 0.19, XSS 0.20
- 학습 데이터 크기와 F1의 순위 상관(Spearman): 0.58

### CNN

- Macro-F1 0.6314 / Weighted-F1 0.7420 / Balanced accuracy 0.6303 / 정확도 0.7516
- 한 번도 예측하지 않은 클래스: 없음
- recall 0.2 미만 클래스 6개: BACKDOOR_MALWARE 0.10, RECON-OSSCAN 0.16, RECON-PINGSWEEP 0.16, SQLINJECTION 0.06, UPLOADING_ATTACK 0.11, XSS 0.19
- 학습 데이터 크기와 F1의 순위 상관(Spearman): 0.61

### RF 클래스별 상세 (train 행 수 오름차순)

'예측/실제'는 그 클래스로 예측한 비율 / 실제 비율. 1보다 크면 과하게, 작으면 덜 예측한다.

| 클래스 | train | precision | recall | F1 | 예측/실제 |
|---|---|---|---|---|---|
| UPLOADING_ATTACK | 415.0 | 0.275 | 0.124 | 0.171 | 0.45 |
| RECON-PINGSWEEP | 758.0 | 0.362 | 0.153 | 0.216 | 0.42 |
| BACKDOOR_MALWARE | 1,076.0 | 0.183 | 0.113 | 0.139 | 0.61 |
| XSS | 1,265.0 | 0.160 | 0.144 | 0.152 | 0.90 |
| COMMANDINJECTION | 1,768.0 | 0.430 | 0.340 | 0.380 | 0.79 |
| SQLINJECTION | 1,789.0 | 0.236 | 0.076 | 0.115 | 0.32 |
| BROWSERHIJACKING | 1,897.0 | 0.523 | 0.364 | 0.429 | 0.70 |
| DICTIONARYBRUTEFORCE | 4,351.0 | 0.528 | 0.409 | 0.461 | 0.77 |
| DDOS-SLOWLORIS | 7,803.0 | 0.886 | 0.988 | 0.934 | 1.12 |
| DDOS-HTTP_FLOOD | 9,567.0 | 0.880 | 0.821 | 0.850 | 0.93 |
| DDOS-RSTFINFLOOD | 14,000.0 | 1.000 | 0.998 | 0.999 | 1.00 |
| DDOS-PSHACK_FLOOD | 14,000.0 | 1.000 | 0.997 | 0.998 | 1.00 |
| DDOS-SYN_FLOOD | 14,000.0 | 0.473 | 0.378 | 0.420 | 0.80 |
| DDOS-ICMP_FLOOD | 14,000.0 | 1.000 | 0.999 | 0.999 | 1.00 |
| DDOS-ICMP_FRAGMENTATION | 14,000.0 | 0.991 | 0.987 | 0.989 | 1.00 |
| DDOS-SYNONYMOUSIP_FLOOD | 14,000.0 | 0.513 | 0.645 | 0.571 | 1.26 |
| MIRAI-GREIP_FLOOD | 14,000.0 | 0.994 | 0.993 | 0.993 | 1.00 |
| DDOS-UDP_FRAGMENTATION | 14,000.0 | 0.993 | 0.986 | 0.989 | 0.99 |
| DDOS-TCP_FLOOD | 14,000.0 | 0.673 | 0.613 | 0.642 | 0.91 |
| DDOS-UDP_FLOOD | 14,000.0 | 0.721 | 0.816 | 0.766 | 1.13 |
| DOS-TCP_FLOOD | 14,000.0 | 0.645 | 0.698 | 0.670 | 1.08 |
| DNS_SPOOFING | 14,000.0 | 0.767 | 0.707 | 0.736 | 0.92 |
| DOS-HTTP_FLOOD | 14,000.0 | 0.884 | 0.913 | 0.898 | 1.03 |
| DOS-SYN_FLOOD | 14,000.0 | 0.579 | 0.540 | 0.559 | 0.93 |
| RECON-OSSCAN | 14,000.0 | 0.345 | 0.197 | 0.250 | 0.57 |
| MIRAI-GREETH_FLOOD | 14,000.0 | 0.995 | 0.991 | 0.993 | 1.00 |
| DOS-UDP_FLOOD | 14,000.0 | 0.786 | 0.682 | 0.730 | 0.87 |
| MIRAI-UDPPLAIN | 14,000.0 | 0.998 | 0.995 | 0.996 | 1.00 |
| MITM-ARPSPOOFING | 14,000.0 | 0.741 | 0.674 | 0.706 | 0.91 |
| RECON-HOSTDISCOVERY | 14,000.0 | 0.616 | 0.709 | 0.659 | 1.15 |
| RECON-PORTSCAN | 14,000.0 | 0.445 | 0.319 | 0.372 | 0.72 |
| DDOS-ACK_FRAGMENTATION | 14,000.0 | 0.995 | 0.986 | 0.990 | 0.99 |
| VULNERABILITYSCAN | 14,000.0 | 0.387 | 0.526 | 0.446 | 1.36 |
| Benign | 70,000.0 | 0.759 | 0.863 | 0.808 | 1.14 |
