# Transformer 실험 (CICIoT2023 (34 classes), 피처: base, 37개)

같은 test 세트 90,577행. FT-Transformer(d=192, 3층, 8헤드) 시드 3개, lr 0.0002, batch 1024, 최대 40 epoch (검증 Macro-F1 조기 종료). 학습 725초, 35 epoch.  
RF/MLP 행은 불균형 실험(같은 분할)의 결과를 그대로 가져왔다. RF는 시드 3개 평균.

## 모델 비교

| 모델 | 희귀 F1 | 희귀 Recall | 희귀 경보율 | 희귀 PR-AUC | Macro-F1 | 공격 탐지율 | 오탐률 |
|---|---|---|---|---|---|---|---|
| RF, class weight | 0.223 | 0.185 | 0.760 | 0.192 | 0.647 | 0.946 | 13.79% |
| RF, class weight + val bias | 0.233 | 0.187 | 0.761 | 0.192 | 0.649 | 0.946 | 14.27% |
| MLP, weighted CE | 0.190 | 0.187 | 0.775 | 0.176 | 0.613 | 0.942 | 14.47% |
| MLP, weighted CE + val bias | 0.196 | 0.180 | 0.629 | 0.176 | 0.620 | 0.916 | 8.35% |
| FT-Transformer, weighted CE | 0.201 | 0.224 | 0.836 | 0.197 | 0.641 | 0.954 | 17.21% |
| FT-Transformer, weighted CE + val bias | 0.223 | 0.193 | 0.712 | 0.197 | 0.647 | 0.929 | 9.47% |

## 희귀 공격 클래스별 F1 / 경보율 (RF, class weight + val bias vs FT-Transformer, weighted CE + val bias)

| 클래스 | test 건수 | RF F1 | FT F1 | RF 경보율 | FT 경보율 |
|---|---|---|---|---|---|
| BACKDOOR_MALWARE | 231 | 0.158 | 0.172 | 74.5% | 72.2% |
| BROWSERHIJACKING | 407 | 0.445 | 0.413 | 72.6% | 66.7% |
| COMMANDINJECTION | 379 | 0.366 | 0.356 | 76.9% | 74.9% |
| RECON-PINGSWEEP | 163 | 0.208 | 0.201 | 67.3% | 58.9% |
| SQLINJECTION | 383 | 0.130 | 0.110 | 82.2% | 72.8% |
| UPLOADING_ATTACK | 89 | 0.152 | 0.125 | 79.4% | 79.0% |
| XSS | 271 | 0.175 | 0.180 | 76.9% | 74.3% |

## 전체 클래스 F1 차이 (FT − RF, 둘 다 + val bias)

| 클래스 | RF F1 | FT F1 | 차이 |
|---|---|---|---|
| DDOS-TCP_FLOOD | 0.643 | 0.608 | -0.035 |
| BROWSERHIJACKING | 0.445 | 0.413 | -0.032 |
| MITM-ARPSPOOFING | 0.705 | 0.676 | -0.029 |
| UPLOADING_ATTACK | 0.152 | 0.125 | -0.027 |
| DNS_SPOOFING | 0.733 | 0.706 | -0.027 |
| RECON-PORTSCAN | 0.373 | 0.348 | -0.026 |
| SQLINJECTION | 0.130 | 0.110 | -0.020 |
| DOS-UDP_FLOOD | 0.729 | 0.715 | -0.015 |
| DDOS-SYN_FLOOD | 0.460 | 0.450 | -0.010 |
| COMMANDINJECTION | 0.366 | 0.356 | -0.010 |
| RECON-PINGSWEEP | 0.208 | 0.201 | -0.007 |
| Benign | 0.806 | 0.800 | -0.005 |
| DDOS-UDP_FLOOD | 0.765 | 0.762 | -0.003 |
| MIRAI-GREETH_FLOOD | 0.993 | 0.990 | -0.003 |
| DOS-SYN_FLOOD | 0.541 | 0.538 | -0.002 |
| DDOS-ACK_FRAGMENTATION | 0.988 | 0.986 | -0.002 |
| MIRAI-GREIP_FLOOD | 0.993 | 0.992 | -0.001 |
| DDOS-PSHACK_FLOOD | 0.998 | 0.998 | -0.001 |
| DDOS-RSTFINFLOOD | 0.999 | 0.999 | +0.000 |
| DDOS-ICMP_FLOOD | 0.999 | 0.999 | +0.000 |
| MIRAI-UDPPLAIN | 0.996 | 0.996 | +0.000 |
| DDOS-HTTP_FLOOD | 0.850 | 0.852 | +0.002 |
| DDOS-UDP_FRAGMENTATION | 0.990 | 0.992 | +0.002 |
| DDOS-ICMP_FRAGMENTATION | 0.987 | 0.989 | +0.003 |
| DOS-HTTP_FLOOD | 0.899 | 0.903 | +0.004 |
| XSS | 0.175 | 0.180 | +0.005 |
| DDOS-SLOWLORIS | 0.946 | 0.960 | +0.014 |
| BACKDOOR_MALWARE | 0.158 | 0.172 | +0.015 |
| DOS-TCP_FLOOD | 0.670 | 0.687 | +0.017 |
| VULNERABILITYSCAN | 0.442 | 0.460 | +0.017 |
| RECON-OSSCAN | 0.259 | 0.277 | +0.018 |
| DDOS-SYNONYMOUSIP_FLOOD | 0.545 | 0.564 | +0.019 |
| DICTIONARYBRUTEFORCE | 0.470 | 0.495 | +0.025 |
| RECON-HOSTDISCOVERY | 0.659 | 0.690 | +0.031 |
