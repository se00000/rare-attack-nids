# 계층형 분류 실험 결과 (CICIoT2023 34클래스, Random Forest)

1단계에서 8개 범주(정상 + 공격 7범주)를 맞히고, 2단계에서 범주 전용 RF가 세부 공격을 맞힌다. '계층형(정답 범주)'는 1단계 대신 정답 범주를 넣은 상한이다.

## 전체 성능

| 방식 | 34클래스 Macro-F1 | 정확도 | 범주 Macro-F1 | 오탐률 |
|---|---|---|---|---|
| 평면 | 0.6478 | 0.7630 | 0.7379 | 13.69% |
| 계층형 | 0.6383 | 0.7571 | 0.7446 | 14.69% |
| 계층형(정답 범주) | 0.7929 | 0.8946 | 1.0000 | 0.00% |

1단계 범주 분류 정확도: 0.8297

## 범주별 세부 공격 평균 F1

| 범주 | 클래스 수 | 평면 | 계층형 | 계층형(정답 범주) |
|---|---|---|---|---|
| Benign | 1 | 0.808 | 0.813 | 1.000 |
| BruteForce | 1 | 0.461 | 0.481 | 1.000 |
| DDoS | 12 | 0.846 | 0.820 | 0.934 |
| DoS | 4 | 0.714 | 0.728 | 0.997 |
| Mirai | 3 | 0.994 | 0.994 | 0.996 |
| Recon | 5 | 0.388 | 0.391 | 0.507 |
| Spoofing | 2 | 0.721 | 0.725 | 0.807 |
| Web | 6 | 0.231 | 0.212 | 0.438 |

## 클래스별 F1

| 클래스 | 범주 | 평면 | 계층형 | 계층형(정답 범주) |
|---|---|---|---|---|
| Benign | Benign | 0.808 | 0.813 | 1.000 |
| BACKDOOR_MALWARE | Web | 0.139 | 0.138 | 0.316 |
| BROWSERHIJACKING | Web | 0.429 | 0.415 | 0.672 |
| COMMANDINJECTION | Web | 0.380 | 0.343 | 0.454 |
| DDOS-ACK_FRAGMENTATION | DDoS | 0.990 | 0.990 | 0.991 |
| DDOS-HTTP_FLOOD | DDoS | 0.850 | 0.851 | 0.986 |
| DDOS-ICMP_FLOOD | DDoS | 0.999 | 0.999 | 0.999 |
| DDOS-ICMP_FRAGMENTATION | DDoS | 0.989 | 0.986 | 0.990 |
| DDOS-PSHACK_FLOOD | DDoS | 0.998 | 0.997 | 0.998 |
| DDOS-RSTFINFLOOD | DDoS | 0.999 | 0.999 | 0.999 |
| DDOS-SLOWLORIS | DDoS | 0.934 | 0.932 | 0.955 |
| DDOS-SYNONYMOUSIP_FLOOD | DDoS | 0.571 | 0.568 | 0.680 |
| DDOS-SYN_FLOOD | DDoS | 0.420 | 0.398 | 0.621 |
| DDOS-TCP_FLOOD | DDoS | 0.642 | 0.502 | 0.998 |
| DDOS-UDP_FLOOD | DDoS | 0.766 | 0.625 | 0.998 |
| DDOS-UDP_FRAGMENTATION | DDoS | 0.989 | 0.990 | 0.991 |
| DICTIONARYBRUTEFORCE | BruteForce | 0.461 | 0.481 | 1.000 |
| DNS_SPOOFING | Spoofing | 0.736 | 0.738 | 0.811 |
| DOS-HTTP_FLOOD | DoS | 0.898 | 0.904 | 0.995 |
| DOS-SYN_FLOOD | DoS | 0.559 | 0.567 | 0.996 |
| DOS-TCP_FLOOD | DoS | 0.670 | 0.702 | 0.998 |
| DOS-UDP_FLOOD | DoS | 0.730 | 0.738 | 0.999 |
| MIRAI-GREETH_FLOOD | Mirai | 0.993 | 0.993 | 0.994 |
| MIRAI-GREIP_FLOOD | Mirai | 0.993 | 0.993 | 0.995 |
| MIRAI-UDPPLAIN | Mirai | 0.996 | 0.996 | 0.998 |
| MITM-ARPSPOOFING | Spoofing | 0.706 | 0.712 | 0.804 |
| RECON-HOSTDISCOVERY | Recon | 0.659 | 0.657 | 0.755 |
| RECON-OSSCAN | Recon | 0.250 | 0.259 | 0.493 |
| RECON-PINGSWEEP | Recon | 0.216 | 0.214 | 0.254 |
| RECON-PORTSCAN | Recon | 0.372 | 0.379 | 0.416 |
| SQLINJECTION | Web | 0.115 | 0.110 | 0.683 |
| UPLOADING_ATTACK | Web | 0.171 | 0.118 | 0.181 |
| VULNERABILITYSCAN | Recon | 0.446 | 0.448 | 0.618 |
| XSS | Web | 0.152 | 0.145 | 0.320 |
