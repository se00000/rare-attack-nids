# 실험 결과 요약

테스트 세트: 90,577 플로우, 피처 37개, 클래스 34개

| Model | Accuracy | Macro-F1 | Binary-F1 | Detection | FPR | ROC-AUC | PR-AUC | ms / 1k flows | Train (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.7630 | 0.6478 | 0.9587 | 0.9457 | 13.69% | 0.9774 | 0.9957 | 7.5 | 15 |
| MLP | 0.7362 | 0.6132 | 0.9558 | 0.9416 | 14.47% | 0.9734 | 0.9949 | 1.0 | 73 |
| 1D-CNN | 0.7516 | 0.6314 | 0.9556 | 0.9412 | 14.43% | 0.9737 | 0.9950 | 1.9 | 103 |
| Autoencoder | - | - | 0.8777 | 0.7834 | 0.92% | 0.9481 | 0.9899 | 0.2 | 26 |

## Random Forest 클래스별 리포트

```
                         precision    recall  f1-score   support

                 Benign     0.7594    0.8631    0.8080     15000
       BACKDOOR_MALWARE     0.1831    0.1126    0.1394       231
       BROWSERHIJACKING     0.5230    0.3636    0.4290       407
       COMMANDINJECTION     0.4300    0.3404    0.3800       379
 DDOS-ACK_FRAGMENTATION     0.9953    0.9857    0.9905      3000
        DDOS-HTTP_FLOOD     0.8798    0.8215    0.8496      2050
        DDOS-ICMP_FLOOD     1.0000    0.9987    0.9993      3000
DDOS-ICMP_FRAGMENTATION     0.9913    0.9867    0.9890      3000
      DDOS-PSHACK_FLOOD     0.9997    0.9967    0.9982      3000
       DDOS-RSTFINFLOOD     1.0000    0.9983    0.9992      3000
         DDOS-SLOWLORIS     0.8858    0.9880    0.9341      1672
DDOS-SYNONYMOUSIP_FLOOD     0.5126    0.6450    0.5712      3000
         DDOS-SYN_FLOOD     0.4727    0.3780    0.4201      3000
         DDOS-TCP_FLOOD     0.6731    0.6130    0.6417      3000
         DDOS-UDP_FLOOD     0.7211    0.8163    0.7658      3000
 DDOS-UDP_FRAGMENTATION     0.9929    0.9857    0.9893      3000
   DICTIONARYBRUTEFORCE     0.5284    0.4088    0.4610       932
           DNS_SPOOFING     0.7666    0.7073    0.7358      3000
         DOS-HTTP_FLOOD     0.8841    0.9130    0.8983      3000
          DOS-SYN_FLOOD     0.5790    0.5400    0.5588      3000
          DOS-TCP_FLOOD     0.6448    0.6977    0.6702      3000
          DOS-UDP_FLOOD     0.7863    0.6820    0.7305      3000
     MIRAI-GREETH_FLOOD     0.9953    0.9907    0.9930      3000
      MIRAI-GREIP_FLOOD     0.9937    0.9927    0.9932      3000
         MIRAI-UDPPLAIN     0.9977    0.9953    0.9965      3000
       MITM-ARPSPOOFING     0.7411    0.6737    0.7058      3000
    RECON-HOSTDISCOVERY     0.6164    0.7087    0.6593      3000
           RECON-OSSCAN     0.3446    0.1967    0.2504      3000
        RECON-PINGSWEEP     0.3623    0.1534    0.2155       163
         RECON-PORTSCAN     0.4447    0.3190    0.3715      3000
           SQLINJECTION     0.2358    0.0757    0.1146       383
       UPLOADING_ATTACK     0.2750    0.1236    0.1705        89
      VULNERABILITYSCAN     0.3867    0.5260    0.4457      3000
                    XSS     0.1605    0.1439    0.1518       271

               accuracy                         0.7630     90577
              macro avg     0.6695    0.6394    0.6478     90577
           weighted avg     0.7554    0.7630    0.7558     90577

```

## MLP 클래스별 리포트

```
                         precision    recall  f1-score   support

                 Benign     0.7440    0.8553    0.7958     15000
       BACKDOOR_MALWARE     0.1584    0.0693    0.0964       231
       BROWSERHIJACKING     0.3139    0.3440    0.3283       407
       COMMANDINJECTION     0.2663    0.2902    0.2778       379
 DDOS-ACK_FRAGMENTATION     0.9960    0.9850    0.9904      3000
        DDOS-HTTP_FLOOD     0.8899    0.7927    0.8385      2050
        DDOS-ICMP_FLOOD     0.9997    0.9983    0.9990      3000
DDOS-ICMP_FRAGMENTATION     0.9920    0.9863    0.9891      3000
      DDOS-PSHACK_FLOOD     0.9997    0.9953    0.9975      3000
       DDOS-RSTFINFLOOD     1.0000    0.9977    0.9988      3000
         DDOS-SLOWLORIS     0.8865    0.9904    0.9356      1672
DDOS-SYNONYMOUSIP_FLOOD     0.4621    0.8273    0.5930      3000
         DDOS-SYN_FLOOD     0.5242    0.2350    0.3245      3000
         DDOS-TCP_FLOOD     0.7259    0.3867    0.5046      3000
         DDOS-UDP_FLOOD     0.6987    0.8393    0.7626      3000
 DDOS-UDP_FRAGMENTATION     0.9906    0.9877    0.9892      3000
   DICTIONARYBRUTEFORCE     0.5080    0.4088    0.4530       932
           DNS_SPOOFING     0.7292    0.6560    0.6906      3000
         DOS-HTTP_FLOOD     0.8702    0.9203    0.8945      3000
          DOS-SYN_FLOOD     0.6180    0.4653    0.5309      3000
          DOS-TCP_FLOOD     0.5822    0.8503    0.6911      3000
          DOS-UDP_FLOOD     0.7964    0.6350    0.7066      3000
     MIRAI-GREETH_FLOOD     0.7388    0.8720    0.7999      3000
      MIRAI-GREIP_FLOOD     0.8473    0.6897    0.7604      3000
         MIRAI-UDPPLAIN     0.9970    0.9957    0.9963      3000
       MITM-ARPSPOOFING     0.6916    0.5800    0.6309      3000
    RECON-HOSTDISCOVERY     0.6009    0.7273    0.6581      3000
           RECON-OSSCAN     0.3449    0.1060    0.1622      3000
        RECON-PINGSWEEP     0.4355    0.1656    0.2400       163
         RECON-PORTSCAN     0.5435    0.3043    0.3902      3000
           SQLINJECTION     0.4038    0.0548    0.0966       383
       UPLOADING_ATTACK     0.1181    0.1910    0.1459        89
      VULNERABILITYSCAN     0.3558    0.5623    0.4358      3000
                    XSS     0.1150    0.1956    0.1448       271

               accuracy                         0.7362     90577
              macro avg     0.6454    0.6165    0.6132     90577
           weighted avg     0.7373    0.7362    0.7234     90577

```

## 1D-CNN 클래스별 리포트

```
                         precision    recall  f1-score   support

                 Benign     0.7427    0.8557    0.7952     15000
       BACKDOOR_MALWARE     0.1691    0.0996    0.1253       231
       BROWSERHIJACKING     0.3175    0.3784    0.3453       407
       COMMANDINJECTION     0.3390    0.3140    0.3260       379
 DDOS-ACK_FRAGMENTATION     0.9929    0.9837    0.9883      3000
        DDOS-HTTP_FLOOD     0.8702    0.8141    0.8412      2050
        DDOS-ICMP_FLOOD     0.9997    0.9987    0.9992      3000
DDOS-ICMP_FRAGMENTATION     0.9847    0.9887    0.9867      3000
      DDOS-PSHACK_FLOOD     0.9990    0.9953    0.9972      3000
       DDOS-RSTFINFLOOD     1.0000    0.9973    0.9987      3000
         DDOS-SLOWLORIS     0.9160    0.9779    0.9459      1672
DDOS-SYNONYMOUSIP_FLOOD     0.4730    0.7977    0.5939      3000
         DDOS-SYN_FLOOD     0.5071    0.2967    0.3743      3000
         DDOS-TCP_FLOOD     0.6808    0.5553    0.6117      3000
         DDOS-UDP_FLOOD     0.6979    0.8577    0.7696      3000
 DDOS-UDP_FRAGMENTATION     0.9863    0.9873    0.9868      3000
   DICTIONARYBRUTEFORCE     0.4850    0.4174    0.4487       932
           DNS_SPOOFING     0.7278    0.6480    0.6856      3000
         DOS-HTTP_FLOOD     0.8715    0.9090    0.8899      3000
          DOS-SYN_FLOOD     0.6243    0.4503    0.5232      3000
          DOS-TCP_FLOOD     0.6246    0.7353    0.6754      3000
          DOS-UDP_FLOOD     0.8129    0.6257    0.7071      3000
     MIRAI-GREETH_FLOOD     0.9787    0.9207    0.9488      3000
      MIRAI-GREIP_FLOOD     0.9282    0.9740    0.9506      3000
         MIRAI-UDPPLAIN     0.9980    0.9950    0.9965      3000
       MITM-ARPSPOOFING     0.6633    0.6120    0.6366      3000
    RECON-HOSTDISCOVERY     0.6233    0.7197    0.6680      3000
           RECON-OSSCAN     0.3798    0.1627    0.2278      3000
        RECON-PINGSWEEP     0.3562    0.1595    0.2203       163
         RECON-PORTSCAN     0.5308    0.3100    0.3914      3000
           SQLINJECTION     0.3333    0.0601    0.1018       383
       UPLOADING_ATTACK     0.1266    0.1124    0.1190        89
      VULNERABILITYSCAN     0.3731    0.5280    0.4373      3000
                    XSS     0.1287    0.1919    0.1541       271

               accuracy                         0.7516     90577
              macro avg     0.6542    0.6303    0.6314     90577
           weighted avg     0.7487    0.7516    0.7420     90577

```

## Autoencoder 공격 유형별 탐지율

- BACKDOOR_MALWARE: 3.90%
- BROWSERHIJACKING: 10.57%
- COMMANDINJECTION: 3.96%
- DDOS-ACK_FRAGMENTATION: 100.00%
- DDOS-HTTP_FLOOD: 100.00%
- DDOS-ICMP_FLOOD: 100.00%
- DDOS-ICMP_FRAGMENTATION: 100.00%
- DDOS-PSHACK_FLOOD: 100.00%
- DDOS-RSTFINFLOOD: 100.00%
- DDOS-SLOWLORIS: 99.94%
- DDOS-SYNONYMOUSIP_FLOOD: 100.00%
- DDOS-SYN_FLOOD: 100.00%
- DDOS-TCP_FLOOD: 100.00%
- DDOS-UDP_FLOOD: 100.00%
- DDOS-UDP_FRAGMENTATION: 100.00%
- DICTIONARYBRUTEFORCE: 20.06%
- DNS_SPOOFING: 9.77%
- DOS-HTTP_FLOOD: 99.90%
- DOS-SYN_FLOOD: 100.00%
- DOS-TCP_FLOOD: 100.00%
- DOS-UDP_FLOOD: 100.00%
- MIRAI-GREETH_FLOOD: 100.00%
- MIRAI-GREIP_FLOOD: 100.00%
- MIRAI-UDPPLAIN: 100.00%
- MITM-ARPSPOOFING: 6.03%
- RECON-HOSTDISCOVERY: 52.90%
- RECON-OSSCAN: 27.07%
- RECON-PINGSWEEP: 12.88%
- RECON-PORTSCAN: 37.90%
- SQLINJECTION: 0.78%
- UPLOADING_ATTACK: 10.11%
- VULNERABILITYSCAN: 6.17%
- XSS: 3.69%
