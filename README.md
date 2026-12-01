# Rare Attack NIDS: 희귀 공격 클래스 불균형 분석

**네트워크 침입 탐지(NIDS)에서 데이터가 적은 희귀 공격을 얼마나 잡을 수 있는가?**

IoT 침입 탐지 데이터셋 **CICIoT2023**(34클래스: 정상 + 공격 33종)에서, 학습 데이터의 1%도 안 되는 **희귀 공격 7종**(Backdoor Malware, Browser Hijacking, Command Injection, Ping Sweep, SQL Injection, Uploading Attack, XSS)을 중심으로 불균형 완화 기법, 모델 구조, 데이터 양의 효과를 비교한 프로젝트입니다. Random Forest, MLP, 1D-CNN, Autoencoder, FT-Transformer, XGBoost를 같은 test 세트(90,577 플로우)에서 평가했고, Streamlit 실시간 탐지 데모도 함께 들어 있습니다.

## 주요 결과

| 질문 | 결과 |
|---|---|
| 전체 성능은 좋은데 희귀 공격은? | RF Macro-F1 0.648, 그러나 희귀 공격 F1은 **0.18** 수준 (흔한 DDoS 계열은 0.99) |
| 클래스 가중치 효과는? | 희귀 F1 0.177 → **0.233** (+ 검증 세트로 정한 클래스별 판정 기준) |
| SMOTE, 언더샘플링은? | 가중치만 쓴 경우(0.223)보다 F1이 오히려 하락 (SMOTE 0.195, 언더샘플링 0.172). 언더샘플링은 오탐률이 **35%**까지 상승 |
| 모델을 키우면? (FT-Transformer) | 같은 오탐률 5%에서 희귀 공격 경보율 RF 59~61% vs FT 62.5%. **모델 차이는 작음** |
| 진짜 데이터 vs 합성(SMOTE) 데이터 | 희귀 데이터 1/3에서 같은 개수만큼 늘렸을 때, 진짜 데이터는 탐지율 +4.4%p, SMOTE는 +1.5%p (오탐률 5%) |
| 피처 엔지니어링은? | 도메인 피처 19개를 추가해도 희귀 F1은 개선되지 않음 |

> 결론: 희귀 공격 탐지의 병목은 모델 구조가 아니라 **진짜 학습 데이터의 양**이며, 불균형 기법의 효과는 대부분 오탐률을 올리는 대가로 얻는 것이다. 그래서 모델 비교는 **같은 오탐률 기준**으로 해야 공정하다.

자세한 수치와 그래프: [`results/ciciot2023_34/`](results/ciciot2023_34/) 아래 각 실험 폴더의 `summary.md`

## 폴더 구조

```
rare-attack-nids/
├── config.py              ← 실험 설정 (데이터셋 선택, 샘플 수, 에폭 등)
├── run_all.py             ← 기본 파이프라인 한 번에 실행
├── app.py                 ← Streamlit 실시간 탐지 데모
├── src/
│   ├── preprocess.py      ← 전처리 (누수 제거, 정제, 샘플링, 분할, 스케일링)
│   ├── models.py          ← MLP / 1D-CNN / Autoencoder / FT-Transformer
│   ├── train_rf.py, train_nn.py, train_ae.py   ← 기본 모델 학습
│   ├── evaluate.py        ← 비교표 + 그래프 생성
│   ├── features.py        ← 도메인 지식 피처
│   ├── exp_imbalance.py   ← 불균형 완화 (가중치, SMOTE, 언더샘플링, Focal loss)
│   ├── exp_operating.py   ← 같은 오탐률에서 모델 비교
│   ├── exp_realdata.py    ← 진짜 데이터 vs SMOTE
│   ├── exp_transformer.py ← FT-Transformer
│   ├── exp_fe.py          ← 피처 엔지니어링
│   ├── exp_data_size.py, exp_improve.py        ← 데이터 양, 단계별 개선
│   └── exp_port.py, exp_zeroday.py             ← CIC-IDS2017 포트·제로데이 실험
├── tools/                 ← 클래스 리포트, 가짜 데이터 생성
├── data/                  ← 데이터셋 (저장소에 포함 안 됨)
└── results/
    ├── ciciot2023_34/     ← 메인 결과 (34클래스)
    ├── ciciot2023_8/      ← 8클래스(공격 범주) 결과
    └── (루트)             ← 초기 CIC-IDS2017 결과
```

## CICIoT2023로 실행하기

1. [CICIoT2023 공식 페이지](https://www.unb.ca/cic/datasets/iotdataset-2023.html)에서 `MERGED_CSV`의 `MergedNN.csv` 파일들을 받아 `data/ciciot2023/`에 넣습니다.
2. 아래 순서로 실행합니다 (Linux/WSL 기준, 기본값이 CICIoT2023 34클래스).

```bash
NIDS_LEVEL=34 python -m src.preprocess
NIDS_LEVEL=34 python -m src.train_rf
NIDS_LEVEL=34 python -m src.exp_imbalance
NIDS_LEVEL=34 python -m src.exp_transformer
NIDS_LEVEL=34 python -m src.exp_operating
NIDS_LEVEL=34 python -m src.exp_realdata
```

- 8클래스로 돌리려면 `NIDS_LEVEL=8`, 초기 CIC-IDS2017 결과는 `NIDS_DATASET=cicids2017`.
- `exp_fe --xgb`, `exp_improve`는 `pip install xgboost`가 추가로 필요합니다.
- NVIDIA GPU(CUDA 버전 PyTorch)가 있으면 딥러닝 모델은 자동으로 GPU로 학습합니다 (`config.py`의 `DEVICE`).

---

> 아래는 프로젝트 초기에 만든 **CIC-IDS2017 기본 파이프라인** 안내입니다 (설치, 데모, 포트·제로데이 실험).

---

## 1. 설치

Python 3.10 이상.

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

## 2. 데이터 준비

1. [CIC-IDS2017 공식 페이지](https://www.unb.ca/cic/datasets/ids-2017.html)에서 정보를 입력하고 다운로드 페이지로 이동합니다.
2. `CSVs/MachineLearningCSV.zip`을 받습니다 (약 230MB, 압축 해제 시 약 1.1GB).
3. 압축을 풀어서 나온 **CSV 8개**를 `data/raw/`에 넣습니다.

```
data/raw/
  Monday-WorkingHours.pcap_ISCX.csv
  Tuesday-WorkingHours.pcap_ISCX.csv
  Wednesday-workingHours.pcap_ISCX.csv
  Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
  Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
  Friday-WorkingHours-Morning.pcap_ISCX.csv
  Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
  Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

> `GeneratedLabelledFlows.zip`(IP, Timestamp 포함 버전)도 그대로 동작합니다. 누수 컬럼은 자동으로 제거됩니다.

## 3. 실행

### 먼저 가짜 데이터로 동작 확인 (1~2분)

```bash
python run_all.py --dummy
```

모든 단계가 오류 없이 끝나면 환경 설정이 된 것입니다. **이때 나오는 성능 수치는 의미가 없습니다.**

### 실제 데이터로 전체 실행

```bash
python run_all.py
```

단계별로 따로 돌리려면:

```bash
python -m src.preprocess
python -m src.train_rf
python -m src.train_nn --model mlp
python -m src.train_nn --model cnn
python -m src.train_ae
python -m src.evaluate
```

CPU 예상 소요 시간 (8코어 이상 노트북 기준, 대략적인 값):

| 단계 | 시간 |
|---|---|
| 전처리 | 2~5분 |
| Random Forest | 1~3분 |
| MLP | 5~10분 |
| 1D-CNN | 15~30분 (시간이 없으면 `--skip-cnn`) |
| Autoencoder | 3~8분 |

더 빨리 돌리고 싶으면 `config.py`에서 `MAX_PER_CLASS`, `DEFAULT_MAX_PER_CLASS`를 줄이세요.

### 데모 실행

```bash
streamlit run app.py
```

- **실시간 탐지 탭**: 모델과 시나리오를 골라 ▶를 누르면 테스트 플로우가 흘러가면서 경보가 뜹니다.
  - 추천 시나리오: **다단계 공격 (PortScan → BruteForce → DoS)**. 정찰, 침투, 서비스 마비로 이어지는 실제 공격 흐름이라 발표에서 이야기 만들기 좋습니다.
  - 모델 목록의 **RF + AE 하이브리드**는 RF와 Autoencoder 중 하나라도 공격이라고 하면 경보합니다 (AE 임계값은 `config.py`의 `HYBRID_AE_PERCENTILE`).
- **제로데이 대결 탭**: 어떤 공격(기본 DoS)을 학습하지 않은 RF와, 같은 RF + AE 하이브리드를 나란히 재생합니다. `python -m src.exp_zeroday`를 먼저 실행해야 합니다 (`models/zeroday/`에 모델 저장).
  - 추천 장면: **DoS** 선택 → RF는 약 2%만 잡고, 하이브리드는 약 78%를 잡습니다.
- **모델 성능 결과 탭**: `results/figures/`의 그래프와 비교표, 제로데이·포트 실험 그래프를 보여줍니다.

---

## 4. 설계 포인트 (발표에서 강조할 것)

| 항목 | 내용 | 왜 중요한가 |
|---|---|---|
| **누수 컬럼 제거** | IP, 포트, Timestamp, Flow ID 제거 | 모델이 공격 패턴 대신 공격자 IP나 시간을 외우는 것을 방지 |
| **중복/모순 행 제거** | 같은 행이 train과 test에 동시에 들어가는 것 방지 | 성능 부풀림 방지 |
| **라벨 그룹화** | 15종 → 7개 (DoS 4종 통합 등), Infiltration·Heartbleed 제외 | 샘플이 수십 개뿐인 클래스는 의미 있는 평가가 불가능 |
| **signed-log 변환** | 0~10⁹ 범위 피처 압축 후 표준화 | 신경망 학습 안정화 |
| **train으로만 fit** | 스케일러와 상수 컬럼 판정은 train 기준 | test 정보 누설 방지 |
| **클래스 가중치** | 소수 클래스에 더 큰 손실 가중치 | Bot, WebAttack 탐지율 향상 |
| **Macro-F1로 조기 종료** | Accuracy 대신 사용 | 데이터 대부분이 정상이라 Accuracy는 의미가 거의 없음 |
| **Autoencoder** | 정상만 학습, 공격 라벨 미사용 | 처음 보는 공격(제로데이)도 탐지할 수 있음을 보여줌 |

> **분할 방식 참고**: CIC-IDS2017은 요일마다 공격 종류가 달라서 날짜 기준으로 나누면 테스트에만 존재하는 공격이 생겨 다중 분류가 불가능합니다. 그래서 중복을 제거한 뒤 **층화 랜덤 분할**을 사용했습니다. 이 점을 한계로 언급하면 좋습니다.

## 5. 결과물 (`results/`)

| 파일 | 슬라이드 용도 |
|---|---|
| `figures/01_class_distribution.png` | 데이터셋 소개, 불균형 문제 |
| `figures/02_model_comparison.png` | **핵심 결과**: 모델별 F1, 오탐률, 속도 |
| `figures/03_confusion_*.png` | 어떤 공격끼리 헷갈리는지 |
| `figures/04_per_class_f1.png` | 소수 클래스 성능 (한계 분석) |
| `figures/05_learning_curves.png` | 학습이 잘 수렴했는지 |
| `figures/06_ae_error_distribution.png` | Autoencoder 원리 설명 (정상과 공격 분포 분리) |
| `figures/07_ae_detection_by_type.png` | 제로데이 탐지 가능성 |
| `figures/08_feature_importance.png` | 어떤 피처가 중요한가 (해석) |
| `summary.md` | 비교표 + 클래스별 리포트 (표를 슬라이드에 그대로 복사) |

---

## 6. 3주 일정

### 1주차: 데이터와 베이스라인
- [ ] 환경 설치, `python run_all.py --dummy`로 동작 확인
- [ ] CIC-IDS2017 다운로드, `python -m src.preprocess` 실행
- [ ] 전처리 로그 읽고 이해하기 (몇 행이 왜 제거됐는지 = 발표 자료)
- [ ] `python -m src.train_rf` → 베이스라인 수치 확보
- [ ] 데이터셋, 공격 유형, 피처 의미 공부 (Flow Duration, IAT, Flag Count 등)

### 2주차: 딥러닝 모델
- [ ] MLP, 1D-CNN, Autoencoder 학습
- [ ] `python -m src.evaluate`로 그래프 생성
- [ ] 결과 분석: 어떤 클래스가 어렵나? 딥러닝이 RF를 이기나? 이유는?
- [ ] (선택) 실험 하나 추가. 아래 '확장 아이디어' 참고
- [ ] Streamlit 데모 리허설

### 3주차: 발표 준비
- [ ] 슬라이드 작성 (아래 구성)
- [ ] 데모 시나리오 확정, 데모 실패 대비 **화면 녹화 영상** 준비
- [ ] 예상 질문 답변 준비, 리허설 2회 이상

## 7. 발표 구성 (10~15분)

1. **문제 제기**: 시그니처 기반 IDS는 새로운 공격을 못 잡는다
2. **데이터셋**: CIC-IDS2017, 공격 7종, 클래스 불균형 (`01`)
3. **전처리**: 누수 제거, 중복 제거, 샘플링 (위 4번 표)
4. **모델**: RF(베이스라인), MLP, 1D-CNN, Autoencoder 구조
5. **결과**: 비교표 + `02` + `03` + `04`
6. **Autoencoder 이상 탐지**: `06` + `07` (공격을 한 번도 안 보고도 탐지)
7. **실시간 데모**
8. **한계와 향후 연구**

## 8. 예상 질문

- **"딥러닝이 RF보다 나은 게 뭔가요?"**
  정형 플로우 데이터에서는 RF가 비슷하거나 더 좋을 수 있다고 솔직히 인정하세요. 딥러닝의 강점으로는 (1) Autoencoder처럼 라벨 없이 이상을 탐지할 수 있다는 점, (2) 추론 속도(`02` 그래프), (3) 패킷 원시 데이터나 시계열로 확장하기 쉽다는 점을 드세요.
- **"정확도가 99%인데 너무 높은 것 아닌가요?"**
  누수 컬럼 제거, 중복 제거, train으로만 스케일러 fit, Accuracy 대신 Macro-F1 사용을 근거로 답하세요. 그리고 CIC-IDS2017 자체가 실험실 환경이라 실제 환경보다 쉽다는 한계도 인정하세요.
- **"오탐률은요?"**
  `02`의 FPR을 보여주세요. 하루 100만 플로우라면 FPR 0.1%도 1,000건의 경보라서 실무에서는 오탐률이 매우 중요하다고 덧붙이면 좋습니다.
- **"실제 네트워크에 적용할 수 있나요?"**
  CICFlowMeter로 실시간 트래픽에서 같은 피처를 뽑아 `src/inference.py`의 `Detector`에 넣는 구조로 확장할 수 있습니다. 다만 다른 네트워크 환경에서는 재학습이 필요할 수 있습니다 (일반화 문제).

## 9. 포트 실험 (`src/exp_port.py`)

**질문: 목적지 포트를 피처로 넣으면 성능이 오를까? 그게 진짜 실력일까?**

같은 데이터에서 포트 컬럼 하나만 넣고 빼서 세 가지 조건을 비교합니다.

| 조건 | 내용 |
|---|---|
| 포트 없음 | 기본 모델 (이미 학습한 RF, MLP 결과를 그대로 사용) |
| 포트 포함 | 포트를 피처로 추가해서 새로 학습 |
| 포트 포함 + 공격자가 포트 변경 | 포트 포함 모델로 평가하되, 테스트 공격 플로우의 포트를 정상 트래픽 포트(443, 80 등)로 바꿈 |

'포트 없음' 모델은 포트를 보지 않으므로 공격자가 포트를 바꿔도 결과가 그대로입니다.

실행 (기본 모델을 이미 학습했다면, 전처리 한 번 + 실험):

```bash
python -m src.preprocess
python -m src.exp_port
```

- 전처리를 다시 해도 학습 데이터는 완전히 똑같이 만들어지고 `ports.npz`만 추가됩니다. 기존 모델과 결과는 그대로 유효합니다.
- 약 5분. RF만 하려면 `python -m src.exp_port --skip-mlp` (약 1분)

결과는 `results/port_experiment/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `summary.md` | 공격별 포트 표, 조건별 성능표, 클래스별 F1 |
| `figures/port_01_top_port_share.png` | 공격 유형별로 포트 하나에 얼마나 몰려 있나 |
| `figures/port_02_summary.png` | **핵심**: 세 조건의 Macro-F1, 탐지율 |
| `figures/port_03_per_class_f1.png` | 어떤 공격이 포트에 의존했나 |
| `figures/port_04_rf_importance.png` | 포트 포함 RF에서 포트 중요도 순위 |

## 10. 제로데이 실험 (`src/exp_zeroday.py`)

**질문: 학습 때 한 번도 본 적 없는 공격도 잡을 수 있을까?**

공격 6종을 하나씩 train/val에서 완전히 빼고 RF, MLP를 학습한 뒤, 빠진 공격을 '공격'으로 경보하는지 봅니다 (leave-one-attack-out). Autoencoder는 원래 정상만 학습하므로 그대로 비교하고, RF와 AE 중 하나라도 경보하면 공격으로 보는 **RF + AE 하이브리드**도 함께 평가합니다.

```bash
python -m src.exp_zeroday
```

- 기본 모델(RF, AE)을 먼저 학습해 두어야 합니다. GPU 약 3분, `--skip-mlp`이면 RF만.
- 하이브리드는 AE의 오탐이 더해져 오탐률이 오르므로, AE 임계값(검증 '정상' 오차의 백분위수)을 95~99.99로 바꿔 가며 탐지율과 오탐률의 맞교환도 함께 계산합니다.
- 결과: `results/zeroday_experiment/` (`summary.md`, `metrics.csv`, `threshold_sweep.csv`, `figures/zd_01_detection_unseen.png`, `figures/zd_02_rf_where_unseen_went.png`, `figures/zd_03_threshold_tradeoff.png`)

## 11. 확장 아이디어 (시간이 남으면)

- **피처 줄이기**: RF 중요도 상위 20개만으로 학습해도 성능이 유지되는지 확인 (경량화).
- **교차 데이터셋 평가**: CSE-CIC-IDS2018로 테스트 (컬럼 이름 매핑 필요).
