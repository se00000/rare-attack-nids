"""CICIoT2023 도메인 지식 기반 피처 엔지니어링.

CICIoT2023의 한 행은 연결 하나가 아니라 '패킷 묶음(창)' 하나의 통계다.
  - Number: 창 안의 패킷 수 (대량 공격은 100, 나머지는 10)
  - *_flag_number: 해당 TCP 플래그가 켜진 패킷의 비율,  *_count: 그 개수
  - HTTP, HTTPS, TCP, UDP, ICMP ...: 해당 프로토콜 패킷의 비율
  - Min / Max / AVG / Std: 패킷 길이 통계,  Tot sum = AVG * Number,  Variance = Std^2
  - Header_Length, Time_To_Live, Rate(초당 패킷), IAT(패킷 간격): 창 평균

그룹 (config.FE_GROUPS 로 고른다. 모두 원본 값(raw)으로 계산한다)
  flags    : TCP 핸드셰이크 관점의 플래그 비율 (SYN Flood·스캔은 연결을 끝까지 맺지 않는다)
  size     : 패킷 크기 분포의 모양 (Flood는 크기가 일정하고, 웹 요청·정상은 들쭉날쭉하다)
  rate     : 처리량과 창의 시간 폭
  ttl      : TTL로 보는 송신 호스트의 OS/거리 (초기값 64=Linux·IoT, 128=Windows, 255=네트워크 장비)
  protocol : 응용 계층 프로토콜 구성과 다양성
  cleanup  : 다른 피처로 완전히 계산되는 중복 정보 제거 (Variance = Std^2, Tot sum = AVG * Number)
"""
import numpy as np
import pandas as pd

EPS = 1e-6
FLAGS = ["fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
         "ack_flag_number"]
APP_PROTOCOLS = ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "DHCP"]
L3L4_PROTOCOLS = ["TCP", "UDP", "ICMP", "ARP", "IGMP"]
INITIAL_TTLS = np.array([32, 64, 128, 255])


def _entropy(p: pd.DataFrame) -> np.ndarray:
    p = p.to_numpy(dtype=np.float64)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), EPS)
    return -(np.where(p > 0, p * np.log2(np.maximum(p, EPS)), 0)).sum(axis=1)


def flags(df):
    return {
        "syn_to_ack": df["syn_count"] / (df["ack_count"] + 1),     # 핸드셰이크를 끝내지 않는 SYN
        "rst_to_syn": df["rst_count"] / (df["syn_count"] + 1),     # 닫힌 포트의 RST 응답 (스캔)
        "fin_share": df["fin_count"] / df["Number"].clip(lower=1),
        "flag_kinds": (df[FLAGS] > 0).sum(axis=1),                 # 섞여 있는 플래그 종류 수
        "ack_minus_syn": df["ack_flag_number"] - df["syn_flag_number"],
    }


def size(df):
    span = (df["Max"] - df["Min"]).clip(lower=EPS)
    return {
        "size_cv": df["Std"] / df["AVG"].clip(lower=EPS),          # 크기 변동계수
        "max_to_min": df["Max"] / df["Min"].clip(lower=1),
        "mean_position": (df["AVG"] - df["Min"]) / span,           # 큰 패킷이 소수인지 다수인지
        "header_share": df["Header_Length"] / df["AVG"].clip(lower=EPS),  # 페이로드가 거의 없는 패킷
        "near_mtu": (df["Max"] >= 1400).astype(np.float32),        # MTU에 가까운 대용량 전송
    }


def rate(df):
    return {
        "byte_rate": df["Rate"] * df["AVG"],                       # 초당 바이트
        "window_span": df["IAT"].clip(lower=0) * df["Number"],     # 창이 차지하는 시간
    }


def ttl(df):
    t = df["Time_To_Live"].to_numpy(dtype=np.float64)[:, None]
    return {
        "ttl_gap": np.abs(t - INITIAL_TTLS).min(axis=1),           # 가장 가까운 초기 TTL과의 거리
        "ttl_windows_share": np.clip((df["Time_To_Live"] - 64) / 64, 0, 1),  # 64·128 혼합 비율 추정
        "ttl_below_64": (df["Time_To_Live"] < 60).astype(np.float32),  # 여러 홉을 거친 패킷
    }


def protocol(df):
    return {
        "app_share": df[APP_PROTOCOLS].sum(axis=1),
        "tls_share_of_tcp": df["HTTPS"] / df["TCP"].clip(lower=EPS),
        "l4_entropy": _entropy(df[L3L4_PROTOCOLS]),
        "app_entropy": _entropy(df[APP_PROTOCOLS]),
    }


GROUPS = {"flags": flags, "size": size, "rate": rate, "ttl": ttl, "protocol": protocol}
CLEANUP_DROP = ["Variance", "Tot sum"]


def add_features(df: pd.DataFrame, groups) -> pd.DataFrame:
    """groups의 피처를 df 오른쪽에 붙인다 ('cleanup'이 있으면 중복 정보 컬럼을 뺀다)."""
    new = {}
    for g in groups:
        if g in GROUPS:
            new.update({k: np.asarray(v, dtype=np.float32) for k, v in GROUPS[g](df).items()})
        elif g != "cleanup":
            raise ValueError(f"알 수 없는 FE 그룹: {g} (가능: {list(GROUPS) + ['cleanup']})")
    out = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    if "cleanup" in groups:
        out = out.drop(columns=[c for c in CLEANUP_DROP if c in out.columns])
    return out
