"""CIC-IDS2017과 같은 형식의 가짜 CSV를 만든다 (실제 데이터를 받기 전 파이프라인 테스트용).

    python tools/make_dummy_data.py            # data/raw_dummy/ 에 생성
    python -m src.preprocess --raw-dir data/raw_dummy

컬럼 이름(앞 공백 포함), 라벨 문자열(깨진 대시 문자 포함), inf/NaN, 중복 행, 중복 컬럼까지
원본의 지저분한 특징을 흉내 낸다. 값 자체는 무작위이므로 성능 수치는 의미 없다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

COLUMNS = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std",
    "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
    "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length",
    "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length",
    "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets",
    "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean",
    "Idle Std", "Idle Max", "Idle Min",
]
CONSTANT = {"Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "CWE Flag Count",
            "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
            "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate"}

LABELS = {
    "BENIGN": 12000, "DoS Hulk": 2500, "DDoS": 2500, "PortScan": 2500, "DoS GoldenEye": 400,
    "DoS slowloris": 300, "DoS Slowhttptest": 300, "FTP-Patator": 500, "SSH-Patator": 400,
    "Bot": 300, "Web Attack – Brute Force": 200, "Web Attack – XSS": 80,
    "Web Attack – Sql Injection": 25, "Infiltration": 10, "Heartbleed": 4,
}


def dummy_ports(label, n, rng):
    """실제 CIC-IDS2017처럼 공격마다 고정된 목적지 포트를 흉내 낸다."""
    if label == "BENIGN":
        return rng.choice([443, 80, 53, 8080, 22, 123, 445, 137], n,
                          p=[.45, .2, .15, .05, .03, .04, .04, .04])
    if label.startswith(("DoS", "DDoS", "Web Attack")):
        return np.full(n, 80)
    if label == "PortScan":
        return rng.integers(1, 65536, n)
    if label == "FTP-Patator":
        return np.full(n, 21)
    if label == "SSH-Patator":
        return np.full(n, 22)
    if label == "Bot":
        return rng.choice([8080, 443], n, p=[.8, .2])
    return np.full(n, 444)


def main(out_dir: Path):
    rng = np.random.default_rng(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_feat = len(COLUMNS)
    base = rng.normal(5, 2, n_feat)
    frames = []
    for label, n in LABELS.items():
        shift = rng.normal(0, 1.2, n_feat) if label != "BENIGN" else np.zeros(n_feat)
        vals = np.expm1(np.clip(rng.normal(base + shift, 1.0, (n, n_feat)), 0, 20)).round(1)
        df = pd.DataFrame(vals, columns=COLUMNS)
        for c in CONSTANT:
            df[c] = 0
        df["Fwd Header Length.1"] = df["Fwd Header Length"]
        df["Destination Port"] = dummy_ports(label, n, rng)
        df["Label"] = label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.loc[rng.choice(len(df), 30, replace=False), "Flow Bytes/s"] = np.inf
    df.loc[rng.choice(len(df), 20, replace=False), "Flow Packets/s"] = np.nan
    df = pd.concat([df, df.sample(300, random_state=0)], ignore_index=True)   # 중복 행
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    df.columns = [" " + c for c in df.columns]                                # 앞 공백
    half = len(df) // 2
    for i, part in enumerate([df.iloc[:half], df.iloc[half:]]):
        path = out_dir / f"dummy-day{i + 1}.pcap_ISCX.csv"
        part.to_csv(path, index=False, encoding="cp1252")
        print(f"생성: {path} ({len(part):,}행)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw_dummy")
