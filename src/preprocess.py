"""전처리 (CIC-IDS2017 / CICIoT2023, config.DATASET 으로 선택).

    python -m src.preprocess                 # config.RAW_DIR 의 *.csv 사용
    python -m src.preprocess --raw-dir 경로   # 다른 폴더 사용

순서
 1. CSV 읽기 (컬럼 이름 앞 공백 제거)
 2. 누수 컬럼 제거 (IP, 포트, 시간. CICIoT2023에는 없음)
 3. inf / NaN 행 제거
 4. 라벨 정리
    - CIC-IDS2017: 15종 -> 7개 그룹, 너무 적은 클래스 제외
    - CICIoT2023 : 34클래스(공격 33종 + 정상) 그대로, 또는 8클래스(공격 7개 범주 + 정상)
 5. 중복 행 제거 + '피처는 같은데 라벨이 다른' 모순 행 제거
 6. 클래스별 상한으로 샘플링
 7. 층화(stratified) 분할: train 70 / val 15 / test 15
 8. 상수 컬럼(+ CICIoT2023은 값이 같은 중복 컬럼) 제거, signed-log + StandardScaler (train으로만 fit)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config
from src.utils import ensure_dirs, load_json, save_json, set_seed, signed_log

LABEL_COL = "Label"
PORT_KEY = "__port__"
SRC_KEY = "__src__"         # 몇 번째 CSV 파일에서 온 행인지 (데이터 양 실험용)
PORT_ALIASES = ("Destination Port", "Dst Port")


# CICIoT2023 공격 33종 -> 7개 범주 (원 논문의 8클래스 설정)
CICIOT_GROUPS = {
    "DDOS-": "DDoS", "DOS-": "DoS", "MIRAI-": "Mirai", "RECON-": "Recon",
    "VULNERABILITYSCAN": "Recon", "MITM-ARPSPOOFING": "Spoofing", "DNS_SPOOFING": "Spoofing",
    "DICTIONARYBRUTEFORCE": "BruteForce", "SQLINJECTION": "Web", "COMMANDINJECTION": "Web",
    "XSS": "Web", "BROWSERHIJACKING": "Web", "BACKDOOR_MALWARE": "Web", "UPLOADING_ATTACK": "Web",
}


def map_label_ciciot(raw: str):
    s = raw.strip().upper()
    if s == "BENIGN":
        return "Benign"
    if config.LEVEL == "34":
        return s
    return next((g for prefix, g in CICIOT_GROUPS.items() if s.startswith(prefix)), None)


def map_label(raw: str):
    if config.DATASET == "ciciot2023":
        return map_label_ciciot(raw)
    s = raw.strip()
    if s.upper() == "BENIGN":
        return "Benign"
    if s == "DDoS":
        return "DDoS"
    if s.startswith("DoS"):              # Hulk, GoldenEye, slowloris, Slowhttptest
        return "DoS"
    if s == "PortScan":
        return "PortScan"
    if s in ("FTP-Patator", "SSH-Patator"):
        return "BruteForce"
    if s.startswith("Web Attack"):       # Brute Force, XSS, Sql Injection (대시 문자가 깨져 있음)
        return "WebAttack"
    if s == "Bot":
        return "Bot"
    return None


def per_file_caps(n_files):
    """파일이 많을 때(CICIoT2023 전체 63개) 메모리에 다 올리지 않도록 파일마다 미리 줄여 읽는다.
    최종 상한의 3배를 파일 수로 나눈 만큼만 남긴다 (중복 제거로 줄어드는 몫까지 여유를 둠).
    희귀 클래스는 파일당 수십~수백 건이라 이 상한에 걸리지 않고 전부 남는다."""
    if config.DATASET != "ciciot2023" or n_files <= 10:
        return None
    caps = {c: v for c, v in config.MAX_PER_CLASS.items()}
    return lambda label: int(np.ceil(3 * caps.get(label, config.DEFAULT_MAX_PER_CLASS) / n_files))


def load_one(path: Path, src: int = -1, file_cap=None):
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df.columns = df.columns.str.strip()
    if LABEL_COL not in df.columns:
        raise ValueError(f"{path.name}: '{LABEL_COL}' 컬럼이 없습니다.")
    df = df.dropna(subset=[LABEL_COL])

    # 포트는 학습 피처에서는 빼지만, 포트 실험(src/exp_port.py)을 위해 따로 보관한다.
    port_col = next((c for c in PORT_ALIASES if c in df.columns), None)
    port = (pd.to_numeric(df[port_col], errors="coerce") if port_col
            else pd.Series(-1, index=df.index))

    drop = [c for c in df.columns if c in config.DROP_COLUMNS or c.endswith(".1")]
    df = df.drop(columns=drop)                     # 'Fwd Header Length.1'은 중복 컬럼

    labels = df.pop(LABEL_COL).astype(str).str.strip()
    feats = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    excluded = labels.isin(config.EXCLUDE_LABELS)
    mapped = labels.map(map_label)
    unknown = sorted(set(labels[mapped.isna() & ~excluded]))
    if unknown:
        print(f"  ! 알 수 없는 라벨 제외: {unknown}")

    bad = feats.isna().any(axis=1)
    keep = ~bad & mapped.notna()
    if file_cap:
        rng = np.random.default_rng(config.SEED + src)
        for label, idx in mapped[keep].groupby(mapped[keep]).groups.items():
            if len(idx) > file_cap(label):
                keep.loc[rng.choice(idx, len(idx) - file_cap(label), replace=False)] = False
    print(f"  {path.name}: {len(df):,}행 -> {keep.sum():,}행 "
          f"(inf/NaN {bad.sum():,}, 제외 라벨 {excluded.sum():,})")

    out = feats[keep].astype(np.float32)
    out[PORT_KEY] = port[keep].fillna(-1).to_numpy(np.float32)
    out[SRC_KEY] = np.int32(src)
    out[LABEL_COL] = mapped[keep].values
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="모든 클래스 상한을 이 값 이하로 (빠른 테스트용)")
    args = ap.parse_args()

    set_seed()
    ensure_dirs()

    files = sorted(args.raw_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"{args.raw_dir} 에 CSV가 없습니다. README의 '데이터 준비'를 확인하세요.")

    print(f"[1/6] CSV {len(files)}개 읽는 중...")
    file_cap = per_file_caps(len(files))
    if file_cap:
        print("  파일이 많아서 흔한 클래스는 파일마다 미리 줄여서 읽습니다 (희귀 클래스는 전부 유지)")
    frames = [load_one(f, i, file_cap) for i, f in enumerate(files)]
    cols = frames[0].columns
    df = pd.concat([f.reindex(columns=cols) for f in frames], ignore_index=True)
    del frames
    df = df.dropna()
    df[LABEL_COL] = df[LABEL_COL].astype("category")
    feat_cols = [c for c in df.columns if c not in (LABEL_COL, PORT_KEY, SRC_KEY)]

    print("[2/6] 중복/모순 행 제거...")
    n0 = len(df)
    df = df.drop_duplicates(subset=feat_cols + [LABEL_COL])   # 포트는 중복 판정에 쓰지 않음
    conflict = df.duplicated(subset=feat_cols, keep=False)
    df = df[~conflict]
    print(f"  {n0:,} -> {len(df):,}행 (중복 {n0 - len(df) - conflict.sum():,}, 모순 {conflict.sum():,})")
    counts_clean = df[LABEL_COL].value_counts()

    frozen = None
    if config.TAG:
        # 학습 데이터만 늘린 버전: test 세트는 기본 버전 것을 그대로 쓰고, 그와 같은 행은 학습에서 뺀다
        base_meta = load_json(config.BASE_PROCESSED_DIR / "meta.json")
        b = np.load(config.BASE_PROCESSED_DIR / "dataset.npz")
        frozen = {"meta": base_meta, "X_test": b["X_test_raw"], "y_test": b["y_test"],
                  "ports": np.load(config.BASE_PROCESSED_DIR / "ports.npz")["port_test"],
                  "srcs": np.load(config.BASE_PROCESSED_DIR / "sources.npz")["src_test"]}
        bf = base_meta["features"]
        test_hash = pd.util.hash_pandas_object(pd.DataFrame(frozen["X_test"], columns=bf), index=False)
        in_test = pd.util.hash_pandas_object(df[bf], index=False).isin(set(test_hash))
        df = df[~in_test.to_numpy()]
        print(f"  기본 버전의 test 세트({len(test_hash):,}행)와 같은 행 {int(in_test.sum()):,}개를 학습 후보에서 제외")

    print("[3/6] 클래스별 샘플링...")
    parts = []
    for label, g in df.groupby(LABEL_COL, observed=True):
        cap = config.MAX_PER_CLASS.get(label, config.DEFAULT_MAX_PER_CLASS)
        if args.max_per_class:
            cap = min(cap, args.max_per_class)
        parts.append(g.sample(n=min(cap, len(g)), random_state=config.SEED))
    df = pd.concat(parts).sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    del parts

    present = list(df[LABEL_COL].unique())
    classes = ["Benign"] + sorted(c for c in present if c != "Benign")
    if frozen:
        assert set(classes) == set(frozen["meta"]["classes"]), "기본 버전과 클래스가 다릅니다."
        classes = frozen["meta"]["classes"]
    counts_used = df[LABEL_COL].value_counts()
    for c in classes:
        print(f"  {c:<11} {int(counts_clean[c]):>9,} -> {int(counts_used[c]):>8,}")

    y = df[LABEL_COL].map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
    X = df[feat_cols].to_numpy(np.float32)
    ports = df[PORT_KEY].to_numpy(np.int32)
    srcs = df[SRC_KEY].to_numpy(np.int32)
    del df

    print("[4/6] train / val / test 층화 분할...")
    if frozen:      # test는 기본 버전 것, 나머지를 train / val로 나눈다
        X_tmp, y_tmp, p_tmp, s_tmp = X, y, ports, srcs
        y_test, p_test, s_test = frozen["y_test"], frozen["ports"], frozen["srcs"]
        bf = frozen["meta"]["features"]
        X_test = np.zeros((len(y_test), len(feat_cols)), np.float32)
        X_test[:, [feat_cols.index(f) for f in bf]] = frozen["X_test"]
    else:
        X_tmp, X_test, y_tmp, y_test, p_tmp, p_test, s_tmp, s_test = train_test_split(
            X, y, ports, srcs, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
    X_train, X_val, y_train, y_val, p_train, p_val, s_train, s_val = train_test_split(
        X_tmp, y_tmp, p_tmp, s_tmp, test_size=config.VAL_SIZE / (1 - config.TEST_SIZE),
        stratify=y_tmp, random_state=config.SEED)
    print(f"  train {len(y_train):,} / val {len(y_val):,} / test {len(y_test):,}")

    print("[5/6] 상수 컬럼 제거 + 스케일링 (train 기준)...")
    keep = X_train.std(axis=0) > 0
    dropped_const = [f for f, k in zip(feat_cols, keep) if not k]
    dropped_dup = {}
    if frozen:      # 기본 버전과 같은 피처를 쓴다 (test 원본 값에 그 피처만 있으므로)
        keep = np.array([f in frozen["meta"]["features"] for f in feat_cols])
        dropped_dup = frozen["meta"].get("dropped_duplicate", {})
    elif config.DROP_DUPLICATE_COLUMNS:
        for j in np.where(keep)[0]:
            same = next((i for i in np.where(keep)[0] if i < j
                         and np.array_equal(X_train[:, i], X_train[:, j])), None)
            if same is not None:
                keep[j] = False
                dropped_dup[feat_cols[j]] = feat_cols[same]
    features = [f for f, k in zip(feat_cols, keep) if k]
    print(f"  피처 {len(feat_cols)} -> {len(features)} (상수 컬럼 {len(dropped_const)}개, "
          f"중복 컬럼 {len(dropped_dup)}개 제거: {dropped_dup})")
    X_train, X_val, X_test = X_train[:, keep], X_val[:, keep], X_test[:, keep]

    scaler = StandardScaler().fit(signed_log(X_train))

    def tf(a):
        return scaler.transform(signed_log(a)).astype(np.float32)

    print("[6/6] 저장...")
    np.savez_compressed(
        config.PROCESSED_DIR / "dataset.npz",
        X_train=tf(X_train), y_train=y_train,
        X_val=tf(X_val), y_val=y_val,
        X_test=tf(X_test), y_test=y_test,
        X_test_raw=X_test,           # 데모 화면에 원본 값(패킷 수 등)을 보여주기 위해
    )
    np.savez_compressed(config.PROCESSED_DIR / "ports.npz",
                        port_train=p_train, port_val=p_val, port_test=p_test)
    np.savez_compressed(config.PROCESSED_DIR / "sources.npz",
                        src_train=s_train, src_val=s_val, src_test=s_test)
    joblib.dump({"features": features, "scaler": scaler, "classes": classes},
                config.MODELS_DIR / "preprocessor.joblib")
    save_json(config.PROCESSED_DIR / "meta.json", {
        "classes": classes,
        "benign_index": 0,
        "features": features,
        "dropped_constant": dropped_const,
        "dropped_duplicate": dropped_dup,
        "source_files": [f.name for f in files],
        "dataset": config.DATASET, "level": config.LEVEL if config.DATASET == "ciciot2023" else None,
        "class_counts_clean": {c: int(counts_clean[c]) for c in classes},
        "class_counts_used": {c: int(counts_used[c]) for c in classes},
        "split_sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
    })
    print(f"완료 -> {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
