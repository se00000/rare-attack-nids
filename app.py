"""실시간 침입 탐지 데모 (발표용).

    streamlit run app.py

테스트 세트(학습에 쓰지 않은 데이터)의 플로우를 시나리오대로 흘려보내면서
선택한 모델이 실시간으로 탐지하는 모습을 보여준다.

- 실시간 탐지  : 모델 하나를 골라 시나리오 재생
- 제로데이 대결: 어떤 공격을 한 번도 학습하지 않은 RF vs 같은 RF + Autoencoder 하이브리드
                 (python -m src.exp_zeroday 를 먼저 실행해야 한다)
- 모델 성능 결과: results/ 의 비교표와 그래프
"""
import time
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

import config
from src.inference import MODEL_LABELS, Detector, available_models, zeroday_rf_path
from src.utils import load_json

st.set_page_config(page_title="NIDS 실시간 탐지 데모", page_icon="🛡️", layout="wide")

BLUE, RED = "#2a78d6", "#d03b3b"


@st.cache_resource
def get_detector(name, rf_path=None):
    return Detector(name, rf_path)


@st.cache_data
def get_test_data():
    d = np.load(config.PROCESSED_DIR / "dataset.npz")
    meta = load_json(config.PROCESSED_DIR / "meta.json")
    return d["X_test"], d["y_test"], d["X_test_raw"], meta


def build_scenario(y, classes, scenario, n_total, seed):
    rng = np.random.default_rng(seed)

    def pick(cls_name, n):
        pool = np.where(y == classes.index(cls_name))[0]
        return rng.choice(pool, n, replace=len(pool) < n)

    if scenario == "랜덤 혼합":
        return rng.choice(len(y), n_total, replace=len(y) < n_total)
    if scenario.startswith("다단계"):
        stages = [("Benign", .25), ("PortScan", .15), ("Benign", .10), ("BruteForce", .15),
                  ("Benign", .10), ("DoS", .15), ("Benign", .10)]
        stages = [(c, f) for c, f in stages if c in classes]
    else:
        attack = scenario.replace(" 공격 발생", "")
        stages = [("Benign", .4), (attack, .25), ("Benign", .35)]
    return np.concatenate([pick(c, max(1, int(n_total * f))) for c, f in stages])


def pred_names(res, classes):
    return ["Attack (유형 모름)" if c < 0 and b else "Benign" if c < 0 else classes[c]
            for b, c in zip(res["pred_bin"], res["pred_class"])]


def show_status(ph, pb, names):
    if pb.mean() > 0.3:
        top = Counter(n for n, b in zip(names, pb) if b).most_common(1)[0]
        ph.error(f"🚨 공격 탐지: **{top[0]}** (이번 구간 {top[1]}건 / {len(pb)}건)")
    elif pb.sum() > 0:
        ph.warning(f"⚠️ 의심 플로우 {int(pb.sum())}건 (이번 구간 {len(pb)}건 중)")
    else:
        ph.success("✅ 정상 트래픽")


# ---------------------------------------------------------------------------
# 실시간 탐지 탭
# ---------------------------------------------------------------------------
def live_placeholders():
    m_cols = st.columns(5)
    ph = {"metrics": [c.empty() for c in m_cols], "status": st.empty(), "chart": st.empty()}
    st.subheader("최근 경보")
    ph["log"] = st.empty()
    ph["final"] = st.empty()
    return ph


def draw_live_metrics(ph, n, alerts, true_att, tp, fp):
    ph["metrics"][0].metric("처리한 플로우", f"{n:,}")
    ph["metrics"][1].metric("경보 발생", f"{alerts:,}")
    ph["metrics"][2].metric("실제 공격", f"{true_att:,}")
    ph["metrics"][3].metric("탐지율", f"{tp / true_att:.1%}" if true_att else "-")
    ph["metrics"][4].metric("오탐", f"{fp:,}")


def run_live(ph, data, model_name, scenario, n_total, batch, delay, seed):
    X, y, X_raw, meta = data
    classes, features = meta["classes"], meta["features"]
    det = get_detector(model_name)
    idx = build_scenario(y, classes, scenario, n_total, seed)
    res = det.predict(X[idx])
    y_true = y[idx]
    true_bin = (y_true != 0).astype(int)
    pred_bin, conf = res["pred_bin"], res["confidence"]
    names = pred_names(res, classes)

    timeline = []
    alerts_log = []
    n_ticks = int(np.ceil(len(idx) / batch))
    for t in range(n_ticks):
        s, e = t * batch, min((t + 1) * batch, len(idx))
        pb = pred_bin[s:e]
        timeline.append({"정상 판정": int((pb == 0).sum()), "공격 판정": int(pb.sum())})

        for k in range(s, e):
            if pred_bin[k]:
                alerts_log.append({
                    "#": k + 1, "예측": names[k], "실제": classes[y_true[k]],
                    "판정": "✅ 정답" if true_bin[k] else "⚠️ 오탐",
                    "신뢰도": round(float(conf[k]), 3),
                    "Flow Duration": X_raw[idx[k], features.index("Flow Duration")]
                    if "Flow Duration" in features else None,
                })

        tp = int((pred_bin[:e] & true_bin[:e]).sum())
        fp = int((pred_bin[:e] & (1 - true_bin[:e])).sum())
        draw_live_metrics(ph, e, int(pred_bin[:e].sum()), int(true_bin[:e].sum()), tp, fp)
        show_status(ph["status"], pb, names[s:e])
        ph["chart"].line_chart(pd.DataFrame(timeline), color=[BLUE, RED], height=260,
                               x_label="시간 (틱)", y_label="플로우 수")
        ph["log"].dataframe(pd.DataFrame(alerts_log[-12:][::-1]), width="stretch",
                            hide_index=True)
        if delay:
            time.sleep(delay)

    rows = []
    for i, c in enumerate(classes):
        m = y_true == i
        if not m.any():
            continue
        rows.append({"실제 클래스": c, "플로우 수": int(m.sum()),
                     "공격으로 판정": f"{pred_bin[m].mean():.1%}",
                     "의미": "오탐률" if i == 0 else "탐지율"})
    with ph["final"].container():
        st.subheader("시나리오 결과")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 제로데이 대결 탭
# ---------------------------------------------------------------------------
def zeroday_sides(attack):
    return [("rf", f"Random Forest ({attack} 학습 안 함)"),
            ("hybrid", f"RF + AE 하이브리드 ({attack} 학습 안 함)")]


def zeroday_placeholders(attack):
    st.markdown(
        f"두 모델 모두 **{attack} 공격을 학습 데이터에서 완전히 뺀 상태**로 학습했습니다 "
        f"(처음 보는 공격 = 제로데이). 오른쪽은 같은 RF에 **정상 트래픽만 학습한 Autoencoder**를 "
        f"더해, 둘 중 하나라도 이상하다고 하면 경보합니다 "
        f"(AE 임계값: 검증 정상 오차 {config.HYBRID_AE_PERCENTILE:g} 백분위).")
    phs = []
    for col, (_, title) in zip(st.columns(2), zeroday_sides(attack)):
        with col:
            st.markdown(f"#### {title}")
            m_cols = st.columns(3)
            phs.append({"metrics": [c.empty() for c in m_cols], "status": st.empty(),
                        "chart": st.empty()})
    final = st.empty()
    return phs, final


def draw_zd_metrics(ph, attack, n_att, caught, fp):
    ph["metrics"][0].metric(f"{attack} 탐지율", f"{caught / n_att:.1%}" if n_att else "-")
    ph["metrics"][1].metric("놓친 공격", f"{n_att - caught:,}")
    ph["metrics"][2].metric("오탐", f"{fp:,}")


def run_zeroday(phs, final, data, attack, n_total, batch, delay, seed):
    X, y, _, meta = data
    classes = meta["classes"]
    idx = build_scenario(y, classes, f"{attack} 공격 발생", n_total, seed)
    y_true = y[idx]
    is_att, is_benign = y_true == classes.index(attack), y_true == 0
    path = str(zeroday_rf_path(attack))
    runs = []
    for name, title in zeroday_sides(attack):
        res = get_detector(name, path).predict(X[idx])
        runs.append((title, res["pred_bin"], pred_names(res, classes)))

    timelines = [[] for _ in runs]
    n_ticks = int(np.ceil(len(idx) / batch))
    for t in range(n_ticks):
        s, e = t * batch, min((t + 1) * batch, len(idx))
        for ph, tl, (_, pred_bin, names) in zip(phs, timelines, runs):
            pb = pred_bin[s:e]
            tl.append({"정상 판정": int((pb == 0).sum()), "공격 판정": int(pb.sum())})
            draw_zd_metrics(ph, attack, int(is_att[:e].sum()),
                            int(pred_bin[:e][is_att[:e]].sum()),
                            int(pred_bin[:e][is_benign[:e]].sum()))
            show_status(ph["status"], pb, names[s:e])
            ph["chart"].line_chart(pd.DataFrame(tl), color=[BLUE, RED], height=240,
                                   x_label="시간 (틱)", y_label="플로우 수")
        if delay:
            time.sleep(delay)

    rows = [{"모델": title, f"{attack} 탐지율": f"{pred_bin[is_att].mean():.1%}",
             "오탐률 (정상 중 경보)": f"{pred_bin[is_benign].mean():.2%}",
             "AE가 추가로 잡은 공격": "-" if k == 0 else
             f"{int((pred_bin & ~runs[0][1].astype(bool))[is_att].sum()):,}건"}
            for k, (title, pred_bin, _) in enumerate(runs)]
    with final.container():
        st.subheader("대결 결과")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("같은 결과를 test 세트 전체로 잰 수치는 results/zeroday_experiment/summary.md 에 "
                   "있습니다.")


# ---------------------------------------------------------------------------
def show_figures(fig_dir):
    figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            col.image(str(f), width="stretch")
    return bool(figs)


def main():
    st.title("🛡️ 딥러닝 기반 네트워크 침입 탐지 데모")
    st.caption("CIC-IDS2017 테스트 세트(학습에 사용하지 않은 플로우)를 실시간으로 재생합니다.")

    if not (config.PROCESSED_DIR / "dataset.npz").exists() or not available_models():
        st.error("전처리 데이터나 학습된 모델이 없습니다. README 순서대로 학습을 먼저 실행하세요.")
        st.stop()

    data = get_test_data()
    classes = data[3]["classes"]
    attacks = [c for c in classes if c != "Benign"]
    zd_attacks = [a for a in attacks if zeroday_rf_path(a).exists()]

    with st.sidebar:
        st.header("설정")
        models = available_models()
        model_name = st.selectbox("탐지 모델", models, format_func=lambda m: MODEL_LABELS[m])
        scen_opts = ["랜덤 혼합"] + [f"{a} 공격 발생" for a in attacks]
        if {"PortScan", "BruteForce", "DoS"} <= set(classes):
            scen_opts.insert(1, "다단계 공격 (PortScan → BruteForce → DoS)")
        scenario = st.selectbox("시나리오", scen_opts, index=1 if len(scen_opts) > 1 else 0)
        n_total = st.slider("총 플로우 수", 500, 10000, 3000, step=500)
        batch = st.slider("틱당 플로우 수", 10, 500, 100, step=10)
        delay = st.slider("틱 간격 (초)", 0.0, 1.0, 0.15, step=0.05)
        seed = int(st.number_input("랜덤 시드", value=0, step=1))
        start = st.button("▶ 탐지 시작", type="primary", width="stretch")
        if model_name == "ae":
            st.info("Autoencoder는 정상만 학습했기 때문에 공격 '유형'은 모르고 "
                    "'이상(Attack)' 여부만 판단합니다.")
        if model_name == "hybrid":
            st.info("RF와 Autoencoder 중 하나라도 공격이라고 하면 경보합니다. "
                    "AE만 경보한 플로우는 유형을 모르므로 'Attack (유형 모름)'으로 표시됩니다.")
        st.caption("총 플로우 수, 틱 설정, 시드는 '제로데이 대결' 탭에도 똑같이 적용됩니다.")

    tab_live, tab_zd, tab_results = st.tabs(["실시간 탐지", "제로데이 대결", "모델 성능 결과"])

    with tab_results:
        summary = config.RESULTS_DIR / "metrics_summary.csv"
        if summary.exists():
            st.dataframe(pd.read_csv(summary).round(4), width="stretch", hide_index=True)
        if not show_figures(config.FIG_DIR):
            st.info("`python -m src.evaluate` 를 실행하면 그래프가 여기에 표시됩니다.")
        for title, sub in [("제로데이 실험", "zeroday_experiment"), ("포트 실험", "port_experiment")]:
            fig_dir = config.RESULTS_DIR / sub / "figures"
            if fig_dir.exists():
                st.subheader(title)
                show_figures(fig_dir)

    with tab_zd:
        if not zd_attacks:
            st.info("`python -m src.exp_zeroday` 를 실행하면 이 탭을 쓸 수 있습니다.")
            zd_start = False
        else:
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            zd_attack = c1.selectbox("처음 보는 공격 (학습에서 뺀 공격)", zd_attacks,
                                     index=zd_attacks.index("DoS") if "DoS" in zd_attacks else 0)
            zd_start = c2.button("▶ 대결 시작", type="primary", width="stretch")
            zd_phs, zd_final = zeroday_placeholders(zd_attack)
            for ph in zd_phs:
                draw_zd_metrics(ph, zd_attack, 0, 0, 0)

    with tab_live:
        live_ph = live_placeholders()
        draw_live_metrics(live_ph, 0, 0, 0, 0, 0)
        if not start:
            live_ph["status"].info("왼쪽에서 모델과 시나리오를 고르고 **▶ 탐지 시작**을 누르세요.")

    if start:
        run_live(live_ph, data, model_name, scenario, n_total, batch, delay, seed)
    elif zd_start:
        run_zeroday(zd_phs, zd_final, data, zd_attack, n_total, batch, delay, seed)


main()
