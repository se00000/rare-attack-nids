"""전체 파이프라인을 한 번에 실행.

    python run_all.py              # 실제 데이터 (data/raw/)
    python run_all.py --dummy      # 가짜 데이터로 빠른 동작 확인 (1~2분)
    python run_all.py --skip-cnn   # 시간이 없을 때 CNN 생략
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    print(f"\n{'=' * 70}\n$ python {' '.join(args)}\n{'=' * 70}", flush=True)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"-> {time.perf_counter() - t0:.0f}초", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dummy", action="store_true")
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--port-exp", action="store_true", help="마지막에 포트 실험도 실행")
    a = ap.parse_args()

    quick = ["--epochs", "3"] if a.dummy else []
    if a.dummy:
        run("tools/make_dummy_data.py")
        run("-m", "src.preprocess", "--raw-dir", "data/raw_dummy")
    else:
        run("-m", "src.preprocess")
    run("-m", "src.train_rf", *(["--trees", "30"] if a.dummy else []))
    run("-m", "src.train_nn", "--model", "mlp", *quick)
    if not a.skip_cnn:
        run("-m", "src.train_nn", "--model", "cnn", *quick)
    run("-m", "src.train_ae", *(["--epochs", "5"] if a.dummy else []))
    run("-m", "src.evaluate")
    if a.port_exp:
        run("-m", "src.exp_port", *(["--trees", "30", "--epochs", "3"] if a.dummy else []))
    print("\n완료! 데모 실행:  streamlit run app.py")


if __name__ == "__main__":
    main()
