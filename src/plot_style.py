"""발표 슬라이드용 그래프 스타일 (밝은 배경, 색약 친화 팔레트)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import config  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CRITICAL = "#d03b3b"

# 범주형 팔레트: 이 순서대로 고정 할당 (순서 자체가 색약 구분성을 보장)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

MODEL_ORDER = ["rf", "mlp", "cnn", "ae"]
MODEL_LABELS = {"rf": "Random Forest", "mlp": "MLP", "cnn": "1D-CNN", "ae": "Autoencoder"}
MODEL_COLORS = dict(zip(MODEL_ORDER, SERIES))
MODEL_MARKERS = {"rf": "o", "mlp": "s", "cnn": "^", "ae": "D"}   # 색 외의 보조 구분

BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def apply():
    # WSL(Ubuntu)에서 실행하면 Segoe UI가 없으므로 Windows 글꼴 폴더에서 불러온다
    from pathlib import Path
    from matplotlib import font_manager
    for f in Path("/mnt/c/Windows/Fonts").glob("segoeui*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 10,
        "legend.frameon": False, "lines.linewidth": 2,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save(fig, name: str):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)
    print(f"  figures/{name}")
