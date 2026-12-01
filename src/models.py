"""딥러닝 모델: MLP, 1D-CNN, Autoencoder, FT-Transformer."""
import torch
from torch import nn


class MLP(nn.Module):
    """플로우 피처 벡터를 그대로 입력하는 기본 모델."""

    def __init__(self, n_features: int, n_classes: int, hidden=(256, 128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """피처 벡터를 길이 F의 1채널 시퀀스로 보고, 인접 피처 간 국소 패턴을 합성곱으로 학습."""

    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class AutoEncoder(nn.Module):
    """정상 트래픽만 학습. 복원이 잘 안 되는(재구성 오차가 큰) 플로우 = 이상(공격)."""

    def __init__(self, n_features: int, bottleneck: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_features),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class FTTransformer(nn.Module):
    """FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data").

    피처 하나하나를 d차원 토큰으로 만들고(x_j * W_j + b_j), 맨 앞에 [CLS] 토큰을 붙여
    Transformer 인코더(pre-norm, self-attention)에 넣는다. [CLS] 출력으로 분류한다.
    self-attention이 '어떤 피처 조합을 함께 볼지'를 샘플마다 스스로 고른다.
    기본값은 논문의 기본 설정(d=192, 3층, 8헤드, FFN 4/3배 ReGLU, attention dropout 0.2).
    """

    def __init__(self, n_features: int, n_classes: int, d: int = 192, layers: int = 3,
                 heads: int = 8, attn_dropout: float = 0.2, ffn_dropout: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d))
        self.bias = nn.Parameter(torch.empty(n_features, d))
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        for p in (self.weight, self.bias, self.cls):
            nn.init.uniform_(p, -d ** -0.5, d ** -0.5)
        self.blocks = nn.ModuleList(
            _FTBlock(d, heads, attn_dropout, ffn_dropout, first=(i == 0)) for i in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_classes))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.weight + self.bias            # (B, F, d)
        h = torch.cat([self.cls.expand(len(x), -1, -1), tok], dim=1)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h[:, 0])


class _FTBlock(nn.Module):
    def __init__(self, d, heads, attn_dropout, ffn_dropout, first):
        super().__init__()
        self.norm1 = nn.Identity() if first else nn.LayerNorm(d)   # 첫 층은 입력 정규화 생략 (논문)
        self.attn = nn.MultiheadAttention(d, heads, dropout=attn_dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        hidden = int(d * 4 / 3)
        self.ff_in = nn.Linear(d, 2 * hidden)                      # ReGLU
        self.ff_out = nn.Linear(hidden, d)
        self.drop = nn.Dropout(ffn_dropout)

    def forward(self, h):
        a = self.norm1(h)
        h = h + self.attn(a, a, a, need_weights=False)[0]
        u, v = self.ff_in(self.norm2(h)).chunk(2, dim=-1)
        return h + self.ff_out(self.drop(u * torch.relu(v)))


def build_model(name: str, n_features: int, n_classes: int) -> nn.Module:
    if name == "mlp":
        return MLP(n_features, n_classes)
    if name == "cnn":
        return CNN1D(n_features, n_classes)
    if name == "ft":
        return FTTransformer(n_features, n_classes)
    raise ValueError(f"알 수 없는 모델: {name}")


# 아래 두 함수는 모델이 올라가 있는 장치(CPU/GPU)에서 계산하고 결과는 numpy로 돌려준다.
@torch.no_grad()
def predict_proba(model: nn.Module, X, batch_size: int = 8192):
    model.eval()
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def reconstruction_error(model: AutoEncoder, X, batch_size: int = 8192):
    model.eval()
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(((model(xb) - xb) ** 2).mean(dim=1).cpu())
    return torch.cat(out).numpy()
