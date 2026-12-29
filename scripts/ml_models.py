"""
排列5 机器学习与深度学习模型：XGBoost / LSTM / Transformer

设计原则：
- 严格防穿越：回测窗口的 100 期只使用回测起点之前的历史训练（zero data leakage）；
  最新待开奖期使用全部历史重新训练。
- CPU 友好：在 GitHub Actions ubuntu-latest 上总耗时约 20~35 秒。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


def _extract_feature(digits_arr: np.ndarray, idx: int, pos: int) -> np.ndarray:
    """为第 idx 期（目标为 digits_arr[idx, pos]）构造严格基于 [0..idx-1] 的特征向量。"""
    feats: List[float] = []
    # 最近 5 期全部 5 位（25 维）
    for lag in range(1, 6):
        row = digits_arr[idx - lag]
        feats.extend(row.tolist())

    # 当前位置最近 30 期频率（10 维）与当前遗漏（10 维）
    w_start = max(0, idx - 30)
    recent_col = digits_arr[w_start:idx, pos]
    n_rec = max(1, len(recent_col))
    counts = np.bincount(recent_col, minlength=10) / n_rec
    feats.extend(counts.tolist())

    gap_start = max(0, idx - 60)
    gap_col = digits_arr[gap_start:idx, pos]
    g_len = len(gap_col)
    for d in range(10):
        found = g_len
        for step in range(1, g_len + 1):
            if gap_col[g_len - step] == d:
                found = step - 1
                break
        feats.append(min(found, 50) / 50.0)

    # 上期和值、跨度、奇数个数（3 维）
    prev = digits_arr[idx - 1]
    feats.append(float(prev.sum()) / 45.0)
    feats.append(float(prev.max() - prev.min()) / 9.0)
    feats.append(float((prev % 2).sum()) / 5.0)
    return np.asarray(feats, dtype=np.float32)


class XGBoostPai5:
    def __init__(self, max_samples: int = 2500):
        self.max_samples = max_samples
        self.models: List[Optional[object]] = [None] * 5

    def fit(self, history: List[Dict]) -> "XGBoostPai5":
        if xgb is None or len(history) < 60:
            return self
        arr = np.asarray([r["digits"] for r in history], dtype=np.int64)
        n = len(arr)
        start = max(30, n - self.max_samples)
        idxs = range(start, n)
        for pos in range(5):
            X = np.stack([_extract_feature(arr, i, pos) for i in idxs], axis=0)
            y = arr[start:n, pos]
            dtrain = xgb.DMatrix(X, label=y)
            params = {
                "objective": "multi:softprob",
                "num_class": 10,
                "max_depth": 3,
                "eta": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "eval_metric": "mlogloss",
                "seed": 42 + pos,
                "verbosity": 0,
                "nthread": 4,
            }
            booster = xgb.train(params, dtrain, num_boost_round=40)
            self.models[pos] = booster
        return self

    def predict(self, past_history: List[Dict]) -> List[int]:
        if xgb is None or any(m is None for m in self.models) or len(past_history) < 30:
            return [0, 0, 0, 0, 0]
        arr = np.asarray([r["digits"] for r in past_history[-70:]], dtype=np.int64)
        pad = np.zeros((1, 5), dtype=np.int64)
        arr_pad = np.vstack([arr, pad])
        idx = len(arr_pad) - 1
        out: List[int] = []
        for pos in range(5):
            x = _extract_feature(arr_pad, idx, pos).reshape(1, -1)
            probs = self.models[pos].predict(xgb.DMatrix(x))[0]
            out.append(int(np.argmax(probs)))
        return out


if torch is not None:
    class _Pai5LSTMNet(nn.Module):
        def __init__(self, emb_dim: int = 8, hidden_dim: int = 48):
            super().__init__()
            self.emb = nn.Embedding(10, emb_dim)
            self.lstm = nn.LSTM(emb_dim * 5, hidden_dim, num_layers=1, batch_first=True)
            self.heads = nn.ModuleList([nn.Linear(hidden_dim, 10) for _ in range(5)])

        def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
            # x: (B, T, 5)
            b, t, _ = x.shape
            e = self.emb(x).reshape(b, t, -1)
            out, _ = self.lstm(e)
            h = out[:, -1, :]
            return [head(h) for head in self.heads]


    class _Pai5TransformerNet(nn.Module):
        def __init__(self, seq_len: int = 15, emb_dim: int = 8):
            super().__init__()
            d_model = emb_dim * 5  # 40
            self.emb = nn.Embedding(10, emb_dim)
            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=96,
                dropout=0.1,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.heads = nn.ModuleList([nn.Linear(d_model, 10) for _ in range(5)])

        def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
            b, t, _ = x.shape
            e = self.emb(x).reshape(b, t, -1) + self.pos_emb[:, :t, :]
            out = self.encoder(e)
            h = out[:, -1, :]
            return [head(h) for head in self.heads]


class _TorchSeqWrapper:
    def __init__(self, arch: str, seq_len: int = 15, max_samples: int = 3000, epochs: int = 8):
        self.arch = arch
        self.seq_len = seq_len
        self.max_samples = max_samples
        self.epochs = epochs
        self.net = None

    def fit(self, history: List[Dict]) -> "_TorchSeqWrapper":
        if torch is None or len(history) < self.seq_len + 20:
            return self
        torch.manual_seed(42 if self.arch == "lstm" else 137)
        arr = np.asarray([r["digits"] for r in history], dtype=np.int64)
        n = len(arr)
        start = max(self.seq_len, n - self.max_samples)
        X_list = [arr[i - self.seq_len : i] for i in range(start, n)]
        y_list = [arr[i] for i in range(start, n)]
        X = torch.tensor(np.asarray(X_list), dtype=torch.long)
        y = torch.tensor(np.asarray(y_list), dtype=torch.long)

        if self.arch == "lstm":
            self.net = _Pai5LSTMNet()
        else:
            self.net = _Pai5TransformerNet(seq_len=self.seq_len)

        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        bs = 128
        num = len(X)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(num)
            for b0 in range(0, num, bs):
                idx = perm[b0 : b0 + bs]
                xb, yb = X[idx], y[idx]
                opt.zero_grad()
                logits = self.net(xb)
                loss = sum(loss_fn(logits[p], yb[:, p]) for p in range(5))
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, past_history: List[Dict]) -> List[int]:
        if torch is None or self.net is None or len(past_history) < self.seq_len:
            return [0, 0, 0, 0, 0]
        seq = np.asarray([r["digits"] for r in past_history[-self.seq_len :]], dtype=np.int64)
        x = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits = self.net(x)
            return [int(torch.argmax(logits[p], dim=-1).item()) for p in range(5)]


def fit_ml_bundle(train_history: List[Dict]) -> Dict[str, object]:
    """在给定训练历史（严格截止到测试期之前）上训练 XGBoost / LSTM / Transformer。"""
    bundle: Dict[str, object] = {}
    if xgb is not None:
        print(f"训练 XGBoost（{len(train_history)} 期）...")
        bundle["xgboost"] = XGBoostPai5().fit(train_history)
    if torch is not None:
        print(f"训练 LSTM（{len(train_history)} 期）...")
        bundle["lstm"] = _TorchSeqWrapper("lstm").fit(train_history)
        print(f"训练 Transformer（{len(train_history)} 期）...")
        bundle["transformer"] = _TorchSeqWrapper("transformer").fit(train_history)
    return bundle
