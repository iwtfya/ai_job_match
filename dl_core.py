"""local_matcher 深度学习核心：MLP 回归器与模型存取。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

CLASS_NAMES = ["匹配度偏低", "部分匹配", "基本匹配", "高度匹配"]
NUM_CLASSES = len(CLASS_NAMES)


def score_to_label(score: float) -> int:
    s = float(score)
    if s > 85:
        return 3
    if s > 70:
        return 2
    if s > 50:
        return 1
    return 0


def label_to_score_center(label: int) -> float:
    return [35.0, 58.0, 76.0, 88.0][int(label)]


@dataclass
class DLModelConfig:
    model_name: str = "ResumeMatchRegressor"
    hidden_dim: int = 128
    dropout: float = 0.45
    input_dim: int = 56
    blend_rule_weight: float = 0.35


class ResumeMatchRegressor(nn.Module):
    """匹配度回归 MLP，输出 0~100 分。"""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        h2 = max(hidden_dim // 2, 32)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, h2),
            nn.LayerNorm(h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1) * 100.0


def create_model(input_dim: int, cfg: DLModelConfig) -> ResumeMatchRegressor:
    return ResumeMatchRegressor(input_dim, cfg.hidden_dim, cfg.dropout)


def predict_scores(model: nn.Module, features, device: str = "cpu") -> list[float]:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(features, dtype=torch.float32, device=device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        pred = model(x).cpu().numpy()
    return [float(v) for v in pred]


def save_model_bundle(
    path: Path,
    model: nn.Module,
    cfg: DLModelConfig,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "dl_config": cfg.__dict__,
        "model_type": "regressor",
        **(extra or {}),
    }
    torch.save(payload, path)


def load_model_bundle(path: Path, device: str = "cpu") -> tuple[ResumeMatchRegressor, DLModelConfig, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg_dict = payload.get("dl_config") or payload.get("config") or {}
    cfg = DLModelConfig(
        model_name=cfg_dict.get("model_name", "ResumeMatchRegressor"),
        hidden_dim=int(cfg_dict.get("hidden_dim", 128)),
        dropout=float(cfg_dict.get("dropout", 0.45)),
        input_dim=int(payload.get("input_dim") or cfg_dict.get("input_dim", 56)),
        blend_rule_weight=float(cfg_dict.get("blend_rule_weight", 0.35)),
    )
    model = create_model(cfg.input_dim, cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    meta = {k: v for k, v in payload.items() if k not in ("model_state_dict", "dl_config", "config")}
    return model, cfg, meta
