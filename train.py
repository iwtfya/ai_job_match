"""
local_matcher 深度学习训练脚本
数据：training_samples.json + train.json | 输出：models/ 权重 + results/ 曲线与报告
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset

from dl_core import (
    CLASS_NAMES,
    DLModelConfig,
    NUM_CLASSES,
    create_model,
    save_model_bundle,
    score_to_label,
)
from local_matcher import LocalCareerMatcher, _save_pickle

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.json"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

OUTPUT_FIGURES = [
    "loss_curve.png",
    "mae_curve.png",
    "r2_curve.png",
    "accuracy_curve.png",
    "f1_curve.png",
    "loss_gap_curve.png",
    "learning_rate_curve.png",
    "metrics_dashboard.png",
    "score_scatter.png",
    "score_error_histogram.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "roc_curve.png",
    "pr_curve.png",
    "class_distribution.png",
    "per_class_f1_bar.png",
    "project_flowchart.png",
]


@dataclass
class TrainConfig:
    model_name: str = "ResumeMatchRegressor"
    epochs: int = 80
    batch_size: int = 8
    learning_rate: float = 5e-4
    weight_decay: float = 1e-3
    hidden_dim: int = 128
    dropout: float = 0.45
    blend_rule_weight: float = 0.35
    max_tfidf_features: int = 256
    max_tfidf_extra: int = 40
    val_ratio: float = 0.2
    early_stop_patience: int = 12
    random_seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class ScoreDataset(Dataset):
    def __init__(self, scores: list[float], features: np.ndarray):
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, idx):
        return self.features[idx], self.scores[idx]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_samples_from_matcher(samples: list[dict] | None = None) -> list[dict]:
    matcher = LocalCareerMatcher()
    data = samples if samples is not None else matcher._load_training_samples()
    for item in data:
        if "label" not in item:
            item["label"] = score_to_label(float(item.get("score", 0)))
    return data


def _derived_cls_metrics(y_true_scores: np.ndarray, y_pred_scores: np.ndarray) -> dict[str, float]:
    y_true = np.array([score_to_label(s) for s in y_true_scores])
    y_pred = np.array([score_to_label(s) for s in y_pred_scores])
    return {
        "acc": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "prec": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "rec": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_pred, all_true = [], []

    for features, scores in loader:
        features, scores = features.to(device), scores.to(device)
        if train:
            optimizer.zero_grad()
        pred = model(features)
        loss = criterion(pred, scores)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * scores.size(0)
        all_pred.extend(pred.detach().cpu().numpy())
        all_true.extend(scores.cpu().numpy())

    n = max(len(all_true), 1)
    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0
    cls_m = _derived_cls_metrics(y_true, y_pred)
    return total_loss / n, {"mae": mae, "rmse": rmse, "r2": r2, **cls_m}, y_true, y_pred


def _plot_line(epochs, history, key_train, key_val, ylabel, title, filename):
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history[key_train], "b-o", label=f"训练{ylabel}", markersize=3, linewidth=1.5)
    plt.plot(epochs, history[key_val], "r-s", label=f"验证{ylabel}", markersize=3, linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close()


def plot_all_curves(history: dict):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    _plot_line(epochs, history, "train_loss", "val_loss", "MSE Loss", "local_matcher 训练/验证 损失曲线", "loss_curve.png")
    _plot_line(epochs, history, "train_mae", "val_mae", "MAE", "local_matcher 训练/验证 MAE 曲线", "mae_curve.png")
    _plot_line(epochs, history, "train_r2", "val_r2", "R²", "local_matcher 训练/验证 R² 曲线", "r2_curve.png")
    _plot_line(epochs, history, "train_acc", "val_acc", "Accuracy", "local_matcher 派生分类准确率曲线", "accuracy_curve.png")
    _plot_line(epochs, history, "train_f1", "val_f1", "F1", "local_matcher 派生分类 F1 曲线", "f1_curve.png")

    loss_gap = [v - t for t, v in zip(history["train_loss"], history["val_loss"])]
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, loss_gap, "m-^", label="验证损失 − 训练损失", markersize=3)
    plt.axhline(0, color="k", linestyle="--", linewidth=0.8)
    plt.xlabel("Epoch")
    plt.ylabel("Loss Gap")
    plt.title("local_matcher 损失差曲线（过拟合监测）")
    plt.legend()
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_gap_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["lr"], "g-h", label="学习率 η", markersize=3)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("local_matcher 学习率衰减曲线")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_rate_curve.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(epochs, history["train_loss"], "b-", label="train")
    axes[0, 0].plot(epochs, history["val_loss"], "r-", label="val")
    axes[0, 0].set_title("MSE Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, history["train_mae"], "b-", label="train")
    axes[0, 1].plot(epochs, history["val_mae"], "r-", label="val")
    axes[0, 1].set_title("MAE")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, history["train_r2"], "b-", label="train")
    axes[1, 0].plot(epochs, history["val_r2"], "r-", label="val")
    axes[1, 0].set_title("R²")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, history["val_f1"], "r-")
    axes[1, 1].set_title("Val F1 (derived)")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("local_matcher 深度学习训练 Dashboard", fontsize=14)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "metrics_dashboard.png", dpi=160)
    plt.close()


def plot_score_scatter(y_true, y_pred, save_path: Path):
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.75, c="#0984e3", edgecolors="white")
    lims = [0, 100]
    plt.plot(lims, lims, "k--", lw=1)
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel("真实匹配度分数")
    plt.ylabel("模型预测分数")
    plt.title("local_matcher 验证集：预测 vs 真实分数")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_score_error_histogram(y_true, y_pred, save_path: Path):
    err = y_pred - y_true
    plt.figure(figsize=(8, 5))
    plt.hist(err, bins=15, color="#6c5ce7", edgecolor="white", alpha=0.85)
    plt.xlabel("预测误差（预测 − 真实）")
    plt.ylabel("样本数")
    plt.title("local_matcher 验证集分数误差分布")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path: Path, normalize: bool = False):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    if normalize:
        cm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fmt, title = ".2f", "local_matcher 派生归一化混淆矩阵"
    else:
        fmt, title = "d", "local_matcher 派生混淆矩阵"
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="YlGnBu", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_roc_curve(y_true_labels, y_prob, save_path: Path):
    y_bin = label_binarize(y_true_labels, classes=list(range(NUM_CLASSES)))
    plt.figure(figsize=(8, 6))
    for c in range(NUM_CLASSES):
        if y_bin[:, c].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, c], y_prob[:, c])
        try:
            auc_v = roc_auc_score(y_bin[:, c], y_prob[:, c])
            lbl = f"{CLASS_NAMES[c]} (AUC={auc_v:.3f})"
        except ValueError:
            lbl = CLASS_NAMES[c]
        plt.plot(fpr, tpr, lw=2, label=lbl)
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("local_matcher 派生 ROC 曲线")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_pr_curve(y_true_labels, y_prob, save_path: Path):
    y_bin = label_binarize(y_true_labels, classes=list(range(NUM_CLASSES)))
    plt.figure(figsize=(8, 6))
    for c in range(NUM_CLASSES):
        if y_bin[:, c].sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_bin[:, c], y_prob[:, c])
        try:
            ap = auc(rec, prec)
            lbl = f"{CLASS_NAMES[c]} (AP={ap:.3f})"
        except ValueError:
            lbl = CLASS_NAMES[c]
        plt.plot(rec, prec, lw=2, label=lbl)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("local_matcher 派生 PR 曲线")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_class_distribution(labels: list[int], save_path: Path):
    counts = [labels.count(i) for i in range(NUM_CLASSES)]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(CLASS_NAMES, counts, color=["#e17055", "#fdcb6e", "#74b9ff", "#00b894"])
    for b, c in zip(bars, counts):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, str(c), ha="center")
    plt.ylabel("样本数")
    plt.title("local_matcher 训练集类别分布")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_per_class_f1(y_true, y_pred, save_path: Path):
    f1s = f1_score(y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
    plt.figure(figsize=(8, 5))
    plt.bar(CLASS_NAMES, f1s, color="#0984e3")
    for i, v in enumerate(f1s):
        plt.text(i, v + 0.02, f"{v:.2f}", ha="center")
    plt.ylim(0, 1.05)
    plt.ylabel("F1")
    plt.title("local_matcher 各类别派生 F1（验证集）")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_project_flowchart(save_path: Path):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, color="#dfe6e9"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
            linewidth=1.5, edgecolor="#2d3436", facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#636e72", lw=1.8))

    ax.text(7, 9.5, "Career Sync — local_matcher 深度学习流程", ha="center", fontsize=14, fontweight="bold")
    box(5.5, 8.2, 3, 0.9, "data/train.json\n+ training_samples.json", "#ffeaa7")
    arrow(7, 8.2, 7, 7.5)
    box(4.8, 6.5, 4.4, 0.9, "train.py 特征工程\n规则16维 + TF-IDF", "#81ecec")
    arrow(7, 6.5, 7, 5.8)
    box(4.5, 4.9, 5, 1.0, "ResumeMatchRegressor (PyTorch MLP)\nMSE 回归 0~100 分", "#74b9ff")
    arrow(7, 4.9, 3.5, 4.0)
    arrow(7, 4.9, 10.5, 4.0)
    box(0.8, 3.0, 5, 0.9, "models/best_model.pth\ntfidf.pkl", "#55efc4")
    box(8.2, 3.0, 5, 0.9, "results/ 曲线 + REPORT.md", "#fd79a8")
    arrow(3.3, 3.0, 3.3, 2.0)
    box(1.5, 1.0, 3.6, 0.8, "local_matcher.py\napp.py 在线推理", "#fab1a0")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


def save_flowchart_mermaid(save_path: Path):
    content = """# local_matcher 深度学习流程 (Mermaid)

```mermaid
flowchart TB
    A[training_samples.json + train.json] --> B[train.py 特征提取]
    B --> C[规则特征 16维 + TF-IDF 40维]
    C --> D[ResumeMatchRegressor MLP]
    D --> E[MSE 回归训练]
    E --> F[models/best_model.pth]
    E --> G[models/tfidf.pkl]
    E --> H[results 训练曲线与报告]
    F --> I[local_matcher.py 在线推理]
    G --> I
    I --> J[engine.py → app.py 主页展示]
```
"""
    save_path.write_text(content, encoding="utf-8")


def analyze_curves(history: dict) -> str:
    lines = [
        f"- **损失曲线**：最终验证 MSE={history['val_loss'][-1]:.4f}，"
        f"MAE={history['val_mae'][-1]:.2f} 分。",
        f"- **R² 曲线**：验证 R²={history['val_r2'][-1]:.4f}，越接近 1 表示回归拟合越好。",
        f"- **派生分类准确率**：由分数阈值映射四级标签，验证 Acc={history['val_acc'][-1]*100:.1f}%。",
        f"- **早停**：以验证 MAE 为准，避免过拟合。",
        "- **score_scatter.png**：预测 vs 真实散点图，越贴近对角线越好。",
    ]
    gap = history["val_loss"][-1] - history["train_loss"][-1]
    if gap > 0.5:
        lines.append("- **过拟合提示**：验证损失高于训练损失，可增加 dropout 或样本量。")
    return "\n".join(lines)


def generate_report(cfg, history, metrics, analysis, input_dim) -> str:
    fig_table = "\n".join(f"| `{f}` | ✓ |" for f in OUTPUT_FIGURES)
    return f"""# local_matcher 深度学习训练报告

> 生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
> 本报告记录 **local_matcher 在线推理模型** 的训练过程与结果。

## 训练配置

| 参数 | 值 |
|------|-----|
| 模型 | {cfg.model_name} |
| 隐藏层 | {cfg.hidden_dim} |
| Dropout | {cfg.dropout} |
| 学习率 | {cfg.learning_rate} |
| Weight Decay | {cfg.weight_decay} |
| 批大小 | {cfg.batch_size} |
| 特征维度 | {input_dim}（规则16 + TF-IDF{cfg.max_tfidf_extra}） |
| 规则公式混合权重 | {cfg.blend_rule_weight} |
| 设备 | {cfg.device} |

## 回归指标（验证集）

| 指标 | 数值 |
|------|------|
| MAE（平均绝对误差） | {metrics["mae"]:.2f} 分 |
| RMSE | {metrics["rmse"]:.2f} 分 |
| R² | {metrics["r2"]:.4f} |
| MSE Loss | {metrics["mse"]:.4f} |

## 派生分类指标（由分数阈值映射）

| 指标 | 数值 |
|------|------|
| Accuracy | {metrics["accuracy"]*100:.2f}% |
| Balanced Accuracy | {metrics["balanced_accuracy"]*100:.2f}% |
| F1 (macro) | {metrics["f1"]*100:.2f}% |
| 最佳轮次 | 第 {metrics["best_epoch"]} 轮 |

## 模型产物

| 文件 | 用途 |
|------|------|
| `models/best_model.pth` | PyTorch MLP 权重，**local_matcher 在线加载** |
| `models/tfidf.pkl` | TF-IDF 向量化器，推理特征一致 |
| `results/*.png` | 训练过程可视化 |

## 输出图表

| 文件名 | 已生成 |
|--------|--------|
{fig_table}

![流程图](project_flowchart.png)

## 曲线分析

{analysis}

## 派生分类报告

```
{metrics.get("report_text", "")}
```

## 在线推理公式

$$\\text{{score}} = (1-w) \\cdot \\text{{MLP}}(\\mathbf{{x}}) + w \\cdot \\text{{RuleScore}}, \\quad w={cfg.blend_rule_weight}$$

其中 $\\mathbf{{x}}$ 为 16 维规则特征与 TF-IDF 拼接向量。
"""


def train_local_matcher(samples: list[dict] | None = None) -> dict:
    """训练 local_matcher 深度学习模型，写入 models/ 与 results/。"""
    cfg = TrainConfig()
    set_seed(cfg.random_seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_samples_from_matcher(samples)
    if len(samples) < 8:
        raise ValueError("训练样本不足，请先运行 python scripts/generate_train_data.py")

    resumes = [s["resume"] for s in samples]
    jds = [s["jd"] for s in samples]
    scores = [float(s["score"]) for s in samples]
    labels = [int(s["label"]) for s in samples]

    idx = np.arange(len(samples))
    train_idx, val_idx = train_test_split(
        idx, test_size=cfg.val_ratio, random_state=cfg.random_seed,
        stratify=labels if len(set(labels)) > 1 else None,
    )

    tr_res = [resumes[i] for i in train_idx]
    tr_jds = [jds[i] for i in train_idx]
    va_res = [resumes[i] for i in val_idx]
    va_jds = [jds[i] for i in val_idx]
    y_train = [scores[i] for i in train_idx]
    y_val = [scores[i] for i in val_idx]

    X_train, vectorizer = LocalCareerMatcher.build_features_batch(
        tr_res, tr_jds, fit_vectorizer=True,
        max_tfidf_extra=cfg.max_tfidf_extra,
        max_tfidf_features=cfg.max_tfidf_features,
    )
    X_val, _ = LocalCareerMatcher.build_features_batch(
        va_res, va_jds, vectorizer=vectorizer, fit_vectorizer=False,
        max_tfidf_extra=cfg.max_tfidf_extra,
        max_tfidf_features=cfg.max_tfidf_features,
    )

    _save_pickle(vectorizer, MODEL_DIR / "tfidf.pkl")

    train_loader = DataLoader(ScoreDataset(y_train, X_train), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(ScoreDataset(y_val, X_val), batch_size=cfg.batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    dl_cfg = DLModelConfig(
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        input_dim=input_dim,
        blend_rule_weight=cfg.blend_rule_weight,
    )
    model = create_model(input_dim, dl_cfg).to(cfg.device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history = {k: [] for k in [
        "train_loss", "val_loss", "train_mae", "val_mae", "train_r2", "val_r2",
        "train_acc", "val_acc", "train_f1", "val_f1", "lr",
    ]}
    best_val_mae, best_state, best_epoch = float("inf"), None, 0
    patience_left = cfg.early_stop_patience

    print("=" * 70)
    print(f"local_matcher DL | 设备: {cfg.device} | 样本: {len(samples)} | 特征: {input_dim}")
    print(f"训练/验证: {len(y_train)}/{len(y_val)}")
    print("=" * 70)

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_m, _, _ = run_epoch(model, train_loader, criterion, optimizer, cfg.device, True)
        va_loss, va_m, _, _ = run_epoch(model, val_loader, criterion, optimizer, cfg.device, False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_mae"].append(tr_m["mae"])
        history["val_mae"].append(va_m["mae"])
        history["train_r2"].append(tr_m["r2"])
        history["val_r2"].append(va_m["r2"])
        history["train_acc"].append(tr_m["acc"])
        history["val_acc"].append(va_m["acc"])
        history["train_f1"].append(tr_m["f1"])
        history["val_f1"].append(va_m["f1"])
        history["lr"].append(scheduler.get_last_lr()[0])

        print(
            f"Epoch [{epoch:03d}/{cfg.epochs}] "
            f"| TrLoss {tr_loss:.4f} VaLoss {va_loss:.4f} "
            f"| TrMAE {tr_m['mae']:.2f} VaMAE {va_m['mae']:.2f} "
            f"| VaR2 {va_m['r2']:.4f} | VaF1 {va_m['f1']:.4f}"
        )

        if va_m["mae"] <= best_val_mae:
            best_val_mae = va_m["mae"]
            best_epoch = epoch
            patience_left = cfg.early_stop_patience
            best_state = model.state_dict()
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[EarlyStop] 验证 MAE 连续 {cfg.early_stop_patience} 轮未改善，停止于 epoch {epoch}")
                break

    model.load_state_dict(best_state)
    save_model_bundle(
        MODEL_DIR / "best_model.pth",
        model,
        dl_cfg,
        extra={"input_dim": input_dim, "best_epoch": best_epoch, "best_val_mae": best_val_mae},
    )
    print(f"\n[OK] models/best_model.pth (best MAE={best_val_mae:.2f} @ epoch {best_epoch})")

    plot_all_curves(history)

    model.eval()
    preds_list, truths_list = [], []
    with torch.no_grad():
        for feat, sc in val_loader:
            pred = model(feat.to(cfg.device))
            preds_list.extend(pred.cpu().numpy())
            truths_list.extend(sc.numpy())
    y_true = np.array(truths_list)
    y_pred = np.array(preds_list)
    y_true_l = np.array([score_to_label(s) for s in y_true])
    y_pred_l = np.array([score_to_label(s) for s in y_pred])

    # softmax proxy from score distance to class centers
    centers = np.array([[35], [58], [76], [88]])
    dist = np.abs(y_pred.reshape(-1, 1) - centers.T)
    y_prob = 1.0 / (dist + 1e-6)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)

    plot_score_scatter(y_true, y_pred, RESULTS_DIR / "score_scatter.png")
    plot_score_error_histogram(y_true, y_pred, RESULTS_DIR / "score_error_histogram.png")
    plot_confusion_matrix(y_true_l, y_pred_l, RESULTS_DIR / "confusion_matrix.png")
    plot_confusion_matrix(y_true_l, y_pred_l, RESULTS_DIR / "confusion_matrix_normalized.png", normalize=True)
    plot_roc_curve(y_true_l, y_prob, RESULTS_DIR / "roc_curve.png")
    plot_pr_curve(y_true_l, y_prob, RESULTS_DIR / "pr_curve.png")
    plot_class_distribution(labels, RESULTS_DIR / "class_distribution.png")
    plot_per_class_f1(y_true_l, y_pred_l, RESULTS_DIR / "per_class_f1_bar.png")
    plot_project_flowchart(RESULTS_DIR / "project_flowchart.png")
    save_flowchart_mermaid(RESULTS_DIR / "project_flowchart.md")

    metrics = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mse": mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true_l, y_pred_l),
        "balanced_accuracy": balanced_accuracy_score(y_true_l, y_pred_l),
        "f1": f1_score(y_true_l, y_pred_l, average="macro", zero_division=0),
        "best_epoch": best_epoch,
        "report_text": classification_report(y_true_l, y_pred_l, target_names=CLASS_NAMES, zero_division=0),
    }

    report = generate_report(cfg, history, metrics, analyze_curves(history), input_dim)
    (RESULTS_DIR / "REPORT.md").write_text(report, encoding="utf-8")

    print(f"\n验证集: MAE={metrics['mae']:.2f} R2={metrics['r2']:.4f} Acc={metrics['accuracy']:.2%} F1={metrics['f1']:.2%}")
    print(f"[OK] 图表与报告 -> {RESULTS_DIR.resolve()}")

    return {
        "samples": len(samples),
        "features": input_dim,
        "best_epoch": best_epoch,
        "val_mae": metrics["mae"],
        "val_r2": metrics["r2"],
        "val_acc": metrics["accuracy"],
    }


def main():
    train_local_matcher()


if __name__ == "__main__":
    main()
