# -*- coding: utf-8 -*-
"""实验公共工具：路径、绘图、结果清单管理。"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")           # 使用无界面后端，便于批量保存实验结果截图
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = BASE_DIR / "images"
RESULT_DIR = BASE_DIR / "results"
MANIFEST = RESULT_DIR / "manifest.json"

# matplotlib 中文显示设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def ensure_dirs() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def read_color(path: Path | str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return img


def read_gray(path: Path | str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return img


def source_color() -> np.ndarray:
    return read_color(IMAGE_DIR / "source.jpg")


def source_gray() -> np.ndarray:
    return read_gray(IMAGE_DIR / "source.jpg")


def bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """将任意范围的图像线性拉伸到 0~255，便于显示。"""
    img = np.asarray(img, dtype=np.float64)
    lo, hi = float(np.min(img)), float(np.max(img))
    if hi - lo < 1e-12:
        return np.zeros_like(img, dtype=np.uint8)
    return np.uint8(np.clip((img - lo) / (hi - lo) * 255.0, 0, 255))


def save_fig(fig: plt.Figure, exp_no: int, filename: str) -> Path:
    ensure_dirs()
    out_dir = RESULT_DIR / f"实验{exp_no}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def show_grid(
    images,
    titles,
    exp_no: int,
    filename: str,
    cols: int | None = None,
    cmap: str | None = None,
    figsize: tuple[float, float] | None = None,
    suptitle: str | None = None,
) -> Path:
    """将多幅图像按网格显示并保存为一张结果截图。"""
    n = len(images)
    cols = cols or n
    rows = math.ceil(n / cols)
    if figsize is None:
        figsize = (4.0 * cols, 3.2 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax, img, title in zip(axes, images, titles):
        if img.ndim == 2:
            ax.imshow(img, cmap=cmap or "gray", vmin=0, vmax=255)
        else:
            ax.imshow(bgr2rgb(img))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout()
    return save_fig(fig, exp_no, filename)


def reset_results(exp_no: int) -> None:
    """清空某一实验的结果目录与清单条目，保证重复运行时结果不混杂。"""
    ensure_dirs()
    out_dir = RESULT_DIR / f"实验{exp_no}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    entries = load_manifest()
    entries = [e for e in entries if int(e.get("exp", -1)) != exp_no]
    save_manifest(entries)


def load_manifest() -> list[dict]:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def save_manifest(entries: list[dict]) -> None:
    MANIFEST.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def log_result(exp_no: int, caption: str, path: Path, note: str = "") -> None:
    entries = load_manifest()
    entries.append(
        {
            "exp": exp_no,
            "caption": caption,
            "path": Path(path).as_posix(),
            "note": note,
        }
    )
    save_manifest(entries)


# ---------------------------------------------------------------------------
# 插值工具：反向映射 + 最近邻 / 双线性
# ---------------------------------------------------------------------------
def bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """在浮点坐标 (x, y) 处对图像进行双线性采样，越界像素返回 0。

    img: H×W 或 H×W×C
    x, y: 与输出尺寸相同的二维数组，x 为列坐标，y 为行坐标
    """
    h, w = img.shape[:2]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1, y1 = x0 + 1, y0 + 1
    wx = x - x0
    wy = y - y0

    valid = (x0 >= 0) & (x0 < w) & (y0 >= 0) & (y0 < h)

    def get(xx, yy):
        xx_c = np.clip(xx, 0, w - 1)
        yy_c = np.clip(yy, 0, h - 1)
        return img[yy_c, xx_c]

    q00, q01 = get(x0, y0), get(x1, y0)
    q10, q11 = get(x0, y1), get(x1, y1)
    if img.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
        valid = valid[..., None]
    out = (
        (1 - wx) * (1 - wy) * q00
        + wx * (1 - wy) * q01
        + (1 - wx) * wy * q10
        + wx * wy * q11
    )
    out = np.where(valid, out, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def nearest_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """在浮点坐标 (x, y) 处对图像进行最近邻采样，越界像素返回 0。"""
    h, w = img.shape[:2]
    xi = np.rint(x).astype(np.int64)
    yi = np.rint(y).astype(np.int64)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi_c = np.clip(xi, 0, w - 1)
    yi_c = np.clip(yi, 0, h - 1)
    out = img[yi_c, xi_c]
    if img.ndim == 3:
        valid = valid[..., None]
    return np.where(valid, out, 0).astype(np.uint8)
