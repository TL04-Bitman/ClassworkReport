# -*- coding: utf-8 -*-
"""实验四 图像增强：分段线性变换、非线性变换、直方图均衡、同态滤波。"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (
    log_result,
    reset_results,
    save_fig,
    show_grid,
    source_gray,
)


def piecewise_linear(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """三段线性变换：拉伸 [50,150] 灰度区间，压缩两端。"""
    xp = np.array([0, 50, 150, 255], dtype=np.float64)
    fp = np.array([0, 20, 220, 255], dtype=np.float64)
    lut = np.interp(np.arange(256), xp, fp)
    out = lut[img].astype(np.uint8)
    return out, xp, fp


def log_transform(img: np.ndarray, c: float = 45.0) -> np.ndarray:
    out = c * np.log1p(img.astype(np.float64))
    return np.uint8(np.clip(out, 0, 255))


def gamma_transform(img: np.ndarray, gamma: float, c: float = 1.0) -> np.ndarray:
    lut = np.array([c * (i / 255.0) ** gamma * 255.0 for i in range(256)])
    out = cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))
    return out


def homomorphic_filter(img: np.ndarray, d0: float = 30.0, rl: float = 0.45,
                       rh: float = 1.02, c: float = 3.0,
                       gamma: float = 0.8) -> np.ndarray:
    """同态滤波：对数域中压缩低频照明、增强高频反射，改善光照不均。

    rh 取略大于 1 的值，在增强细节的同时避免强边缘过冲；滤波后按
    0.5%~99.5% 分位拉伸，并用 gamma 调整显示亮度，减少高光溢出。
    """
    # 先取对数，把“照明 × 反射”的乘性模型转换为加性模型
    gray = np.log(np.float64(img) + 1.0)
    h, w = gray.shape
    fshift = np.fft.fftshift(np.fft.fft2(gray))

    u = np.arange(-(h // 2), h - h // 2)
    v = np.arange(-(w // 2), w - w // 2)
    vv, uu = np.meshgrid(v, u)
    d2 = uu ** 2 + vv ** 2
    # 低频增益 rl<1，高频增益 rh>1，形成同态滤波传递函数
    h_filter = (rh - rl) * (1.0 - np.exp(-c * (d2 / d0 ** 2))) + rl

    log_out = np.real(np.fft.ifft2(np.fft.ifftshift(fshift * h_filter)))
    out = np.exp(log_out) - 1.0

    lo, hi = np.percentile(out, (0.5, 99.5))
    out = np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1) ** gamma
    return np.uint8(np.clip(out * 255.0, 0, 255))


def main() -> None:
    reset_results(4)
    gray = source_gray()

    # 1. 分段线性变换
    piece, xp, fp = piecewise_linear(gray)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("原图")
    axes[0].axis("off")
    axes[1].imshow(piece, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("分段线性变换结果")
    axes[1].axis("off")
    axes[2].plot(np.arange(256), np.interp(np.arange(256), xp, fp), color="tab:blue")
    axes[2].plot(xp, fp, "ro")
    axes[2].set_title("灰度变换曲线")
    axes[2].set_xlabel("输入灰度 r")
    axes[2].set_ylabel("输出灰度 s")
    axes[2].grid(alpha=0.3)
    fig.suptitle("实验四：分段线性灰度变换", fontsize=14)
    fig.tight_layout()
    path = save_fig(fig, 4, "fig1_piecewise_linear.png")
    log_result(4, "图4-1 分段线性灰度变换", path,
               "控制点 (0,0)、(50,20)、(150,220)、(255,255)，增强中间灰度区间对比度。")

    # 2. 非线性灰度变换（对数、Gamma）
    log_img = log_transform(gray, 45.0)
    gamma_bright = gamma_transform(gray, 0.4)
    gamma_dark = gamma_transform(gray, 2.2)
    path = show_grid(
        [gray, log_img, gamma_bright, gamma_dark],
        ["原图", "对数变换 c=45", "Gamma 变换 γ=0.4（提亮）",
         "Gamma 变换 γ=2.2（压暗）"],
        4,
        "fig2_nonlinear.png",
        cols=4,
        figsize=(16, 4.0),
        suptitle="实验四：非线性灰度变换",
    )
    log_result(4, "图4-2 对数变换与 Gamma 变换", path,
               "对数变换扩展低灰度、压缩高灰度；γ<1 提亮暗部，γ>1 压暗图像。")

    # 3. 直方图均衡化
    eq = cv2.equalizeHist(gray)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("原图")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(eq, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("全局直方图均衡化")
    axes[0, 1].axis("off")
    axes[1, 0].hist(gray.ravel(), bins=256, range=(0, 256), color="gray")
    axes[1, 0].set_title("原图直方图")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 1].hist(eq.ravel(), bins=256, range=(0, 256), color="steelblue")
    axes[1, 1].set_title("均衡化后直方图")
    axes[1, 1].set_xlim(0, 255)
    fig.suptitle("实验四：直方图均衡化", fontsize=14)
    fig.tight_layout()
    path = save_fig(fig, 4, "fig3_hist_equalization.png")
    log_result(4, "图4-3 直方图均衡化及直方图对比", path,
               "均衡化后灰度分布更均匀，图像整体对比度提高。")

    # 4. 局部直方图均衡化（CLAHE）
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(7, 7))
    clahe_img = clahe.apply(gray)
    path = show_grid(
        [gray, eq, clahe_img],
        ["原图", "全局直方图均衡化", "CLAHE 局部均衡化（clip=5, 7×7）"],
        4,
        "fig4_clahe.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验四：局部直方图均衡化",
    )
    log_result(4, "图4-4 局部直方图均衡化（CLAHE）", path,
               "CLAHE 分块统计直方图并限制对比度，局部细节增强更自然，避免全局均衡的过增强。")

    # 5. 同态滤波
    homo = homomorphic_filter(gray, d0=30, rl=0.45, rh=1.02, c=3.0, gamma=0.8)
    path = show_grid(
        [gray, homo],
        ["原图", "同态滤波增强结果（rl=0.45, rh=1.02, γ=0.8）"],
        4,
        "fig5_homomorphic.png",
        cols=2,
        figsize=(10, 4.4),
        suptitle="实验四：同态滤波图像增强",
    )
    log_result(4, "图4-5 同态滤波增强", path,
               "先取对数将乘性光照模型转为加性模型，在频域用 rl=0.45、rh=1.02 的滤波器"
               "衰减低频照明、增强高频反射；最后按 0.5%~99.5% 分位拉伸并 γ=0.8 显示。"
               "rh 取略大于 1 可避免强边缘过冲，暗部层次和局部对比度得到提升，"
               "同时保持自然影调、减少高光溢出。")

    print("实验四完成，结果已保存到 results/实验四")


if __name__ == "__main__":
    main()
