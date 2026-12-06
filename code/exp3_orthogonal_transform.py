# -*- coding: utf-8 -*-
"""实验三 图像的正交变换：DFT 频谱、几何变换后的 DFT、频域滤波。"""
import cv2
import numpy as np

from common import (
    log_result,
    reset_results,
    show_grid,
    source_gray,
    to_uint8,
)


def spectrum(img: np.ndarray) -> np.ndarray:
    """计算中心化对数幅度谱，并拉伸到 0~255 便于显示。"""
    f = np.fft.fft2(np.float64(img))
    fshift = np.fft.fftshift(f)
    mag = 20.0 * np.log1p(np.abs(fshift))
    return to_uint8(mag)


def ideal_filter(shape, d0: float, high: bool = False) -> np.ndarray:
    h, w = shape[:2]
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[0:h, 0:w]
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return (d > d0).astype(np.float64) if high else (d <= d0).astype(np.float64)


def filter_image(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(np.float64(img))
    fshift = np.fft.fftshift(f)
    filtered = np.fft.ifftshift(fshift * mask)
    out = np.abs(np.fft.ifft2(filtered))
    return to_uint8(out)


def shift_image(img: np.ndarray, tx: int = -100) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.float32([[1, 0, tx], [0, 1, 0]])
    return cv2.warpAffine(img, m, (w, h))


def rotate_bound(img: np.ndarray, angle: float) -> np.ndarray:
    """旋转并扩大画布，保证图像内容完整。"""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += new_w / 2.0 - w / 2.0
    m[1, 2] += new_h / 2.0 - h / 2.0
    return cv2.warpAffine(img, m, (new_w, new_h))


def main() -> None:
    reset_results(3)
    gray = source_gray()

    # 1. DFT 变换并显示频谱
    spec = spectrum(gray)
    path = show_grid(
        [gray, spec],
        ["原图", "DFT 幅度谱（中心化 + 对数变换）"],
        3,
        "fig1_dft_spectrum.png",
        cols=2,
        figsize=(10, 4.4),
        suptitle="实验三：图像的 DFT 变换",
    )
    log_result(3, "图3-1 图像 DFT 变换及频谱图", path,
               "频谱中心为低频分量，越向外频率越高；对数变换用于压缩动态范围。")

    # 2. 对几何变换后的图像做 DFT
    shifted = shift_image(gray, -100)
    rotated = rotate_bound(gray, 60)
    path = show_grid(
        [gray, shifted, rotated,
         spectrum(gray), spectrum(shifted), spectrum(rotated)],
        ["原图", "平移 -100 像素", "旋转 60°",
         "原图频谱", "平移后频谱", "旋转后频谱"],
        3,
        "fig2_geometric_dft.png",
        cols=3,
        figsize=(14, 8.2),
        suptitle="实验三：几何变换后的 DFT 运算",
    )
    log_result(3, "图3-2 几何变换后的 DFT 频谱", path,
               "循环平移只改变相位、不改变幅度谱；本实验为线性平移并补零，频谱主体结构基本不变，"
               "但边界补零会带来轻微变化。旋转会使频谱整体旋转相同角度。")

    # 3. DFT 频域低通、高通滤波
    low_mask = ideal_filter(gray.shape, 30, high=False)
    high_mask = ideal_filter(gray.shape, 30, high=True)
    low_img = filter_image(gray, low_mask)
    high_img = filter_image(gray, high_mask)
    sharp_img = np.uint8(np.clip(gray.astype(np.float64) + 0.4 * high_img, 0, 255))
    path = show_grid(
        [gray, spec, (low_mask * 255).astype(np.uint8),
         low_img, high_img, sharp_img],
        ["原图", "原图频谱", "理想低通掩膜 D0=30",
         "理想低通滤波结果", "理想高通滤波结果", "高通锐化结果"],
        3,
        "fig3_frequency_filtering.png",
        cols=3,
        figsize=(14, 8.2),
        suptitle="实验三：DFT 频域低通与高通滤波",
    )
    log_result(3, "图3-3 DFT 变换及频域低通、高通滤波", path,
               "低通滤波保留中心低频分量，图像变模糊；高通滤波保留边缘高频分量，可用于锐化。")

    print("实验三完成，结果已保存到 results/实验三")


if __name__ == "__main__":
    main()
