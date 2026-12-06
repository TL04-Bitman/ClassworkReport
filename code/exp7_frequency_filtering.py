# -*- coding: utf-8 -*-
"""实验七 频率域滤波：理想高通、巴特沃斯高通、指数高通、梯形高通。"""
import cv2
import numpy as np

from common import (
    log_result,
    reset_results,
    show_grid,
    source_gray,
    to_uint8,
)


def distance_grid(shape) -> np.ndarray:
    h, w = shape[:2]
    yy, xx = np.ogrid[0:h, 0:w]
    return np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)


def spectrum(img: np.ndarray) -> np.ndarray:
    fshift = np.fft.fftshift(np.fft.fft2(np.float64(img)))
    return to_uint8(20.0 * np.log1p(np.abs(fshift)))


def fft_filter(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fshift = np.fft.fftshift(np.fft.fft2(np.float64(img)))
    out = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    return out


def ideal_highpass(shape, d0: float) -> np.ndarray:
    return (distance_grid(shape) > d0).astype(np.float64)


def butterworth_highpass(shape, d0: float, n: int) -> np.ndarray:
    d = np.maximum(distance_grid(shape), 1e-6)
    return 1.0 / (1.0 + (d0 / d) ** (2 * n))


def exponential_highpass(shape, d0: float, n: int) -> np.ndarray:
    d = np.maximum(distance_grid(shape), 1e-6)
    return np.exp(-((d0 / d) ** n))


def trapezoid_highpass(shape, d0: float, d1: float) -> np.ndarray:
    """梯形高通：D<=d0 时为 0，D>=d1 时为 1，中间线性过渡。"""
    d = distance_grid(shape)
    mask = np.zeros_like(d, dtype=np.float64)
    mask[d >= d1] = 1.0
    between = (d > d0) & (d < d1)
    mask[between] = (d[between] - d0) / (d1 - d0)
    return mask


def display(img: np.ndarray) -> np.ndarray:
    return to_uint8(img)


def sharpen(gray: np.ndarray, high: np.ndarray, weight: float = 0.4) -> np.ndarray:
    """将高通分量归一化后按比例叠加到原图，实现高频增强。"""
    return cv2.addWeighted(gray, 1.0, to_uint8(high), weight, 0)


def main() -> None:
    reset_results(7)
    gray = source_gray()

    # 1. 不同截止频率的理想高通滤波
    ideal_imgs = [gray]
    ideal_titles = ["原图"]
    for d0 in (5, 11, 45, 68):
        ideal_imgs.append(display(fft_filter(gray, ideal_highpass(gray.shape, d0))))
        ideal_titles.append(f"理想高通 D0={d0}")
    ideal_imgs.append(sharpen(gray, fft_filter(gray, ideal_highpass(gray.shape, 45))))
    ideal_titles.append("D0=45 高通锐化")
    path = show_grid(
        ideal_imgs,
        ideal_titles,
        7,
        "fig1_ideal_highpass.png",
        cols=3,
        figsize=(14, 8.2),
        suptitle="实验七：不同截止频率的理想高通滤波",
    )
    log_result(7, "图7-1 不同截止频率的理想高通滤波", path,
               "D0 越大，保留的高频成分越多；理想高通在截止频率处突变，容易产生振铃。")

    # 2. 巴特沃斯高通滤波及锐化
    bw_mask = butterworth_highpass(gray.shape, 40, 2)
    bw_high = fft_filter(gray, bw_mask)
    bw_imgs = [
        gray, spectrum(gray), (bw_mask * 255).astype(np.uint8),
        display(bw_high), sharpen(gray, bw_high),
        sharpen(gray, bw_high, 0.6),
    ]
    path = show_grid(
        bw_imgs,
        ["原图", "原图频谱", "Butterworth 滤波器 D0=40,n=2",
         "Butterworth 高通结果", "高通锐化（权重 0.4）", "高通锐化（权重 0.6）"],
        7,
        "fig2_butterworth_highpass.png",
        cols=3,
        figsize=(14, 8.2),
        suptitle="实验七：巴特沃斯高通滤波及锐化",
    )
    log_result(7, "图7-2 巴特沃斯高通滤波器及图像锐化", path,
               "巴特沃斯高通过渡平滑，D0=40、n=2；将高通结果叠加到原图可增强边缘。")

    # 3. 指数高通与梯形高通
    exp_high = fft_filter(gray, exponential_highpass(gray.shape, 40, 2))
    trap_mask = trapezoid_highpass(gray.shape, 15, 45)
    trap_high = fft_filter(gray, trap_mask)
    path = show_grid(
        [gray, display(exp_high), sharpen(gray, exp_high),
         display(trap_high), sharpen(gray, trap_high), (trap_mask * 255).astype(np.uint8)],
        ["原图", "指数高通结果 D0=40,N=2", "指数高通锐化",
         "梯形高通结果 D0=15,D1=45", "梯形高通锐化", "梯形高通滤波器"],
        7,
        "fig3_exp_trapezoid_highpass.png",
        cols=3,
        figsize=(14, 8.2),
        suptitle="实验七：指数高通与梯形高通滤波",
    )
    log_result(7, "图7-3 指数高通与梯形高通滤波及锐化", path,
               "指数高通和梯形高通都能平滑过渡、减小振铃；梯形滤波器在 D0~D1 之间线性变化。")

    print("实验七完成，结果已保存到 results/实验七")


if __name__ == "__main__":
    main()
