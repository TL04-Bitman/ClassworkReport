# -*- coding: utf-8 -*-
"""实验六 图像锐化：梯度、Roberts、Sobel、Prewitt、Laplacian、LOG。"""
import cv2
import numpy as np

from common import (
    log_result,
    reset_results,
    show_grid,
    source_gray,
    to_uint8,
)


def gradient_operator(gray: np.ndarray) -> np.ndarray:
    """用中心差分计算梯度幅值。"""
    g = gray.astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return to_uint8(mag)


def gradient_edges(gray: np.ndarray, kernel_x: np.ndarray,
                   kernel_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """用指定模板计算 x/y 方向梯度、梯度图像和加权边缘图像。"""
    x = cv2.filter2D(gray, cv2.CV_16S, kernel_x)
    y = cv2.filter2D(gray, cv2.CV_16S, kernel_y)
    abs_x = cv2.convertScaleAbs(x)
    abs_y = cv2.convertScaleAbs(y)
    edge = np.clip(abs_x.astype(np.int32) + abs_y.astype(np.int32), 0, 255).astype(np.uint8)
    weighted = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
    return edge, weighted


def sharpen(gray: np.ndarray, edge: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """将归一化后的边缘图按比例叠加到原图，避免直接相加造成过曝。"""
    edge_norm = to_uint8(edge)
    return cv2.addWeighted(gray, 1.0, edge_norm, weight, 0)


def main() -> None:
    reset_results(6)
    gray = source_gray()

    # 1. 梯度算子
    grad = gradient_operator(gray)
    grad_sharp = sharpen(gray, grad)
    path = show_grid(
        [gray, grad, grad_sharp],
        ["原图", "梯度幅值图像", "梯度锐化结果"],
        6,
        "fig1_gradient.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验六：梯度算子图像处理",
    )
    log_result(6, "图6-1 基于梯度算子的边缘检测与锐化", path,
               "利用中心差分计算 x、y 方向梯度，梯度幅值在边缘处较大，叠加原图实现锐化。")

    # 2. Roberts 算子
    kx = np.array([[-1, 0], [0, 1]], dtype=np.int32)
    ky = np.array([[0, -1], [1, 0]], dtype=np.int32)
    edge, roberts = gradient_edges(gray, kx, ky)
    path = show_grid(
        [gray, edge, roberts, sharpen(gray, edge)],
        ["原图", "梯度图像", "Roberts 边缘图像", "Roberts 锐化结果"],
        6,
        "fig2_roberts.png",
        cols=4,
        figsize=(16, 4.0),
        suptitle="实验六：Roberts 算子的边缘检测及锐化",
    )
    log_result(6, "图6-2 Roberts 算子的边缘检测及锐化", path,
               "Roberts 使用 2×2 交叉差分模板，定位精度高，但对噪声较敏感。")

    # 3. Sobel 算子
    x = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
    y = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    abs_x, abs_y = cv2.convertScaleAbs(x), cv2.convertScaleAbs(y)
    edge = np.clip(abs_x.astype(np.int32) + abs_y.astype(np.int32), 0, 255).astype(np.uint8)
    sobel = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
    path = show_grid(
        [gray, edge, sobel, sharpen(gray, edge)],
        ["原图", "梯度图像", "Sobel 边缘图像", "Sobel 锐化结果"],
        6,
        "fig3_sobel.png",
        cols=4,
        figsize=(16, 4.0),
        suptitle="实验六：Sobel 算子的边缘检测及锐化",
    )
    log_result(6, "图6-3 Sobel 算子的边缘检测及锐化", path,
               "Sobel 在差分基础上加入邻域平滑权重，对噪声的抑制能力优于 Roberts。")

    # 4. Prewitt 算子
    kx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.int32)
    ky = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.int32)
    edge, prewitt = gradient_edges(gray, kx, ky)
    path = show_grid(
        [gray, edge, prewitt, sharpen(gray, edge)],
        ["原图", "梯度图像", "Prewitt 边缘图像", "Prewitt 锐化结果"],
        6,
        "fig4_prewitt.png",
        cols=4,
        figsize=(16, 4.0),
        suptitle="实验六：Prewitt 算子的边缘检测及锐化",
    )
    log_result(6, "图6-4 Prewitt 算子的边缘检测及锐化", path,
               "Prewitt 使用 3×3 均值平滑模板，边缘较粗，抗噪性较好。")

    # 5. Laplacian 算子
    lap = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))
    path = show_grid(
        [gray, lap, sharpen(gray, lap)],
        ["原图", "Laplacian 边缘图像", "Laplacian 锐化结果"],
        6,
        "fig5_laplacian.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验六：Laplacian 算子图像处理",
    )
    log_result(6, "图6-5 基于 Laplacian 算子的图像处理", path,
               "Laplacian 是二阶微分算子，对孤立点和细线更敏感，锐化后边缘更突出。")

    # 6. LOG 算子
    gaussian = cv2.GaussianBlur(gray, (3, 3), 0)
    log_img = cv2.convertScaleAbs(cv2.Laplacian(gaussian, cv2.CV_16S, ksize=3))
    path = show_grid(
        [gray, log_img, sharpen(gray, log_img)],
        ["原图", "LOG 算子边缘图像", "LOG 锐化结果"],
        6,
        "fig6_log.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验六：LOG 算子图像处理",
    )
    log_result(6, "图6-6 基于 LOG 算子的边缘检测及锐化", path,
               "LOG 先高斯平滑再作 Laplacian，既抑制噪声又提取边缘，是常用的 Marr-Hildreth 算子。")

    print("实验六完成，结果已保存到 results/实验六")


if __name__ == "__main__":
    main()
