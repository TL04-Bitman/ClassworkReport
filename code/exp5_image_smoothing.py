# -*- coding: utf-8 -*-
"""实验五 图像平滑：噪声、高斯滤波、中值滤波、频域低通滤波。"""
import cv2
import numpy as np

from common import (
    log_result,
    reset_results,
    show_grid,
    source_color,
    source_gray,
    to_uint8,
)


def add_gaussian_noise(img: np.ndarray, mean: float = 0.0,
                       sigma: float = 20.0) -> np.ndarray:
    noise = np.random.normal(mean, sigma, img.shape)
    return np.uint8(np.clip(img.astype(np.float64) + noise, 0, 255))


def add_salt_pepper_noise(img: np.ndarray, prob: float = 0.02) -> np.ndarray:
    out = img.copy()
    rand = np.random.random(img.shape[:2])
    out[rand < prob / 2.0] = 0
    out[rand > 1.0 - prob / 2.0] = 255
    return out


def spectrum(img: np.ndarray) -> np.ndarray:
    fshift = np.fft.fftshift(np.fft.fft2(np.float64(img)))
    return to_uint8(20.0 * np.log1p(np.abs(fshift)))


def distance_grid(shape) -> np.ndarray:
    h, w = shape[:2]
    yy, xx = np.ogrid[0:h, 0:w]
    return np.sqrt((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)


def lowpass(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    fshift = np.fft.fftshift(np.fft.fft2(np.float64(img)))
    out = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
    return to_uint8(out)


def butterworth_lowpass(shape, d0: float, n: int) -> np.ndarray:
    d = distance_grid(shape)
    return 1.0 / (1.0 + (d / d0) ** (2 * n))


def exponential_lowpass(shape, d0: float, n: int) -> np.ndarray:
    d = distance_grid(shape)
    return np.exp(-((d / d0) ** n))


def main() -> None:
    reset_results(5)
    color = source_color()
    gray = source_gray()

    # 1. 添加噪声
    gaussian_img = add_gaussian_noise(color, 0, 20)
    sp_img = add_salt_pepper_noise(color, 0.02)
    path = show_grid(
        [color, gaussian_img, sp_img],
        ["原图", "高斯噪声（μ=0，σ=20）", "椒盐噪声（p=0.02）"],
        5,
        "fig1_noise.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验五：图像添加噪声",
    )
    log_result(5, "图5-1 图像添加高斯噪声与椒盐噪声", path,
               "高斯噪声服从正态分布，椒盐噪声表现为随机黑、白像素点。")

    # 2. 高斯滤波
    gauss_filtered = cv2.GaussianBlur(gaussian_img, (5, 5), sigmaX=0, sigmaY=1.0)
    path = show_grid(
        [color, gaussian_img, gauss_filtered],
        ["原图", "高斯噪声图像", "高斯滤波结果（5×5）"],
        5,
        "fig2_gaussian_filter.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验五：高斯滤波",
    )
    log_result(5, "图5-2 高斯滤波", path,
               "高斯核对邻域像素加权平均，能平滑高斯噪声，但会损失部分边缘细节。")

    # 3. 中值滤波
    median_filtered = cv2.medianBlur(sp_img, 5)
    path = show_grid(
        [color, sp_img, median_filtered],
        ["原图", "椒盐噪声图像", "中值滤波结果（5×5）"],
        5,
        "fig3_median_filter.png",
        cols=3,
        figsize=(13, 4.4),
        suptitle="实验五：中值滤波",
    )
    log_result(5, "图5-3 中值滤波", path,
               "中值滤波用邻域中值替代中心像素，对椒盐噪声抑制效果显著，且较好保留边缘。")

    # 4. 不同截止频率的理想低通滤波器
    d = distance_grid(gray.shape)
    ideal_imgs = [gray, spectrum(gray)]
    ideal_titles = ["原图", "原图频谱"]
    for d0 in (10, 30, 60, 100):
        mask = (d <= d0).astype(np.float64)
        ideal_imgs.append(lowpass(gray, mask))
        ideal_titles.append(f"理想低通 D0={d0}")
    path = show_grid(
        ideal_imgs,
        ideal_titles,
        5,
        "fig4_ideal_lowpass.png",
        cols=3,
        figsize=(14, 8.2),
        suptitle="实验五：不同截止频率的理想低通滤波",
    )
    log_result(5, "图5-4 不同截止频率的理想低通滤波", path,
               "D0 越小，保留的低频成分越少，图像越模糊；D0 增大时细节逐渐恢复。")

    # 5. 不同阶数、不同截止频率的巴特沃斯低通滤波器
    butter_imgs = [gray]
    butter_titles = ["原图"]
    for d0, n in ((30, 1), (30, 2), (30, 4), (60, 2)):
        butter_imgs.append(lowpass(gray, butterworth_lowpass(gray.shape, d0, n)))
        butter_titles.append(f"Butterworth D0={d0}, n={n}")
    path = show_grid(
        butter_imgs,
        butter_titles,
        5,
        "fig5_butterworth_lowpass.png",
        cols=3,
        figsize=(14, 8.0),
        suptitle="实验五：巴特沃斯低通滤波",
    )
    log_result(5, "图5-5 不同阶数与截止频率的巴特沃斯低通滤波", path,
               "巴特沃斯滤波器过渡带平滑，阶数 n 越大越接近理想低通，振铃现象也更明显。")

    # 6. 不同截止频率、阶数的指数低通滤波器
    exp_imgs = [gray]
    exp_titles = ["原图"]
    for d0, n in ((30, 1), (30, 2), (60, 1), (60, 2)):
        exp_imgs.append(lowpass(gray, exponential_lowpass(gray.shape, d0, n)))
        exp_titles.append(f"指数低通 D0={d0}, N={n}")
    path = show_grid(
        exp_imgs,
        exp_titles,
        5,
        "fig6_exponential_lowpass.png",
        cols=3,
        figsize=(14, 8.0),
        suptitle="实验五：指数低通滤波",
    )
    log_result(5, "图5-6 不同截止频率与阶数的指数低通滤波", path,
               "指数低通过渡带比理想低通平滑，D0 与阶数 N 共同控制平滑程度。")

    print("实验五完成，结果已保存到 results/实验五")


if __name__ == "__main__":
    main()
