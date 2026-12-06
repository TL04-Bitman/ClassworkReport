# -*- coding: utf-8 -*-
"""实验一 图像基本运算：平移、镜像、旋转、缩放。"""
import math

import numpy as np

from common import (
    bilinear_sample,
    log_result,
    nearest_sample,
    reset_results,
    show_grid,
    source_color,
)


def translate(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """反向映射法平移：输出像素 (x, y) 取输入 (x-dx, y-dy)。"""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    x0, x1 = max(dx, 0), min(w, w + dx)
    y0, y1 = max(dy, 0), min(h, h + dy)
    if x0 < x1 and y0 < y1:
        out[y0:y1, x0:x1] = img[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def rotate(img: np.ndarray, angle_deg: float, method: str = "nearest") -> np.ndarray:
    """绕图像中心旋转，采用反向映射 + 指定插值方式。"""
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    # 反向映射：输出坐标 -> 输入坐标
    sx = cos_t * dx + sin_t * dy + cx
    sy = -sin_t * dx + cos_t * dy + cy
    if method == "nearest":
        return nearest_sample(img, sx, sy)
    return bilinear_sample(img, sx, sy)


def zoom(img: np.ndarray, kx: float = 1.5, ky: float = 1.5,
         method: str = "nearest") -> np.ndarray:
    """按 kx、ky 放大图像，采用反向映射 + 指定插值方式。"""
    h, w = img.shape[:2]
    new_h, new_w = int(round(h * ky)), int(round(w * kx))
    yy, xx = np.mgrid[0:new_h, 0:new_w].astype(np.float64)
    # 像素中心对齐，避免放大后整体偏移
    sx = (xx + 0.5) / kx - 0.5
    sy = (yy + 0.5) / ky - 0.5
    if method == "nearest":
        return nearest_sample(img, sx, sy)
    return bilinear_sample(img, sx, sy)


def main() -> None:
    reset_results(1)
    img = source_color()
    h, w = img.shape[:2]

    # 1. 平移
    img_x = translate(img, 20, 0)
    img_y = translate(img, 0, 20)
    img_xy = translate(img, 20, 20)
    path = show_grid(
        [img, img_x, img_y, img_xy],
        ["原图", "沿 x 轴平移 20 像素", "沿 y 轴平移 20 像素", "沿 x、y 轴各平移 20 像素"],
        1,
        "fig1_translation.png",
        cols=2,
        figsize=(10, 7.6),
        suptitle="实验一：反向映射法图像平移",
    )
    log_result(1, "图1-1 反向映射法实现图像平移", path,
               "沿 x 轴平移时输出像素取输入 (x-20,y)，沿 y 轴取 (x,y-20)，"
               "沿两轴同时平移取 (x-20,y-20)；越界区域填 0。")

    # 2. 镜像
    flip_h = np.flip(img, axis=1)                 # 水平镜像
    flip_v = np.flip(img, axis=0)                 # 垂直镜像
    flip_d = np.flip(np.flip(img, axis=0), axis=1)  # 对角镜像
    path = show_grid(
        [img, flip_h, flip_v, flip_d],
        ["原图", "水平镜像", "垂直镜像", "对角镜像"],
        1,
        "fig2_mirror.png",
        cols=4,
        figsize=(16, 3.8),
        suptitle="实验一：图像镜像变换",
    )
    log_result(1, "图1-2 图像镜像变换", path,
               "分别沿水平、垂直方向翻转，以及同时沿两个方向翻转得到对角镜像。")

    # 3. 旋转 15°
    rot_n = rotate(img, 15, "nearest")
    rot_b = rotate(img, 15, "bilinear")
    path = show_grid(
        [img, rot_n, rot_b],
        ["原图", "最邻近插值旋转 15°", "双线性插值旋转 15°"],
        1,
        "fig3_rotate.png",
        cols=3,
        figsize=(13, 4.2),
        suptitle="实验一：绕中心旋转 15°（反向映射）",
    )
    log_result(1, "图1-3 图像旋转 15°（最邻近插值与双线性插值）", path,
               "先将坐标平移到图像中心，反向映射后再平移回原坐标系；双线性插值边缘更平滑。")

    # 4. 放大 1.5 倍
    zoom_n = zoom(img, 1.5, 1.5, "nearest")
    zoom_b = zoom(img, 1.5, 1.5, "bilinear")
    path = show_grid(
        [img, zoom_n, zoom_b],
        [f"原图 {w}×{h}", f"最邻近插值放大 {zoom_n.shape[1]}×{zoom_n.shape[0]}",
         f"双线性插值放大 {zoom_b.shape[1]}×{zoom_b.shape[0]}"],
        1,
        "fig4_zoom.png",
        cols=3,
        figsize=(14, 4.6),
        suptitle="实验一：图像放大 1.5 倍",
    )
    log_result(1, "图1-4 图像放大 1.5 倍（最邻近插值与双线性插值）", path,
               "按 kx=ky=1.5 反向映射采样；最邻近插值速度快但易产生锯齿，双线性插值更平滑。")

    print(f"实验一完成，原图尺寸 {w}×{h}，结果已保存到 results/实验一")


if __name__ == "__main__":
    main()
