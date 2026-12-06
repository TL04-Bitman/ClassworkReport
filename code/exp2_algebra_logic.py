# -*- coding: utf-8 -*-
"""实验二 图像基本运算（二）：错切、代数运算、逻辑运算。

说明：工作目录中没有单独的“实验二”Word 文档，实验二内容位于
《实验三 正交变换.docx》前半部分（图1-5~图1-7），本脚本按该部分完成。
"""
import cv2
import numpy as np

from common import (
    bilinear_sample,
    log_result,
    nearest_sample,
    reset_results,
    show_grid,
    source_color,
)


def shear(img: np.ndarray, dx: float = 0.5, dy: float = 0.5,
          method: str = "nearest") -> np.ndarray:
    """组合错切：x' = x + dx*y, y' = y + dy*x。"""
    h, w = img.shape[:2]
    new_w = int(np.ceil(w + dx * (h - 1)))
    new_h = int(np.ceil(h + dy * (w - 1)))
    yy, xx = np.mgrid[0:new_h, 0:new_w].astype(np.float64)

    # 正向矩阵 A = [[1, dx], [dy, 1]] 的逆矩阵，用于反向映射
    det = 1.0 - dx * dy
    sx = ((xx) - dx * (yy)) / det
    sy = ((yy) - dy * (xx)) / det
    if method == "nearest":
        return nearest_sample(img, sx, sy)
    return bilinear_sample(img, sx, sy)


def main() -> None:
    reset_results(2)
    img = source_color()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. 错切
    shear_n = shear(img, 0.5, 0.5, "nearest")
    shear_b = shear(img, 0.5, 0.5, "bilinear")
    path = show_grid(
        [img, shear_n, shear_b],
        ["原图", "最邻近插值错切 dx=dy=0.5", "双线性插值错切 dx=dy=0.5"],
        2,
        "fig1_shear.png",
        cols=3,
        figsize=(13, 4.8),
        suptitle="实验二：图像错切变换（反向映射）",
    )
    log_result(2, "图2-1 图像错切变换（dx=dy=0.5）", path,
               "x'=x+0.5y，y'=y+0.5x；输出画布相应扩大，空白区域填 0。")

    # 2. 代数运算：与原图同尺寸的常量图像相加、相减、相乘
    const_img = np.full_like(img, 100)
    add_img = cv2.add(img, const_img)
    sub_img = cv2.subtract(img, const_img)
    mul_img = cv2.multiply(img, const_img, scale=1.0 / 255.0)
    path = show_grid(
        [img, const_img, add_img, sub_img, mul_img],
        ["原图", "常量图像（灰度 100）", "相加：原图 + 100", "相减：原图 - 100",
         "相乘：原图 × 100/255"],
        2,
        "fig2_algebra.png",
        cols=3,
        figsize=(14, 7.8),
        suptitle="实验二：图像代数运算（加、减、乘）",
    )
    log_result(2, "图2-2 图像相加、相减、相乘运算", path,
               "使用 OpenCV 的饱和运算：加减结果限制在 0~255，乘法按 1/255 缩放。")

    # 3. 逻辑运算：二值图像与圆形模板
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    circle = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle, (w // 2, h // 2), 100, 255, -1)
    not_img = cv2.bitwise_not(binary)
    and_img = cv2.bitwise_and(binary, circle)
    or_img = cv2.bitwise_or(binary, circle)
    xor_img = cv2.bitwise_xor(binary, circle)
    path = show_grid(
        [binary, circle, not_img, and_img, or_img, xor_img],
        ["二值原图（Otsu）", "圆形模板", "非运算 NOT", "与运算 AND",
         "或运算 OR", "异或运算 XOR"],
        2,
        "fig3_logic.png",
        cols=3,
        figsize=(13, 8),
        suptitle="实验二：图像逻辑运算",
    )
    log_result(2, "图2-3 图像逻辑运算（非、与、或、异或）", path,
               "以 Otsu 阈值分割后的二值图像和圆形模板进行按位逻辑运算。")

    print("实验二完成，结果已保存到 results/实验二")


if __name__ == "__main__":
    main()
