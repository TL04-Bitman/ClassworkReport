# -*- coding: utf-8 -*-
"""依次运行实验一至实验七，生成全部结果截图与 manifest.json。"""
import runpy
from pathlib import Path

SCRIPTS = [
    "exp1_basic_ops.py",
    "exp2_algebra_logic.py",
    "exp3_orthogonal_transform.py",
    "exp4_image_enhancement.py",
    "exp5_image_smoothing.py",
    "exp6_image_sharpening.py",
    "exp7_frequency_filtering.py",
]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for script in SCRIPTS:
        print(f"\n===== 运行 {script} =====")
        runpy.run_path(str(here / script), run_name="__main__")
    print("\n全部实验运行完成，结果位于 results/ 目录。")
