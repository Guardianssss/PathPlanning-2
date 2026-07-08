"""诊断：测试 ansys-geometry-core 在不同策略下的非立方壳体生成。"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["ANS_GEOM_TMP_DIR"] = str(Path.cwd() / ".geom_tmp")
os.makedirs(os.environ["ANS_GEOM_TMP_DIR"], exist_ok=True)

from ansys.geometry.core.math import Point2D, Point3D, Plane
from ansys.geometry.core.sketch import Sketch


def test_strategy(name: str, domain_x: float, domain_y: float, domain_z: float, use_box: bool = False):
    print(f"\n{'=' * 70}")
    print(f"[测试] {name}: {domain_x}×{domain_y}×{domain_z}, box={use_box}")
    print(f"{'=' * 70}")

    from ansys.geometry.core import launch_modeler

    modeler = launch_modeler(transport_mode="insecure")
    try:
        design = modeler.create_design("Test_Enclosure")

        # 用新平面
        plane = Plane(
            origin=Point3D([0, 0, 0]),
            direction_x=[1, 0, 0],
            direction_y=[0, 0, 1],
        )
        sketch = Sketch(plane=plane)

        if use_box:
            sketch.box(
                Point2D([domain_x / 2.0, domain_z / 2.0]),
                domain_x,
                domain_z,
            )
        else:
            p0 = Point2D([0.0, 0.0])
            p1 = Point2D([domain_x, 0.0])
            p2 = Point2D([domain_x, domain_z])
            p3 = Point2D([0.0, domain_z])
            sketch.segment(p0, p1)
            sketch.segment(p1, p2)
            sketch.segment(p2, p3)
            sketch.segment(p3, p0)

        body = design.extrude_sketch("Enclosure", sketch, domain_y)
        if body is None:
            print("  [FAIL] extrude 返回 None")
        else:
            out_path = Path(f"test_{name}.dsco")
            result = design.export_to_disco()
            if result:
                result_str = str(result)
                p = Path(result_str)
                if p.is_file():
                    p.rename(out_path)
                elif p.is_dir():
                    for child in p.iterdir():
                        if child.suffix == ".dsco":
                            child.rename(out_path)
                            break
            if out_path.exists():
                print(f"  [OK] 已生成 {out_path.stat().st_size / 1024:.1f} KB")
                out_path.unlink()
            else:
                print("  [FAIL] 未生成 dsco 文件")
    except Exception as e:
        print(f"  [FAIL] {type(e).__name__}: {e}")
    finally:
        try:
            modeler.close()
        except Exception:
            pass


if __name__ == "__main__":
    # 1. 立方体 box - 参考基准
    test_strategy("cubic_box", 200, 200, 200, use_box=True)
    # 2. 非立方体 box - 用户失败场景
    test_strategy("noncubic_box", 410, 240, 650, use_box=True)
    # 3. 非立方体 segment
    test_strategy("noncubic_seg", 410, 240, 650, use_box=False)
    # 4. 小一点的非立方体（看 threshold）
    test_strategy("mid_cubic_box", 300, 200, 400, use_box=True)
    # 5. 增大 Y 看看是不是挤出高度问题
    test_strategy("tall_box", 200, 240, 200, use_box=True)
    # 6. 只调大 Z（看是不是一个方向太大）
    test_strategy("long_box", 200, 200, 650, use_box=True)
