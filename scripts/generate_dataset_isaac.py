from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "isaac_camera")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--headless", dest="headless", action="store_true")
    parser.add_argument("--headed", "--no-headless", dest="headless", action="store_false")
    parser.add_argument("--window-width", type=int, default=960)
    parser.add_argument("--window-height", type=int, default=540)
    parser.add_argument("--renderer", default="RayTracedLighting")
    parser.set_defaults(headless=True)
    args = parser.parse_args()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        {
            "headless": args.headless,
            "width": args.window_width,
            "height": args.window_height,
            "renderer": args.renderer,
        }
    )

    from isaacsim.core.api import World
    from isaacsim.core.api.objects import VisualCuboid
    from isaacsim.core.utils.rotations import euler_angles_to_quats
    from isaacsim.sensors.camera import Camera

    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.csv"

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    target = world.scene.add(
        VisualCuboid(
            prim_path="/World/TargetCube",
            name="target_cube",
            position=np.array([1.2, 0.0, 0.08]),
            scale=np.array([0.16, 0.16, 0.16]),
            color=np.array([1.0, 0.02, 0.01]),
        )
    )
    camera = Camera(
        prim_path="/World/RobotCamera",
        name="robot_camera",
        position=np.array([0.0, 0.0, 0.22]),
        orientation=euler_angles_to_quats(np.array([0.0, 90.0, 0.0]), degrees=True),
        resolution=(args.width, args.height),
        frequency=30,
    )
    camera.initialize()
    world.reset()

    rows: list[dict[str, str]] = []
    for index in range(args.samples):
        distance = random.uniform(0.65, 2.1)
        lateral = random.uniform(-0.75, 0.75)
        cube_size = random.uniform(0.10, 0.24)
        target.set_world_pose(position=np.array([distance, lateral, cube_size / 2.0]))
        target.set_local_scale(np.array([cube_size, cube_size, cube_size]))

        for _ in range(4):
            world.step(render=True)

        rgba = np.asarray(camera.get_rgba(), dtype=np.uint8)
        rgb = rgba[:, :, :3]
        image_name = f"frame_{index:05d}.png"
        Image.fromarray(rgb, mode="RGB").save(image_dir / image_name)

        target_center = target.get_world_pose()[0].reshape(1, 3)
        image_xy = camera.get_image_coords_from_world_points(target_center)[0]
        x_px = float(image_xy[0])
        y_px = float(image_xy[1])
        visible = 1.0 if 0 <= x_px < args.width and 0 <= y_px < args.height else 0.0
        offset = (x_px / max(1, args.width - 1)) * 2.0 - 1.0
        area_fraction = min(1.0, (cube_size / max(0.1, distance)) ** 2 * 4.0)

        rows.append(
            {
                "image_path": f"images/{image_name}",
                "offset": f"{offset:.6f}",
                "visible": f"{visible:.1f}",
                "area_fraction": f"{area_fraction:.6f}",
                "target_x_m": f"{distance:.6f}",
                "target_y_m": f"{lateral:.6f}",
            }
        )

    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} frames to {args.output}")
    print(f"Manifest: {manifest_path}")
    simulation_app.close()


if __name__ == "__main__":
    main()
