from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "target_offset_net.pt")
    parser.add_argument("--headless", dest="headless", action="store_true")
    parser.add_argument("--headed", "--no-headless", dest="headless", action="store_false")
    parser.set_defaults(headless=False)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--window-width", type=int, default=960)
    parser.add_argument("--window-height", type=int, default=540)
    parser.add_argument("--camera-size", type=int, default=192)
    parser.add_argument("--renderer", default="RayTracedLighting")
    parser.add_argument("--save-debug-frames", action="store_true")
    parser.add_argument("--require-model", action="store_true")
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

    import torch
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import VisualCuboid
    from isaacsim.core.utils.rotations import euler_angles_to_quats
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.robot.wheeled_robots.controllers.differential_controller import (
        DifferentialController,
    )
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from isaacsim.sensors.camera import Camera
    from isaacsim.storage.native import get_assets_root_path

    from visual_servo_docking.controller import VisualServoController
    from visual_servo_docking.model import load_model
    from visual_servo_docking.preprocess import red_mask_stats, rgb_to_chw_float

    debug_dir = PROJECT_ROOT / "data" / "debug_frames"
    if args.save_debug_frames:
        debug_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    if args.checkpoint.exists():
        model = load_model(args.checkpoint, device=device)
        print(f"Loaded model checkpoint: {args.checkpoint} on {device}")
    elif args.require_model:
        raise FileNotFoundError(f"Missing checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint found; using red-mask baseline until a model is trained.")

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    assets_root = get_assets_root_path()
    if assets_root is None:
        raise RuntimeError("Could not resolve Isaac Sim assets root.")

    jetbot_usd = assets_root + "/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd"
    add_reference_to_stage(usd_path=jetbot_usd, prim_path="/World/Jetbot")
    jetbot = world.scene.add(
        WheeledRobot(
            prim_path="/World/Jetbot",
            name="jetbot",
            wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
            create_robot=False,
            position=np.array([0.0, 0.0, 0.03]),
        )
    )

    target = world.scene.add(
        VisualCuboid(
            prim_path="/World/TargetCube",
            name="target_cube",
            position=np.array([1.35, 0.25, 0.08]),
            scale=np.array([0.16, 0.16, 0.16]),
            color=np.array([1.0, 0.02, 0.01]),
        )
    )
    _ = target

    camera = Camera(
        prim_path="/World/Jetbot/front_camera",
        name="front_camera",
        position=np.array([0.18, 0.0, 0.16]),
        orientation=euler_angles_to_quats(np.array([0.0, 90.0, 0.0]), degrees=True),
        resolution=(args.camera_size, args.camera_size),
        frequency=30,
    )
    camera.initialize()

    differential = DifferentialController(
        name="differential_controller",
        wheel_radius=0.0325,
        wheel_base=0.1125,
    )
    servo = VisualServoController()

    world.reset()
    for _ in range(12):
        world.step(render=True)

    for step in range(args.steps):
        rgba = np.asarray(camera.get_rgba(), dtype=np.uint8)
        rgb = rgba[:, :, :3]
        offset, visibility, area_fraction = predict(rgb, model, device, rgb_to_chw_float, red_mask_stats)
        command = servo.command(offset=offset, visibility=visibility, area_fraction=area_fraction)
        wheel_action = differential.forward(
            command=[command.linear_mps, command.angular_rps],
        )
        jetbot.apply_wheel_actions(wheel_action)
        world.step(render=True)

        if args.save_debug_frames and step % 20 == 0:
            Image.fromarray(rgb, mode="RGB").save(debug_dir / f"step_{step:04d}.png")

        if step % 30 == 0:
            print(
                f"step={step:04d} offset={offset:+.3f} visibility={visibility:.2f} "
                f"area={area_fraction:.3f} v={command.linear_mps:.2f} "
                f"w={command.angular_rps:+.2f} state={command.reason}"
            )

        if command.should_stop:
            print(f"Docking complete at step {step}.")
            break

    jetbot.apply_wheel_actions(differential.forward(command=[0.0, 0.0]))
    for _ in range(5):
        world.step(render=True)
    simulation_app.close()


def predict(rgb, model, device, rgb_to_chw_float_fn, red_mask_stats_fn) -> tuple[float, float, float]:
    if model is None:
        offset, area = red_mask_stats_fn(rgb)
        visibility = 1.0 if area > 0.002 else 0.0
        return float(offset), float(visibility), float(area)

    import torch

    tensor = torch.from_numpy(rgb_to_chw_float_fn(rgb, model.image_size)).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(tensor)[0].detach().cpu()
    offset = float(pred[0])
    visibility = float(torch.sigmoid(pred[1]))
    area_fraction = float(torch.sigmoid(pred[2]))
    return offset, visibility, area_fraction


if __name__ == "__main__":
    main()
