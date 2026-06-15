# Isaac Visual Servo Docking

This is a portfolio-grade robotics/AI project for Isaac Sim: a camera observes a target cube, a learned CNN predicts target offset and visibility from pixels, and that prediction drives a JetBot differential-drive controller in closed loop.

The point is to show both halves of the robotics stack:

- ML depth: synthetic/Isaac image data, a trainable perception model, checkpointed inference.
- Robotics relevance: Isaac Sim camera frames become velocity actions in a live simulation loop.

## Project Flow

1. Warm-start the target-offset model with generated synthetic images.
2. Optionally collect better domain data from Isaac Sim using `scripts/generate_dataset_isaac.py`.
3. Train or fine-tune `TargetOffsetNet`.
4. Run `scripts/run_closed_loop_isaac.py`, where each camera frame is passed through the model and converted into JetBot wheel actions.

## WSL Setup

From Windows PowerShell:

```powershell
wsl.exe -d Ubuntu
cd /mnt/c/Users/arnav/Documents/Codex/2026-06-15/that-is-internship-legit-to-make/outputs/isaac-visual-servo-docking
bash scripts/install_isaac_wsl.sh
```

The script follows NVIDIA's Isaac Sim 6.0 pip route: Python 3.12, PyTorch 2.11 CUDA 13, then `isaacsim[all,extscache]==6.0.0.1`.

This machine already has WSL2, Ubuntu 22.04, GLIBC 2.35, NVIDIA GPU visibility from WSL, and WSLg. It has an RTX 3060 Ti with 8 GB VRAM, which is below NVIDIA's Isaac Sim 6.0 minimum 16 GB VRAM recommendation, so the headed demo uses a small 960x540 viewport and 192x192 robot camera by default.

## Run

After the WSL environment is installed:

```bash
source /home/arnav/isaacsim6-env/bin/activate
python -m pip install -e ".[dev]"
python scripts/train_offset_model.py --epochs 4 --samples 6000
```

If you want Isaac-generated training data:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/generate_dataset_isaac.py --samples 800 --headless
python scripts/train_offset_model.py --manifest data/isaac_camera/manifest.csv --epochs 6
```

Run the closed-loop simulation:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/run_closed_loop_isaac.py --save-debug-frames
```

The closed-loop script opens Isaac Sim in headed mode by default. For a one-command WSL launch:

```bash
bash scripts/run_headed_wsl.sh --save-debug-frames
```

If the GUI gets unstable, switch back to headless:

```bash
python scripts/run_closed_loop_isaac.py --headless --camera-size 192
```

Without a trained checkpoint, the closed-loop script falls back to a red-mask baseline so the robot action path is still debuggable. Use `--require-model` when recording the final portfolio demo.

## Resume Bullet

Built an Isaac Sim visual-servo docking system where a CNN predicts target pose cues from onboard camera images and drives a JetBot differential-drive controller in closed loop; added synthetic/Sim data generation, PyTorch training, and headed/headless simulation scripts for reproducible model-in-the-loop evaluation.

## Files

- `src/visual_servo_docking/model.py`: small CNN for target offset, visibility, and apparent area.
- `src/visual_servo_docking/controller.py`: perception-to-action visual-servo controller.
- `scripts/train_offset_model.py`: trains from synthetic or Isaac-generated images.
- `scripts/generate_dataset_isaac.py`: captures labeled camera frames in Isaac Sim.
- `scripts/run_closed_loop_isaac.py`: deploys the model in the Isaac Sim action loop.
