"""Check that the project works on this computer, with or without an NVIDIA GPU.

    uv run scripts/check_install.py

Walks the trained robot for 2 s, draws one picture, and looks for Ollama and Whisper.
"""

import importlib.util
import json
import urllib.request

from robot_dog_1.robot import CHECKPOINT, Robot  # first: it sets MUJOCO_GL

import mujoco
import torch
import warp as wp

from robot_dog_1.agent import MODEL


def main():
    wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages
    if torch.cuda.is_available():
        print(f"GPU       {torch.cuda.get_device_name(0)}: training and everything else")
    else:
        print("GPU       no NVIDIA GPU: the trained robot runs on the CPU, training does not work")

    print("Policy    loading (the first time takes up to a minute)...")
    robot = Robot()
    for _ in range(100):
        robot.step(1.0, 0.0, 0.0)
    x = robot.true_pose()[0]
    if robot.state.status == "fallen" or x < 1.0:
        raise SystemExit(f"FAILED: the robot should walk about 1.8 m in 2 s, but walked {x:.2f} m")
    print(f"Policy    OK, walked {x:.2f} m in 2 s ({CHECKPOINT.parent.name}/{CHECKPOINT.name})")

    model = robot.env.sim.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = robot.env.sim.qpos[0].cpu().numpy()
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 240, 320)
    renderer.update_scene(data)
    if renderer.render().std() < 1:
        raise SystemExit("FAILED: the picture is empty, so the bench would have no live view")
    renderer.close()
    print("Pictures  OK")

    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as answer:
            names = [m["name"] for m in json.load(answer)["models"]]
        print(f"LLM       {MODEL} OK" if MODEL in names else f"LLM       missing, run: ollama pull {MODEL}")
    except OSError:
        print("LLM       Ollama is not running. Get it at https://ollama.com (or use a cloud LLM)")

    voice = importlib.util.find_spec("whisper")
    print("Voice     OK" if voice else "Voice     not installed (optional): uv sync --extra voice")


if __name__ == "__main__":
    main()
