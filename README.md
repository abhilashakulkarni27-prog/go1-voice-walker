# robot-dog-1

A Unitree Go1 that learns to walk in simulation and then takes orders in plain English.

The walking policy is trained from scratch with a hand-written PPO on the GPU (MuJoCo Warp for
the physics, PyTorch for the learning). On top of it sits a small set of robot tools (move, turn,
arc and friends) and a local LLM that calls them. A browser test bench lets you type or say a
command and watch the robot carry it out.

## What works

- Walking on flat ground at up to 2.0 m/s forward, 1.5 m/s back, 1.0 m/s sideways and
  1.5 rad/s turning, with 0.2% falls over 2048 robots.
- Tools with their own dead-reckoned position (no peeking at the simulator): median error 4 cm
  for a move, under 1° for a turn, 2 cm for an arc.
- qwen3:8b through Ollama getting 29 of 30 tuning commands and 16 of 20 new ones right.
- A test bench with live video, a debug view of every tool call, saved prompt versions, voice
  input through Whisper and a test-suite runner.

## Setup

You need Linux, an NVIDIA GPU (driver 580 or newer; tested on an 8 GB RTX 5060 Laptop with
driver 595 and CUDA 13.2) and [uv](https://docs.astral.sh/uv/). For the LLM parts you also
need [Ollama](https://ollama.com) with `qwen3:8b` pulled.

```bash
uv sync
uv run scripts/check_gpu.py
```

## Quick start

```bash
uv run scripts/train.py                 # ~12 min, writes checkpoints/<date>/iter_XXXX.pt + .mp4
uv run scripts/play.py                  # test the newest checkpoint
uv run scripts/bench.py                 # test bench at http://127.0.0.1:8000
```

The tools, agent and bench load `checkpoints/2026-12-14_17-43-04/iter_1500.pt` by default
(set in `src/robot_dog_1/robot.py`). That one file is in the repository, so a fresh clone works
straight away. All other checkpoints and the videos stay local.

Every tunable number is in `src/robot_dog_1/config.py`.

## Docs

- `DECISION.md`: every decision and problem, in order, with results.
- `AGENT.md`: current state, layout, commands and next steps.
- `assets/go1/README.md`: where the robot model comes from and its licenses.

## Credits

The Go1 model comes from MuJoCo Playground (Apache 2.0) and MuJoCo Menagerie (BSD 3-Clause).
See `assets/go1/`.
