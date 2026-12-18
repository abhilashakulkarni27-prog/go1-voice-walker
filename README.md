# robot-dog-1

A Unitree Go1 that walks from voice commands: locomotion trained from scratch with my own PPO in MuJoCo Warp, driven by a small local LLM through closed-loop tools.

![qwen3:8b moves sideways, runs, spins and walks back to the start](docs/demo_return.gif)

![qwen3:8b runs, circles a point slowly and returns](docs/demo_circle.gif)

These are real runs of qwen3:8b. It picks the tools, the speed changes and the way back by itself. Playback is 2.5 and 3 times faster than real time, and the time the LLM spends answering is cut out.

## How it works

```mermaid
flowchart LR
    V["Voice<br/>(Whisper, local)"] --> L
    T["Typed command"] --> L
    L["LLM<br/>(qwen3:8b in Ollama)"] -->|"tool call: move, turn, arc..."| R["Robot tools<br/>(path, speed, stopping)"]
    R -->|"result and estimated pose"| L
    R -->|"vx, vy, yaw rate<br/>50 times per second"| P["Walking policy<br/>(MLP trained with PPO)"]
    P -->|"12 joint targets"| S["Go1 in MuJoCo Warp"]
    S -->|"48 observations"| P
    S -->|"measured speeds"| R
```

The LLM picks one tool at a time and reads the result before it picks the next. Each tool steers the walking policy until the movement is done and the robot stands still. The tools only know the position the robot works out from its own measured speeds. The simulator's exact pose is used for grading and for the picture.

The PPO, the networks, the observations and the reward are my own code in PyTorch. Physics comes from MuJoCo Warp, and the robot model from MuJoCo Playground and Menagerie.

## Results

Everything here is measured in simulation, on flat ground.

| What | Result |
|---|---|
| Speed range the policy is trained for | 2.0 m/s forward, 1.5 m/s back, 1.0 m/s sideways, 1.5 rad/s turning |
| Falls with random commands, 20 s per robot | 0.3% of 6144 robots |
| Falls in one 100 s test with random commands | 0 |
| Falls in 650 random tool calls (1.3 km) | 0 |
| Median error of a tool call | `move` 4 cm, `turn` 0.5°, `arc` 2 cm from the circle |
| Drift of the robot's own position estimate | 0.2 cm per metre, with noise-free simulated sensors |
| qwen3:8b on commands used to tune the prompt | 55 of 65 |
| qwen3:8b on held-out commands | 12 of 15 |
| Training speed on an 8 GB RTX 5060 Laptop | about 300,000 steps per second with 4096 robots |

Known weak spots:

- Below about 0.15 m/s the robot mostly stands still.
- It cannot get up after a fall.
- The LLM mixes up the sides of rectangles and sometimes left and right.
- Nothing has been tested on a real Go1. There were no pushes, sensor noise or friction changes in training.

## Setup

| Computer | What runs |
|---|---|
| Linux or Windows with an NVIDIA GPU | Everything, including training |
| Linux or Windows without one | The trained robot, the tools and the bench, on the CPU |
| Mac with Apple silicon (macOS 14 or newer) | The same as without an NVIDIA GPU |

I develop on Ubuntu with driver 595 and CUDA 13.2. The CPU mode is tested on Linux. The Windows and macOS setups have not been tried on real machines yet, so please open an issue if one breaks.

```bash
git clone https://github.com/abhilashakulkarni27-prog/go1-voice-walker.git
cd go1-voice-walker
```

Linux and macOS:

```bash
./setup.sh
```

Windows, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The script installs [uv](https://docs.astral.sh/uv/) and the Python packages, gets the trained policy, and finishes with a short check. It asks whether you want voice input (Whisper, about 0.5 GB) and the local LLM ([Ollama](https://ollama.com) with qwen3:8b, about 5 GB).

To do it by hand:

```bash
uv sync                      # add --extra voice for Whisper
ollama pull qwen3:8b
uv run scripts/check_install.py
```

## Quick start

Talk to the robot in the browser, at http://127.0.0.1:8000:

```bash
uv run scripts/bench.py
```

Try "make a 2 m square" or "walk 2 m forward, turn around and walk back to where you started". The bench shows the robot live next to every tool call, and you can switch the LLM or edit the prompt while it runs. F2 starts and stops the microphone.

Train your own policy (NVIDIA GPU, about 12 minutes for 1500 iterations):

```bash
uv run scripts/check_gpu.py
uv run scripts/train.py
uv run scripts/play.py       # tests the newest checkpoint and saves a video
```

`train.py` uses the widest speed ranges from the start. I reached the final policy in three runs, with wider ranges each time and `--resume` to continue from the last one. The ranges of each run are in `src/robot_dog_1/config.py`, next to every other number you can tune.

Run the tests behind the table:

```bash
uv run scripts/play.py checkpoints/2026-12-14_17-43-04/iter_1500.pt --random
uv run scripts/test_tools.py --random 650
uv run scripts/test_agent.py          # add --new for the held-out commands
```

## Design decisions

- I chose MuJoCo Warp with PyTorch after a benchmark on my laptop: 305,000 steps per second and 0.9 GB of GPU memory, against 243,000 and 1.3 GB for MJX with JAX. The spare memory goes to the LLM.
- Speed ranges were widened by hand, after watching videos. In the first run the turning score looked fine in the log while the robot was twisting over crossed legs.
- The LLM plans and the code does the geometry. A tool such as `arc` takes a centre and a radius, then handles the entry point, the heading and the stop by itself.
- Every tool result repeats the request and what is done so far, because an 8B model loses track of long tasks.
- Tools clip speeds to the trained ranges. Far beyond them the policy fails: at 5 m/s, 99.9% of the robots fell.

The reward is in `src/robot_dog_1/env.py`, the PPO in `ppo.py`, and the robot tools in `tools.py`.

## Next steps

- Vision with a small ViT, so that commands can refer to things the robot sees.
- A depth or height map, then rough terrain.
- More sensors, with noise, plus pushes and friction changes in training.

## Licenses

My code and the trained policy are under the [MIT license](LICENSE). The Go1 model in `assets/go1/` keeps its own licenses: Apache 2.0 for the files from MuJoCo Playground, BSD 3-Clause for the Unitree meshes from MuJoCo Menagerie. Details are in [assets/go1/README.md](assets/go1/README.md).
