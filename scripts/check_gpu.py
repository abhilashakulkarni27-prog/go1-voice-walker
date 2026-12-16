"""Check that PyTorch and MuJoCo Warp can simulate the Go1 on the GPU.

Usage: uv run scripts/check_gpu.py [--nworld 4096] [--steps 500]
"""

import argparse
import time

import torch
import warp as wp

from robot_dog_1.sim import Go1Sim

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--nworld", type=int, default=4096)
parser.add_argument("--steps", type=int, default=500, help="control steps (5 physics steps each)")
args = parser.parse_args()

print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see the GPU. Check the driver with nvidia-smi.")
print(f"GPU: {torch.cuda.get_device_name(0)}")

wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages
print("Loading Go1 (the first run compiles GPU code and is slower)...")
sim = Go1Sim(nworld=args.nworld)

wp.synchronize()
start = time.perf_counter()
for _ in range(args.steps):
    sim.ctrl[:] = sim.home_ctrl + 0.1 * (2 * torch.rand_like(sim.ctrl) - 1)
    sim.step()
wp.synchronize()
seconds = time.perf_counter() - start

free, total = torch.cuda.mem_get_info()
env_rate = args.nworld * args.steps / seconds
print(f"{args.nworld} robots x {args.steps} steps in {seconds:.2f} s")
print(f"Control steps/sec: {env_rate:,.0f}")
print(f"Physics steps/sec: {env_rate * sim.decimation:,.0f}")
print(f"Peak simulator VRAM: {wp.get_mempool_used_mem_high('cuda:0') / 2**20:,.0f} MiB")
print(f"Total GPU memory in use: {(total - free) / 2**20:,.0f} of {total / 2**20:,.0f} MiB")
print(f"Mean trunk height: {sim.qpos[:, 2].mean().item():.3f} m")
if not bool(sim.qpos.isfinite().all()):
    raise SystemExit("FAILED: the simulation became unstable (NaN or inf).")
print("OK")
