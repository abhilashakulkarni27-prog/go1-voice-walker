"""Where the trained policy comes from: Hugging Face, or the copy in this repository."""

import os
import shutil
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file

# The Hugging Face model repo as "user/name". While it is empty, nothing is downloaded and
# the policy that is part of this repository is used.
HF_REPO = ""

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"
DOWNLOADED = CHECKPOINTS / "pretrained" / "model.safetensors"
INCLUDED = CHECKPOINTS / "2026-12-14_17-43-04" / "iter_1500.pt"


def default_checkpoint():
    """The downloaded policy if there is one, else the one in this repository."""
    return DOWNLOADED if DOWNLOADED.exists() else INCLUDED


def load(path, device="cpu"):
    """The weights in a .pt checkpoint or a .safetensors file, for ActorCritic.load_weights()."""
    if Path(path).suffix == ".safetensors":
        return load_file(path, device=str(device))
    return torch.load(path, map_location=device)


def download(repo=None):
    """Fetch model.safetensors from Hugging Face. Returns its path."""
    url = f"https://huggingface.co/{repo or HF_REPO}/resolve/main/model.safetensors"
    # Under another name first, so that a broken download is never used
    part = DOWNLOADED.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response:
        DOWNLOADED.parent.mkdir(parents=True, exist_ok=True)
        with part.open("wb") as file:
            shutil.copyfileobj(response, file)
    load_file(part)  # raises an error if the file is incomplete
    os.replace(part, DOWNLOADED)
    return DOWNLOADED
