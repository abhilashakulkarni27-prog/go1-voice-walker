"""Download the trained walking policy from Hugging Face.

    uv run scripts/download_weights.py
    uv run scripts/download_weights.py --repo someone/another-go1-policy

The repo is HF_REPO in src/robot_dog_1/weights.py. Without it, or without internet, the
project uses the policy that is part of this repository, so this script never stops a setup.
"""

import argparse

from robot_dog_1 import weights


def main():
    parser = argparse.ArgumentParser(description="Download the trained policy.")
    parser.add_argument("--repo", default=weights.HF_REPO, help="Hugging Face repo, user/name")
    args = parser.parse_args()
    if not args.repo:
        print("No Hugging Face repo is set yet (HF_REPO in src/robot_dog_1/weights.py).")
    else:
        print(f"Downloading the policy from huggingface.co/{args.repo} ...")
        try:
            print(f"saved {weights.download(args.repo)}")
        except Exception as error:  # no internet, a wrong name, a private repo...
            print(f"Download failed: {error}")
    print(f"The project uses {weights.default_checkpoint()}")


if __name__ == "__main__":
    main()
