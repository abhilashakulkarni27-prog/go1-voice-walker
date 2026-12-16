"""Start the LLM test bench, then open http://127.0.0.1:8000 in a browser.

    uv run scripts/bench.py

Ollama must be running for local models (it usually starts by itself).
"""

import uvicorn

from robot_dog_1.bench.server import create_app

if __name__ == "__main__":
    # 127.0.0.1: only this laptop can open the page, not other devices on the Wi-Fi
    uvicorn.run(create_app(), host="127.0.0.1", port=8000, log_level="warning")
