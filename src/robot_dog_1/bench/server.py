"""Thread B of the test bench: the web server (FastAPI), on 127.0.0.1 only.

    WebSocket /ws   live, both ways: commands and Stop in; frames, events, state out
    GET /           the page (static/index.html)
    /api/...        ask once, get one answer: models, LLM settings, prompt versions,
                    saved test-suite runs

Every open page is a Client with its own outbox, and one task (pump) that sends it.
Events and state wait in order and none are dropped. A frame is only the newest one:
if the page has not taken the last frame yet, the new one replaces it.
"""

import asyncio
import json
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from robot_dog_1.bench.core import SUITE_RUNS, Bench  # first: it loads robot.py, which sets MUJOCO_GL

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from robot_dog_1.bench import prompts, voice
from robot_dog_1.bench.render import Renderer

STATIC = Path(__file__).parent / "static"
FPS = 25
STATE_HZ = 10
OLLAMA = "http://localhost:11434"


class Client:
    """One open page."""

    def __init__(self, ws):
        self.ws = ws
        self.texts = deque()  # JSON messages, sent in order
        self.frame = None  # only the newest JPEG
        self.wake = asyncio.Event()

    def send_json(self, message):
        self.texts.append(json.dumps(message, default=str))
        self.wake.set()

    def send_frame(self, jpeg):
        self.frame = jpeg  # an older frame that was not sent yet is dropped
        self.wake.set()

    async def pump(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.texts:
                await self.ws.send_text(self.texts.popleft())
            if self.frame is not None:
                frame, self.frame = self.frame, None
                await self.ws.send_bytes(frame)


def create_app():
    clients = set()
    hub = {}  # bench and renderer, made when the server starts

    def broadcast(message):
        for client in list(clients):
            client.send_json(message)

    async def send_events(events):
        while True:
            broadcast(await events.get())

    async def send_frames(renderer):
        sent = 0
        while True:
            jpeg, version = renderer.frame.get()
            if version != sent:
                sent = version
                for client in list(clients):
                    client.send_frame(jpeg)
            await asyncio.sleep(1 / FPS)

    async def send_state(bench):
        sent = 0
        while True:
            (_qpos, state), version = bench.pose.get()
            if version != sent:
                sent = version
                broadcast({"type": "state"} | state)
            await asyncio.sleep(1 / STATE_HZ)

    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        events = asyncio.Queue()

        def emit(event):  # called by the worker thread: hand the event to this loop
            loop.call_soon_threadsafe(events.put_nowait, event)

        bench = Bench(emit)
        print("Loading the robot and the policy...")
        await asyncio.to_thread(bench.ready.wait)
        renderer = Renderer(bench.pose)
        renderer.start()
        hub.update(bench=bench, renderer=renderer)
        tasks = [
            asyncio.create_task(send_events(events)),
            asyncio.create_task(send_frames(renderer)),
            asyncio.create_task(send_state(bench)),
        ]
        print("Test bench ready: http://127.0.0.1:8000")
        yield
        for task in tasks:
            task.cancel()

    app = FastAPI(lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def always_fresh(request, call_next):
        """Tell the browser to check for a newer page file every time, instead of using
        an old copy. Unchanged files still come from its cache (answer 304, no body)."""
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    async def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/models")
    async def models():
        """The models installed in Ollama, from its own list."""

        def ask():
            with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as answer:
                return [m["name"] for m in json.load(answer)["models"]]

        try:
            return {"models": sorted(await asyncio.to_thread(ask))}
        except OSError as error:
            return {"models": [], "error": f"Ollama did not answer at {OLLAMA}: {error}"}

    @app.post("/api/llm")
    async def llm(settings: dict = Body(...)):
        """New LLM settings. "api_key" is saved in .env; an empty one keeps the old key."""
        api_key = str(settings.pop("api_key", "") or "").strip()
        hub["bench"].configure(settings=settings, api_key=api_key)
        return {"ok": True}

    @app.get("/api/prompts")
    async def prompt_list():
        return {"names": prompts.names(), "active": hub["bench"].prompt_name}

    @app.get("/api/prompts/{name}")
    async def prompt_get(name: str):
        try:
            prompt, reminder = prompts.load(name)
        except (OSError, ValueError):
            raise HTTPException(404, f"no prompt version {name}")
        return {"name": name, "prompt": prompt, "reminder": reminder}

    @app.post("/api/prompts/use")
    async def prompt_use(body: dict = Body(...)):
        """Use this text now. With "save": true it becomes a new version first."""
        prompt, reminder = str(body["prompt"]), str(body["reminder"])
        name = body.get("name")
        if body.get("save"):
            same = [n for n in prompts.names() if prompts.load(n) == (prompt, reminder)]
            name = same[0] if same else prompts.save(prompt, reminder)  # no copies
        elif name and name in prompts.names() and prompts.load(name) != (prompt, reminder):
            name = None  # edited but not saved
        hub["bench"].configure(prompt=prompt, prompt_name=name or "unsaved", reminder=reminder)
        return {"ok": True, "name": name or "unsaved", "names": prompts.names()}

    @app.post("/api/transcribe")
    async def transcribe(request: Request):
        """The body is the recorded audio. Runs in its own thread: the page stays live."""
        audio = await request.body()
        if not audio:
            raise HTTPException(400, "no audio")
        try:
            return await asyncio.to_thread(voice.transcribe, audio)
        except ImportError:
            raise HTTPException(500, "Whisper is not installed: run  uv sync --extra voice")
        except Exception as error:
            raise HTTPException(500, f"{type(error).__name__}: {error}")

    @app.get("/api/suites")
    async def suite_list():
        """Saved test-suite runs, newest first, without the details of each test."""
        found = []
        for path in sorted(SUITE_RUNS.glob("*.json"), reverse=True) if SUITE_RUNS.exists() else []:
            data = json.loads(path.read_text())
            found.append({k: data.get(k) for k in
                          ("file", "suite", "model", "prompt_name", "passed", "total", "started", "stopped")}
                         | {"done": len(data.get("results", []))})  # fmt: skip
        return {"suites": found}

    @app.get("/api/suites/{file}")
    async def suite_get(file: str):
        path = SUITE_RUNS / Path(file).name  # .name: never a path outside the folder
        if not path.exists():
            raise HTTPException(404, f"no saved suite {file}")
        return json.loads(path.read_text())

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        await ws.accept()
        bench, renderer = hub["bench"], hub["renderer"]
        client = Client(ws)
        clients.add(client)
        client.send_json({
            "type": "hello", "settings": bench.public_settings(), "busy": bench.busy,
            "history": list(bench.history), "camera": renderer.camera,
            "top": renderer.show_top, "suite": bench.suite,
        })  # fmt: skip
        jpeg, _ = renderer.frame.get()
        if jpeg:  # the robot may be standing still, so no new frame would come
            client.send_frame(jpeg)
        pump = asyncio.create_task(client.pump())
        try:
            while True:
                message = await ws.receive_json()
                kind = message.get("type")
                if kind == "command" and str(message.get("text", "")).strip():
                    bench.command(str(message["text"]).strip())
                elif kind == "stop":
                    bench.stop()
                elif kind == "reset":
                    bench.reset()
                elif kind == "run_suite":
                    bench.run_suite(str(message.get("suite")), bool(message.get("fast", True)))
                elif kind == "clear_chat":
                    bench.clear_chat()
                elif kind == "camera":
                    renderer.move_camera(
                        message.get("mode"), float(message.get("dx", 0)),
                        float(message.get("dy", 0)), float(message.get("zoom", 0)),
                        message.get("top"),
                    )  # fmt: skip
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(client)
            pump.cancel()

    return app
