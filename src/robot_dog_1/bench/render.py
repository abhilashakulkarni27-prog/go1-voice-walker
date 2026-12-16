"""Thread C of the test bench: draws the newest pose with MuJoCo and makes it a JPEG.

It has its own copy of the model on the CPU and only reads the pose box of Bench, so it
never touches the simulator on the GPU. An OpenGL context belongs to the thread that made
it, so the renderer is created inside run(), not in __init__.
"""

import io
import threading
import time

import robot_dog_1.robot  # noqa: F401  first: it sets MUJOCO_GL

import mujoco
import numpy as np
from PIL import Image

from robot_dog_1.bench.core import Latest
from robot_dog_1.sim import GO1_SCENE

LOOK_HEIGHT = 0.25  # m, the camera looks at this height above the floor
TRAIL_SPACING = 0.05  # m, a new trail point when the robot has moved this far
TRAIL_POINTS = 3000  # per path (150 m), the oldest points are dropped after that
TRUE_COLOUR = np.array([0.95, 0.5, 0.0, 1.0], dtype=np.float32)  # orange, like the videos
BELIEVED_COLOUR = np.array([0.1, 0.3, 0.9, 1.0], dtype=np.float32)  # blue
TOP_SIZE = 240  # pixels, the top view in the corner
TOP_MIN_SPAN = 8.0  # m, the top view shows at least this much floor


class Renderer(threading.Thread):
    def __init__(self, pose, width=960, height=540, fps=25, quality=80):
        super().__init__(name="renderer", daemon=True)
        self.pose = pose  # the Latest box that Bench writes
        self.size, self.period, self.quality = (width, height), 1 / fps, quality
        self.frame = Latest()  # JPEG bytes, read by the server
        self._lock = threading.Lock()
        # Camera: in "follow" mode it looks at the robot, in "free" mode at a fixed point
        self.camera = {"mode": "follow", "azimuth": 120.0, "elevation": -20.0, "distance": 2.5,
                       "lookat": [0.0, 0.0, LOOK_HEIGHT]}  # fmt: skip
        self._camera_version = 0
        self.show_top = True  # the small top view in the corner
        self.trails = {"true": [], "believed": []}  # (x, y) points on the floor, in world axes
        self._last_time = 0.0

    def move_camera(self, mode=None, dx=0.0, dy=0.0, zoom=0.0, top=None):
        """Called by the server: dx, dy are mouse moves in pixels, zoom is scroll steps."""
        with self._lock:
            if top is not None:
                self.show_top = bool(top)
            c = self.camera
            if mode in ("follow", "free"):
                c["mode"] = mode
            c["azimuth"] -= 0.3 * dx
            c["elevation"] = min(-5.0, max(-89.0, c["elevation"] - 0.3 * dy))
            c["distance"] = min(20.0, max(0.8, c["distance"] * 1.1**zoom))
            self._camera_version += 1

    def run(self):
        width, height = self.size
        model = mujoco.MjModel.from_xml_path(str(GO1_SCENE))
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height, width, max_geom=10000)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        top_renderer = mujoco.Renderer(model, TOP_SIZE, TOP_SIZE, max_geom=10000)
        top_camera = mujoco.MjvCamera()
        top_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        # Straight down (-90 exactly would leave "up" undefined), with +x pointing up the
        # picture. Then +y is to the left, the same axes as the robot at the start.
        top_camera.azimuth, top_camera.elevation = 0.0, -89.9
        fovy = np.radians(model.vis.global_.fovy)
        drawn = None  # (pose version, camera version) of the last picture

        while True:
            began = time.perf_counter()
            (qpos, state), version = self.pose.get()
            with self._lock:
                c = dict(self.camera)
                if qpos is not None and c["mode"] == "follow":
                    self.camera["lookat"] = [qpos[0], qpos[1], LOOK_HEIGHT]
                    c["lookat"] = self.camera["lookat"]
                now = (version, self._camera_version)
            if qpos is not None and now != drawn:  # nothing new: no need to draw again
                drawn = now
                self._grow_trails(qpos, state)
                data.qpos[:] = qpos
                mujoco.mj_kinematics(model, data)  # positions of all parts from qpos
                camera.azimuth, camera.elevation = c["azimuth"], c["elevation"]
                camera.distance, camera.lookat[:] = c["distance"], c["lookat"]
                renderer.update_scene(data, camera=camera)
                self._draw_trail(renderer.scene, self.trails["true"], TRUE_COLOUR, 0.012, 0.004)
                self._draw_trail(renderer.scene, self.trails["believed"], BELIEVED_COLOUR, 0.005, 0.008)
                pixels = renderer.render()
                if self.show_top:
                    top = self._top_view(top_renderer, top_camera, data, qpos, fovy)
                    pixels = pixels.copy()
                    pixels[8 : 12 + TOP_SIZE, 8 : 12 + TOP_SIZE] = 40  # dark frame
                    pixels[10 : 10 + TOP_SIZE, 10 : 10 + TOP_SIZE] = top
                self.frame.put(self._jpeg(pixels))
            time.sleep(max(0.0, self.period - (time.perf_counter() - began)))

    def _top_view(self, renderer, camera, data, qpos, fovy):
        """Looking down from high up. Zooms out so the whole path and the robot fit."""
        points = self.trails["true"] + self.trails["believed"] + [(qpos[0], qpos[1])]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        span = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.3 + 1.0
        span = max(span, TOP_MIN_SPAN)
        camera.lookat[:] = ((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, 0.0)
        camera.distance = span / 2 / np.tan(fovy / 2)  # so that `span` metres fill the picture
        renderer.update_scene(data, camera=camera)
        width = span / 150  # about 2 pixels wide at any zoom
        self._draw_trail(renderer.scene, self.trails["true"], TRUE_COLOUR, width, 0.004)
        self._draw_trail(renderer.scene, self.trails["believed"], BELIEVED_COLOUR, width / 2, 0.008)
        return renderer.render()

    def _grow_trails(self, qpos, state):
        if state["time"] < self._last_time:  # the clock went back: the robot was reset
            for points in self.trails.values():
                points.clear()
        self._last_time = state["time"]
        for name, point in (("true", qpos[:2]), ("believed", state["believed_world"])):
            points = self.trails[name]
            if not points or np.hypot(point[0] - points[-1][0], point[1] - points[-1][1]) > TRAIL_SPACING:
                points.append((point[0], point[1]))
                del points[:-TRAIL_POINTS]

    @staticmethod
    def _draw_trail(scene, points, colour, width, height):
        """Flat capsules from point to point, lying on the floor at `height` metres."""
        for a, b in zip(points, points[1:]):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                np.eye(3).flatten(), colour)  # fmt: skip
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                                 np.array([a[0], a[1], height]), np.array([b[0], b[1], height]))  # fmt: skip
            scene.ngeom += 1

    def _jpeg(self, pixels):
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=self.quality)
        return buffer.getvalue()
