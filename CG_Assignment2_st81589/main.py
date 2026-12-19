"""
UFCE7A-12-3 Computer Graphics - Practical Assignment 2
Three-dimensional scene representation and its transformation.

Python 3 + OpenGL 3.3 core profile (PyOpenGL, GLSL shaders) + GLFW (window, mouse,
keyboard) + Dear ImGui (imgui-bundle, on-screen control panel).
The scene is described in the data file scene.json.

Author : Edvards Hazners, student code st81589
"""
import math
import os
import sys
import time

if os.getenv("XDG_SESSION_TYPE") == "wayland" and not os.getenv("PYOPENGL_PLATFORM"):
    os.environ["PYOPENGL_PLATFORM"] = "x11"

import numpy as np
import glfw                                   # import before imgui_bundle (uses this glfw)
from OpenGL.GL import *                       # noqa: F401,F403
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
from PIL import Image

from scene import Scene
from renderer import Renderer

WINDOW_W, WINDOW_H = 1280, 800
MOVE_SPEED = 2.0        # object translation, units / s
ROT_SPEED = 90.0        # object rotation, degrees / s
SCALE_RATE = 0.8        # relative scale change / s
SHEAR_RATE = 0.6
CAM_SPEED = 6.0         # fly camera, units / s
CAM_ROT = 70.0          # orbit camera keys, degrees / s

HELP = """
=== CONTROLS ================================================================
MOUSE
  Left click            select object (ray picking)
  Left drag on object   move object on the horizontal plane
  Left drag on empty    orbit camera (orbit mode) / look around (fly mode)
  Right drag            rotate selected object (yaw / pitch)
  Middle drag           pan camera
  Wheel                 zoom camera   Shift+wheel: scale object   Ctrl+wheel: FOV
KEYBOARD - objects
  1..6 / Tab            select object
  Arrows, PgUp/PgDn     translate X / Z, Y
  I/K  J/L  U/O         rotate about X, Y, Z
  + / -                 uniform scale       [ / ]  shear (x += k*y)
  X / Y / Z             reflect (mirror) in X / Y / Z
  R / Backspace         reset selected / reset whole scene
KEYBOARD - camera, lights, rendering
  W A S D  Q E          camera move (fly) or orbit/zoom (orbit)
  C                     camera mode: orbit <-> fly     P  perspective <-> orthographic
  V                     cinematic auto-orbit camera
  Space                 animate objects + lights        T  animate texture transforms
  F1 F2 F3              toggle sun / lantern / desk lamp
  B shadows  N normal maps  M wireframe  G show/hide GUI
  F5 reload scene.json   F12 screenshot   H help   Esc quit
=============================================================================
"""


def base_dir():
    """Folder with the program (works for .py and for a PyInstaller .exe)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Ray picking
# ---------------------------------------------------------------------------
def ray_triangles(origin, d, v0, v1, v2):
    """Moller-Trumbore ray/triangle intersection, vectorised over all triangles.
    Returns the smallest positive distance t, or None."""
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-10
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    s = origin - v0
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
    return float(t[hit].min()) if hit.any() else None


class App:
    def __init__(self, window, path):
        self.window = window
        self.scene_path = path
        self.renderer = Renderer(base_dir())
        self.scene = None
        self.load_scene()
        # clocks: objects, lights and texture transformations are independent
        self.anim_objects = False
        self.anim_lights = False
        self.anim_textures = True
        self.t_obj = self.t_light = self.t_tex = 0.0
        self.show_gui = True
        self.selected = 1 if len(self.scene.pickable) > 1 else 0
        self.drag = None            # 'object', 'orbit', 'rotate', 'pan'
        self.last_cursor = (0.0, 0.0)
        self.drag_plane_y = 0.0
        self.drag_offset = np.zeros(3)
        self.fps = 0.0
        self.status = ""
        self.status_time = 0.0
        self.lights_info = []
        self.pending_screenshot = False
        self.gui_force = None       # optional {"anim","camera","object","lights": bool} to open/close panel sections

    # ---- scene ----------------------------------------------------------
    def load_scene(self):
        new = Scene(self.scene_path)
        if self.scene:
            self.renderer.unload_scene(self.scene)
        self.scene = new
        self.renderer.load_scene(self.scene)
        print(f"Loaded scene from {self.scene_path}")
        for o in self.scene.objects:
            tag = " (environment)" if o.environment else ""
            print(f"  {o.name:8s}{tag}: {o.surface_count:2d} surfaces, {o.surface_instances:2d} drawn patches, "
                  f"{o.vertex_count:6d} vertices, {o.triangle_count:6d} triangles")

    def reload(self):
        """Re-read scene.json; on any error keep running with the old scene."""
        try:
            self.load_scene()
            self.flash("scene.json reloaded")
        except Exception as e:
            self.flash(f"Reload failed: {e}")

    def current(self):
        objs = self.scene.pickable
        return objs[self.selected % len(objs)]

    def times(self):
        return {"obj": (self.t_obj, self.anim_objects), "light": (self.t_light, self.anim_lights), "tex": self.t_tex}

    def flash(self, msg):
        self.status, self.status_time = msg, 2.5
        print(msg)

    # ---- coordinate helpers -------------------------------------------
    def mouse_ray(self, x, y):
        w, h = glfw.get_window_size(self.window)
        cam = self.scene.camera
        inv = np.linalg.inv(cam.projection(w / max(h, 1)) @ cam.view())
        nx, ny = 2 * x / w - 1, 1 - 2 * y / h
        a = inv @ np.array([nx, ny, -1, 1.0])
        b = inv @ np.array([nx, ny, 1, 1.0])
        a, b = a[:3] / a[3], b[:3] / b[3]
        d = b - a
        return a, d / np.linalg.norm(d)

    def pick(self, x, y):
        """Bounding-sphere rejection, then exact Moller-Trumbore test on the triangles."""
        o, d = self.mouse_ray(x, y)
        best, best_i, best_t = None, None, math.inf
        t_obj, anim = self.t_obj, self.anim_objects
        for i, obj in enumerate(self.scene.pickable):
            M = obj.model(t_obj, anim)
            c = (M @ np.append(obj.local_center, 1))[:3]
            r = obj.local_radius * np.linalg.norm(M[:3, :3], axis=0).max()
            oc = o - c
            bq = oc @ d
            if bq * bq - (oc @ oc - r * r) < 0:
                continue
            for p in obj.patches:
                W = M @ p.matrix(t_obj, anim)
                pts = p.mesh.positions @ W[:3, :3].T + W[:3, 3]
                tri = p.mesh.indices.reshape(-1, 3)
                t = ray_triangles(o, d, pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]])
                if t is not None and t < best_t:
                    best, best_i, best_t = obj, i, t
        return best_i, (o + d * best_t if best is not None else None)

    def ray_plane_y(self, x, y, plane_y):
        o, d = self.mouse_ray(x, y)
        if abs(d[1]) < 1e-6:
            return None
        t = (plane_y - o[1]) / d[1]
        return o + d * t if t > 0 else None

    # ---- GLFW callbacks (forwarded to ImGui first) ---------------------
    def on_mouse_button(self, window, button, action, mods):
        self.imgui_impl.mouse_button_callback(window, button, action, mods)
        if imgui.get_io().want_capture_mouse and action == glfw.PRESS:
            return
        x, y = glfw.get_cursor_pos(window)
        if action == glfw.PRESS:
            self.last_cursor = (x, y)
            if button == glfw.MOUSE_BUTTON_LEFT:
                idx, hit = self.pick(x, y)
                if idx is not None and self.scene.pickable[idx].name != "Table":
                    self.selected = idx
                    obj = self.current()
                    self.drag = "object"
                    self.drag_plane_y = hit[1]
                    self.drag_offset = obj.position - hit
                else:
                    if idx is not None:
                        self.selected = idx       # the table can be selected but not dragged
                    self.drag = "orbit"
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                idx, _ = self.pick(x, y)
                if idx is not None:
                    self.selected = idx
                self.drag = "rotate"
            elif button == glfw.MOUSE_BUTTON_MIDDLE:
                self.drag = "pan"
        elif action == glfw.RELEASE:
            self.drag = None

    def on_cursor(self, window, x, y):
        self.imgui_impl.mouse_callback(window, x, y)
        if self.drag is None:
            return
        dx, dy = x - self.last_cursor[0], y - self.last_cursor[1]
        self.last_cursor = (x, y)
        cam, obj = self.scene.camera, self.current()
        if self.drag == "object":
            p = self.ray_plane_y(x, y, self.drag_plane_y)
            if p is not None:
                obj.position[0] = p[0] + self.drag_offset[0]
                obj.position[2] = p[2] + self.drag_offset[2]
        elif self.drag == "orbit":
            cam.yaw -= dx * 0.3
            cam.pitch = float(np.clip(cam.pitch + dy * 0.3, -89, 89))
        elif self.drag == "rotate":
            obj.rotation[1] += dx * 0.5
            obj.rotation[0] += dy * 0.5
        elif self.drag == "pan":
            fwd = cam.forward()
            right = np.cross(fwd, [0, 1, 0])
            right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            k = cam.distance * 0.0015
            move = (-right * dx + up * dy) * k
            if cam.mode == "orbit":
                cam.target += move
            else:
                cam.eye += move

    def on_scroll(self, window, xoff, yoff):
        self.imgui_impl.scroll_callback(window, xoff, yoff)
        if imgui.get_io().want_capture_mouse:
            return
        cam = self.scene.camera
        shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
        ctrl = glfw.get_key(window, glfw.KEY_LEFT_CONTROL) == glfw.PRESS
        if shift:
            obj = self.current()
            obj.scale = np.clip(obj.scale * 1.1 ** yoff, 0.1, 5.0)
        elif ctrl:
            cam.fov = float(np.clip(cam.fov - yoff * 3, 15, 110))
        elif cam.mode == "orbit":
            cam.distance = float(np.clip(cam.distance * 0.9 ** yoff, 2.0, 60.0))
        else:
            cam.eye += cam.forward() * yoff * 0.8

    def on_char(self, window, ch):
        self.imgui_impl.char_callback(window, ch)

    def on_key(self, window, key, scancode, action, mods):
        self.imgui_impl.keyboard_callback(window, key, scancode, action, mods)
        if action != glfw.PRESS or imgui.get_io().want_capture_keyboard:
            return
        sc, obj, cam = self.scene, self.current(), self.scene.camera
        n = len(sc.pickable)
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif glfw.KEY_1 <= key <= glfw.KEY_9 and key - glfw.KEY_1 < n:
            self.selected = key - glfw.KEY_1
        elif key == glfw.KEY_TAB:
            self.selected = (self.selected + 1) % n
        elif key in (glfw.KEY_X, glfw.KEY_Y, glfw.KEY_Z):
            k = {glfw.KEY_X: 0, glfw.KEY_Y: 1, glfw.KEY_Z: 2}[key]
            obj.reflect[k] = not obj.reflect[k]
        elif key == glfw.KEY_R:
            obj.reset()
        elif key == glfw.KEY_BACKSPACE:
            for o in sc.objects:
                o.reset()
            for l in sc.lights:
                l.reset()
            cam.reset()
            self.t_obj = self.t_light = self.t_tex = 0.0
        elif key == glfw.KEY_SPACE:
            self.anim_objects = self.anim_lights = not (self.anim_objects or self.anim_lights)
        elif key == glfw.KEY_T:
            self.anim_textures = not self.anim_textures
        elif key == glfw.KEY_V:
            cam.auto_orbit = not cam.auto_orbit
        elif key == glfw.KEY_C:
            cam.set_mode("fly" if cam.mode == "orbit" else "orbit")
        elif key == glfw.KEY_P:
            cam.orthographic = not cam.orthographic
        elif key in (glfw.KEY_F1, glfw.KEY_F2, glfw.KEY_F3):
            k = key - glfw.KEY_F1
            if k < len(sc.lights):
                sc.lights[k].enabled = not sc.lights[k].enabled
        elif key == glfw.KEY_B:
            self.renderer.shadows = not self.renderer.shadows
        elif key == glfw.KEY_N:
            self.renderer.normal_maps = not self.renderer.normal_maps
        elif key == glfw.KEY_M:
            self.renderer.wireframe = not self.renderer.wireframe
        elif key == glfw.KEY_G:
            self.show_gui = not self.show_gui
        elif key == glfw.KEY_F5:
            self.reload()
        elif key == glfw.KEY_F12:
            self.pending_screenshot = True        # taken after the next frame is drawn
        elif key == glfw.KEY_H:
            print(HELP)

    # ---- continuous keyboard control ----------------------------------
    def poll_keys(self, dt):
        if imgui.get_io().want_capture_keyboard:
            return
        down = lambda *ks: any(glfw.get_key(self.window, k) == glfw.PRESS for k in ks)
        ax = lambda pos, neg: float(down(*pos)) - float(down(*neg))
        obj, cam = self.current(), self.scene.camera
        # object translation / rotation / scale / shear
        obj.position += np.array([ax([glfw.KEY_RIGHT], [glfw.KEY_LEFT]),
                                  ax([glfw.KEY_PAGE_UP], [glfw.KEY_PAGE_DOWN]),
                                  ax([glfw.KEY_DOWN], [glfw.KEY_UP])]) * MOVE_SPEED * dt
        obj.rotation += np.array([ax([glfw.KEY_I], [glfw.KEY_K]),
                                  ax([glfw.KEY_J], [glfw.KEY_L]),
                                  ax([glfw.KEY_U], [glfw.KEY_O])]) * ROT_SPEED * dt
        s = ax([glfw.KEY_EQUAL, glfw.KEY_KP_ADD], [glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT])
        if s:
            obj.scale = np.clip(obj.scale * (1 + SCALE_RATE * dt) ** s, 0.1, 5.0)
        obj.shear[0] = float(np.clip(obj.shear[0] + ax([glfw.KEY_RIGHT_BRACKET], [glfw.KEY_LEFT_BRACKET])
                                     * SHEAR_RATE * dt, -1.5, 1.5))
        # camera
        mx = ax([glfw.KEY_D], [glfw.KEY_A])
        mz = ax([glfw.KEY_W], [glfw.KEY_S])
        my = ax([glfw.KEY_E], [glfw.KEY_Q])
        if cam.mode == "orbit":
            cam.yaw += mx * CAM_ROT * dt
            cam.pitch = float(np.clip(cam.pitch + mz * CAM_ROT * dt, -89, 89))
            cam.distance = float(np.clip(cam.distance * (1 - my * dt), 2.0, 60.0))
        else:
            fwd = cam.forward()
            right = np.cross(fwd, [0, 1, 0])
            right /= np.linalg.norm(right)
            cam.eye += (fwd * mz + right * mx + np.array([0, 1, 0]) * my) * CAM_SPEED * dt

    # ---- GUI (ImGui control panel) --------------------------------------
    def draw_gui(self):
        sc, cam, r = self.scene, self.scene.camera, self.renderer
        imgui.set_next_window_pos(imgui.ImVec2(10, 10), imgui.Cond_.first_use_ever)
        h = glfw.get_window_size(self.window)[1]
        imgui.set_next_window_size(imgui.ImVec2(370, min(h - 20, 900)), imgui.Cond_.first_use_ever)
        imgui.set_next_window_bg_alpha(0.88)
        imgui.begin("Control panel (G = hide)")

        objs = [o for o in sc.objects if not o.environment]
        fps = f"{self.fps:5.1f}" if self.fps > 0 else "  --"
        imgui.text(f"FPS {fps}   objects {len(objs)}   "
                   f"surfaces {sum(o.surface_count for o in objs)}")
        imgui.text(f"triangles {sum(o.triangle_count for o in sc.objects):,}   "
                   f"camera: {cam.mode}, {'ortho' if cam.orthographic else 'perspective'}")
        if self.status_time > 0:
            imgui.text_colored(imgui.ImVec4(1, 0.85, 0.3, 1), self.status)

        self._force_open("anim")
        if imgui.collapsing_header("Animation & rendering", imgui.TreeNodeFlags_.default_open):
            _, self.anim_objects = imgui.checkbox("Animate objects (Space)", self.anim_objects)
            _, self.anim_lights = imgui.checkbox("Animate lights", self.anim_lights)
            _, self.anim_textures = imgui.checkbox("Animate texture transforms (T)", self.anim_textures)
            _, cam.auto_orbit = imgui.checkbox("Cinematic camera orbit (V)", cam.auto_orbit)
            _, r.shadows = imgui.checkbox("Shadows (B)", r.shadows)
            imgui.same_line()
            _, r.normal_maps = imgui.checkbox("Normal maps (N)", r.normal_maps)
            _, r.textures_on = imgui.checkbox("Textures", r.textures_on)
            imgui.same_line()
            _, r.reflections = imgui.checkbox("Reflections", r.reflections)
            imgui.same_line()
            _, r.wireframe = imgui.checkbox("Wire (M)", r.wireframe)
            _, r.exposure = imgui.slider_float("Exposure", r.exposure, 0.3, 3.0)
            if imgui.button("Reload scene.json (F5)"):
                self.reload()
            imgui.same_line()
            if imgui.button("Screenshot (F12)"):
                self.pending_screenshot = True

        self._force_open("camera")
        if imgui.collapsing_header("Camera", imgui.TreeNodeFlags_.default_open):
            if imgui.radio_button("Orbit", cam.mode == "orbit"):
                cam.set_mode("orbit")
            imgui.same_line()
            if imgui.radio_button("Fly", cam.mode == "fly"):
                cam.set_mode("fly")
            imgui.same_line()
            _, cam.orthographic = imgui.checkbox("Orthographic (P)", cam.orthographic)
            _, cam.yaw = imgui.slider_float("Yaw", cam.yaw % 360, 0, 360)
            _, cam.pitch = imgui.slider_float("Pitch", cam.pitch, -89, 89)
            _, cam.distance = imgui.slider_float("Distance", cam.distance, 2, 60)
            _, cam.fov = imgui.slider_float("FOV", cam.fov, 15, 110)

        self._force_open("object")
        if imgui.collapsing_header("Selected object", imgui.TreeNodeFlags_.default_open):
            names = [o.name for o in objs]
            _, self.selected = imgui.combo("Object", self.selected % len(objs), names)
            o = self.current()
            imgui.text(f"{o.surface_count} surfaces, {o.triangle_count:,} triangles")
            _, v = imgui.drag_float3("Position", list(o.position), 0.02)
            o.position[:] = v
            _, v = imgui.drag_float3("Rotation", list(o.rotation), 0.5)
            o.rotation[:] = v
            _, v = imgui.drag_float3("Scale", list(o.scale), 0.01, 0.1, 5.0)
            o.scale[:] = v
            _, v = imgui.drag_float2("Shear xy / zy", list(o.shear), 0.01, -1.5, 1.5)
            o.shear[:] = v
            for k, axis in enumerate("XYZ"):
                _, o.reflect[k] = imgui.checkbox(f"Mirror {axis}", o.reflect[k])
                if k < 2:
                    imgui.same_line()
            imgui.separator_text("Texture transformation (UV matrix)")
            mat = o.patches[-1].material
            uv = mat["uv"]
            _, v = imgui.drag_float2("UV offset", list(uv.get("offset", [0, 0])), 0.01)
            uv["offset"] = v
            _, v = imgui.drag_float2("UV scale", list(uv.get("scale", [1, 1])), 0.02, 0.05, 20)
            uv["scale"] = v
            _, uv["rotate"] = imgui.slider_float("UV rotate", float(uv.get("rotate", 0.0)), -180, 180)
            an = mat["uv_anim"]
            _, v = imgui.drag_float2("UV scroll /s", list(an.get("scroll", [0, 0])), 0.005)
            an["scroll"] = v
            _, an["rotate"] = imgui.slider_float("UV spin deg/s", float(an.get("rotate", 0.0)), -90, 90)
            if imgui.button("Reset object (R)"):
                o.reset()

        self._force_open("lights")
        if imgui.collapsing_header("Lights"):
            for k, l in enumerate(sc.lights):
                imgui.push_id(k)
                imgui.separator_text(f"F{k + 1}  {l.name} ({l.kind})")
                _, l.enabled = imgui.checkbox("On", l.enabled)
                imgui.same_line()
                _, l.intensity = imgui.slider_float("Intensity", l.intensity, 0, 8)
                _, l.color = imgui.color_edit3("Colour", l.color)
                if l.kind == "directional":
                    _, l.azimuth = imgui.slider_float("Azimuth", l.azimuth % 360, 0, 360)
                    _, l.elevation = imgui.slider_float("Elevation", l.elevation, 5, 89)
                else:
                    _, v = imgui.drag_float3("Position", list(l.position), 0.05)
                    l.position[:] = v
                if l.kind == "spot":
                    _, v = imgui.drag_float3("Target", list(l.target), 0.05)
                    l.target[:] = v
                    _, l.outer = imgui.slider_float("Cone angle", l.outer, 5, 60)
                    l.inner = min(l.inner, l.outer - 1)
                imgui.pop_id()
        imgui.end()

    def _force_open(self, key):
        if self.gui_force is not None and key in self.gui_force:
            imgui.set_next_item_open(self.gui_force[key], imgui.Cond_.always)

    # ---- frame ----------------------------------------------------------
    def update(self, dt):
        if self.anim_objects:
            self.t_obj += dt
        if self.anim_lights:
            self.t_light += dt
        if self.anim_textures:
            self.t_tex += dt
        cam = self.scene.camera
        if cam.auto_orbit:
            cam.yaw += cam.auto_speed * dt
        self.status_time = max(0.0, self.status_time - dt)
        self.poll_keys(dt)

    def render(self):
        fb = glfw.get_framebuffer_size(self.window)
        self.lights_info = self.renderer.render(self.scene, self.times(), fb, self.current())
        self.imgui_impl.process_inputs()
        imgui.new_frame()
        if self.show_gui:
            self.draw_gui()
        imgui.render()
        self.imgui_impl.render(imgui.get_draw_data())
        if self.pending_screenshot:                # read the back buffer before it is swapped
            self.pending_screenshot = False
            self.screenshot()

    def screenshot(self, path=None):
        w, h = glfw.get_framebuffer_size(self.window)
        glReadBuffer(GL_BACK)
        data = glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE)
        img = Image.frombytes("RGB", (w, h), data).transpose(Image.FLIP_TOP_BOTTOM)
        if path is None:
            folder = os.path.join(base_dir(), "screenshots")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, time.strftime("shot_%Y%m%d_%H%M%S.png"))
        img.save(path)
        self.flash(f"Screenshot saved: {os.path.basename(path)}")
        return path


def create_window(w=WINDOW_W, h=WINDOW_H, visible=True):
    if not glfw.init():
        sys.exit("Could not initialise GLFW")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.SAMPLES, 4)
    glfw.window_hint(glfw.VISIBLE, visible)
    window = glfw.create_window(w, h, "Computer Graphics - Assignment 2 - 3D scene (H = help)", None, None)
    if not window:
        glfw.terminate()
        sys.exit("Could not create an OpenGL 3.3 window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    glEnable(GL_MULTISAMPLE)
    return window


def make_app(window):
    imgui.create_context()
    imgui.get_io().set_ini_filename("")
    app = App(window, os.path.join(base_dir(), "scene.json"))
    app.imgui_impl = GlfwRenderer(window, attach_callbacks=False)
    glfw.set_key_callback(window, app.on_key)
    glfw.set_char_callback(window, app.on_char)
    glfw.set_mouse_button_callback(window, app.on_mouse_button)
    glfw.set_cursor_pos_callback(window, app.on_cursor)
    glfw.set_scroll_callback(window, app.on_scroll)
    return app


def main():
    window = create_window()
    app = make_app(window)
    print(f"OpenGL {glGetString(GL_VERSION).decode()} | {glGetString(GL_RENDERER).decode()}")
    print(HELP)
    last, acc, frames = glfw.get_time(), 0.0, 0
    while not glfw.window_should_close(window):
        now = glfw.get_time()
        dt, last = min(now - last, 0.1), now
        acc += dt
        frames += 1
        if acc >= 0.5:
            app.fps, acc, frames = frames / acc, 0.0, 0
        glfw.poll_events()
        if 0 in glfw.get_framebuffer_size(window):     # minimised: nothing to draw, aspect would be 0
            glfw.wait_events_timeout(0.1)
            continue
        app.update(dt)
        app.render()
        glfw.swap_buffers(window)
    app.imgui_impl.shutdown()
    glfw.terminate()


if __name__ == "__main__":
    main()
