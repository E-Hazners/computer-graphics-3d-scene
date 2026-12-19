"""
scene.py - scene description: objects, materials, lights and camera.

Everything is loaded from scene.json. This module holds only CPU-side state
and the transformation logic; OpenGL resources are created in renderer.py.

Author: Edvards Hazners, student code st81589
"""
import copy
import json
import math
import numpy as np

import geometry as geo
import transforms as tf


DEFAULT_MATERIAL = {
    "albedo": [1.0, 1.0, 1.0], "color2": [0.1, 0.1, 0.1],
    "texture": None, "procedural": None, "normal_map": None, "normal_strength": 1.0,
    "specular": 0.5, "shininess": 32.0, "reflectivity": 0.0,
    "uv": {"offset": [0.0, 0.0], "scale": [1.0, 1.0], "rotate": 0.0},
    "uv_anim": {"scroll": [0.0, 0.0], "rotate": 0.0},
}


def merge_material(base, override):
    m = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(m.get(k), dict):
            m[k].update(v)
        else:
            m[k] = v
    return m


def uv_matrix(mat, t):
    """3x3 texture-coordinate transformation: T(offset + scroll*t) . R(rotate) . S(scale).
    Rotation and scale are taken around the texture centre (0.5, 0.5)."""
    uv, anim = mat["uv"], mat["uv_anim"]
    off = np.array(uv.get("offset", [0, 0]), float) + np.array(anim.get("scroll", [0, 0]), float) * t
    ang = math.radians(uv.get("rotate", 0.0) + anim.get("rotate", 0.0) * t)
    sx, sy = uv.get("scale", [1, 1])
    c, s = math.cos(ang), math.sin(ang)
    T = np.array([[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1]], float)
    C = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], float)
    Ci = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]], float)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    S = np.diag([sx, sy, 1.0])
    return T @ C @ R @ S @ Ci


def patch_base_matrix(spec):
    tr = spec.get("transform", {})
    return (tf.translate(*tr.get("translate", [0, 0, 0]))
            @ tf.rotate_euler(*tr.get("rotate", [0, 0, 0]))
            @ tf.scale(*tr.get("scale", [1, 1, 1])))


class Patch:
    """One surface patch instance: mesh + material + its placement inside the object."""

    def __init__(self, mesh, material, base, spin=None, offset=(0, 0, 0)):
        self.mesh = mesh
        self.material = material
        self.base = base                    # translate . rotate . scale (static)
        self.spin = spin                    # optional {"axis", "speed"} self-rotation
        self.offset = tf.translate(*offset)
        self.gpu = None                     # filled by the renderer

    def matrix(self, t, animating):
        """Object-space matrix of the patch: offset . T . Spin(t) . R . S"""
        if self.spin and animating:
            T = tf.translate(*self.base[:3, 3])
            RS = self.base.copy()
            RS[:3, 3] = 0
            spin = tf.rotate_axis(self.spin["axis"], self.spin["speed"] * t)
            return self.offset @ T @ spin @ RS
        return self.offset @ self.base


class SceneObject:
    def __init__(self, spec, quality):
        self.name = spec["name"]
        self.environment = spec.get("environment", False)
        self.init = spec.get("init", {})
        self.anim = spec.get("animation", {})
        obj_mat = merge_material(DEFAULT_MATERIAL, spec.get("material"))
        self.patches = []
        self.surface_names = []
        for p in spec["patches"]:
            mat = merge_material(obj_mat, p.get("material"))
            base = patch_base_matrix(p)
            meshes = geo.build_patch(p, quality)
            if p.get("uv_mode") == "planar_xz":
                for m in meshes:
                    m.uvs = (m.positions[:, [0, 2]] * np.array([1, -1]) * np.array(p.get("uv_scale", [1, 1]))).astype(np.float32)
                    t = np.array([1.0, 0.0, 0.0]) - m.normals * m.normals[:, :1]
                    m.tangents = (t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)).astype(np.float32)
            for offset in p.get("instances", [[0, 0, 0]]):
                for m in meshes:
                    self.patches.append(Patch(m, mat, base, p.get("spin"), offset))
            self.surface_names += [m.name for m in meshes]
        # local bounding sphere (for fast picking rejection)
        pts = np.vstack([(pa.matrix(0, False) @ np.c_[pa.mesh.positions, np.ones(pa.mesh.vertex_count)].T).T[:, :3]
                         for pa in self.patches])
        self.local_center = (pts.min(0) + pts.max(0)) / 2
        self.local_radius = float(np.linalg.norm(pts - self.local_center, axis=1).max())
        self.reset()

    # ---- statistics -----------------------------------------------------
    @property
    def surface_count(self):          # distinct surface patches
        return len(self.surface_names)

    @property
    def surface_instances(self):      # drawn patches (instances included)
        return len(self.patches)

    @property
    def triangle_count(self):
        return sum(p.mesh.triangle_count for p in self.patches)

    @property
    def vertex_count(self):
        return sum(p.mesh.vertex_count for p in self.patches)

    # ---- transformation state ------------------------------------------
    def reset(self):
        i = self.init
        self.position = np.array(i.get("position", [0, 0, 0]), float)
        self.rotation = np.array(i.get("rotation", [0, 0, 0]), float)
        self.scale = np.array(i.get("scale", [1, 1, 1]), float)
        self.shear = np.array(i.get("shear", [0, 0]), float)       # x += a*y, z += b*y
        self.reflect = list(i.get("reflect", [False, False, False]))

    def model(self, t, animating):
        """
        M = T(position + bob) . R(euler + animation) . Shear . S(scale * squash) . Reflect
        Scaling/reflection act first in object space, translation last, so every
        transformation is performed about the object's own origin (base centre).
        """
        pos, rot, sc = self.position.copy(), self.rotation.copy(), self.scale.copy()
        extra = tf.identity()
        a = self.anim
        if animating and a:
            w = 2 * math.pi
            rot[1] += a.get("spin_speed", 0.0) * t
            if "rock_amp" in a:
                extra = tf.rotate_axis(a["rock_axis"], a["rock_amp"] * math.sin(w * a["rock_freq"] * t))
            if "bob_amp" in a:
                pos[1] += a["bob_amp"] * (0.5 + 0.5 * math.sin(w * a["bob_freq"] * t))
            if "hop_amp" in a:
                ph = abs(math.sin(math.pi * a["hop_freq"] * t))
                pos[1] += a["hop_amp"] * ph
                sq = a.get("squash", 0.0) * (1 - ph) ** 4
                sc = sc * np.array([1 + sq, 1 - sq, 1 + sq])
        return (tf.translate(*pos) @ extra @ tf.rotate_euler(*rot)
                @ tf.shear(xy=self.shear[0], zy=self.shear[1])
                @ tf.scale(*sc) @ tf.reflect(*self.reflect))


class Light:
    TYPES = {"directional": 0, "point": 1, "spot": 2}

    def __init__(self, spec):
        self.spec = spec
        self.name = spec["name"]
        self.kind = spec["type"]
        self.anim = spec.get("animation", {})
        self.reset()

    def reset(self):
        s = self.spec
        self.enabled = True
        self.color = list(s.get("color", [1, 1, 1]))
        self.intensity = float(s.get("intensity", 1.0))
        self.azimuth = float(s.get("azimuth", 0.0))
        self.elevation = float(s.get("elevation", 45.0))
        self.position = np.array(s.get("position", [0, 5, 0]), float)
        self.target = np.array(s.get("target", [0, 0, 0]), float)
        self.inner = float(s.get("inner_angle", 15.0))
        self.outer = float(s.get("outer_angle", 25.0))
        self.attenuation = list(s.get("attenuation", [1.0, 0.0, 0.0]))
        self.casts_shadows = bool(s.get("casts_shadows", False))

    def evaluate(self, t, animating):
        """Returns (position, direction, inner, outer) after animation."""
        a, pos, target = self.anim, self.position.copy(), self.target.copy()
        az, inner, outer = self.azimuth, self.inner, self.outer
        if animating:
            az += a.get("azimuth_speed", 0.0) * t
            if "orbit_radius" in a:
                ang = math.radians(a["orbit_speed"] * t)
                c = np.array(a["orbit_center"], float)
                r = a["orbit_radius"]
                pos = c + np.array([r * math.cos(ang), a.get("bob_amp", 0) * math.sin(2 * math.pi * a.get("bob_freq", 0) * t),
                                    -r * math.sin(ang)])
            if "sweep_radius" in a:
                ang = math.radians(a["sweep_speed"] * t)
                target = target + a["sweep_radius"] * np.array([math.cos(ang), 0, math.sin(ang)])
                d = a.get("cone_pulse", 0.0) * math.sin(t)
                inner, outer = inner + d, outer + d
        el = math.radians(self.elevation)
        azr = math.radians(az)
        if self.kind == "directional":
            # direction the light travels (from the sun towards the scene)
            direction = -np.array([math.cos(el) * math.cos(azr), math.sin(el), math.cos(el) * math.sin(azr)])
        else:
            direction = target - pos
        direction = direction / np.linalg.norm(direction)
        return pos, direction, inner, outer


class Camera:
    """Orbit camera (yaw/pitch/distance around a target) or free 'fly' camera."""

    def __init__(self, spec):
        self.spec = spec
        self.reset()

    def reset(self):
        s = self.spec
        self.mode = "orbit"
        self.target = np.array(s["target"], float)
        self.distance = float(s["distance"])
        self.yaw = float(s["yaw"])
        self.pitch = float(s["pitch"])
        self.fov = float(s["fov"])
        self.near, self.far = float(s["near"]), float(s["far"])
        self.orthographic = False
        self.auto_orbit = False
        self.auto_speed = float(s.get("auto_orbit_speed", 10.0))
        self.eye = self.orbit_eye()

    def forward(self):
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        # direction from the eye towards the target
        return -np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])

    def orbit_eye(self):
        return self.target - self.forward() * self.distance

    def set_mode(self, mode):
        if mode == self.mode:
            return
        if mode == "fly":
            self.eye = self.orbit_eye()
        else:
            self.target = self.eye + self.forward() * self.distance
        self.mode = mode

    def view(self):
        if self.mode == "orbit":
            self.eye = self.orbit_eye()
            return tf.look_at(self.eye, self.target)
        return tf.look_at(self.eye, self.eye + self.forward())

    def projection(self, aspect):
        if self.orthographic:
            h = self.distance * math.tan(math.radians(self.fov) / 2)
            return tf.orthographic(-h * aspect, h * aspect, -h, h, -self.far, self.far)
        return tf.perspective(self.fov, aspect, self.near, self.far)


class Scene:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.data = data
        q = data.get("quality", {"around": 64, "profile": 20})
        self.objects = [SceneObject(o, q) for o in data["objects"]]
        self.lights = [Light(l) for l in data["lights"]]
        self.camera = Camera(data["camera"])
        amb = data.get("ambient", {})
        self.ambient_sky = amb.get("sky", [0.2, 0.2, 0.25])
        self.ambient_ground = amb.get("ground", [0.1, 0.1, 0.1])

    @property
    def pickable(self):
        return [o for o in self.objects if not o.environment]
