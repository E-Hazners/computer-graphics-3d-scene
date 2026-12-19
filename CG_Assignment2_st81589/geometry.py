"""
geometry.py - parametric curved-surface generation for Practical Assignment 2.

Every surface patch is produced as a regular (nv x nu) grid of points P(u, v).
From that grid one common routine derives per-vertex normals, tangents
(for normal mapping), texture coordinates and the triangle index list.

Supported patch types (all described in scene.json):
  revolution      - a 2D profile (lines + cubic Bezier curves, the same path
                    format as in Assignment 1) rotated around the Y axis.
                    Every profile segment becomes its own named surface patch.
  sphere, torus   - special cases of revolution (half circle / full circle).
  superellipsoid  - rounded box (Barr 1981), used for the table top.
  tube            - a circle swept along a cubic Bezier spine using
                    rotation-minimizing frames (double reflection method).
  plane           - flat rectangle (floor only).

Author: Edvards Hazners, student code st81589
"""
import math
import numpy as np


# ---------------------------------------------------------------------------
# Bezier curves
# ---------------------------------------------------------------------------
def bezier(p0, p1, p2, p3, t):
    """Cubic Bezier in Bernstein form, vectorised over t (shape (n,) -> (n, d))."""
    t = np.asarray(t, dtype=float)[:, None]
    u = 1.0 - t
    return (u ** 3) * p0 + 3 * (u ** 2) * t * p1 + 3 * u * (t ** 2) * p2 + (t ** 3) * p3


def bezier_tangent(p0, p1, p2, p3, t):
    """First derivative of the cubic Bezier curve."""
    t = np.asarray(t, dtype=float)[:, None]
    u = 1.0 - t
    return 3 * (u ** 2) * (p1 - p0) + 6 * u * t * (p2 - p1) + 3 * (t ** 2) * (p3 - p2)


# ---------------------------------------------------------------------------
# Generic grid -> mesh conversion
# ---------------------------------------------------------------------------
class PatchMesh:
    """CPU-side mesh of one surface patch: interleaved vertex data + indices."""

    def __init__(self, name, positions, normals, uvs, tangents, indices):
        self.name = name
        self.positions = positions.astype(np.float32)
        self.normals = normals.astype(np.float32)
        self.uvs = uvs.astype(np.float32)
        self.tangents = tangents.astype(np.float32)
        self.indices = indices.astype(np.uint32)

    @property
    def vertex_count(self):
        return len(self.positions)

    @property
    def triangle_count(self):
        return len(self.indices) // 3

    def interleaved(self):
        """x y z | nx ny nz | u v | tx ty tz  -> 11 floats per vertex."""
        return np.hstack([self.positions, self.normals, self.uvs, self.tangents]).astype(np.float32)


def _normalize(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps), n[..., 0]


def grid_to_mesh(name, P, uv_scale=(1.0, 1.0), closed_u=False, flip=False):
    """
    Convert a point grid P[nv, nu, 3] into a triangle mesh.

    Normals are computed numerically as N = dP/du x dP/dv using central
    differences on the grid. This single method works for every parametric
    surface type, so no per-surface analytic derivative is needed.
    """
    nv, nu, _ = P.shape

    # derivative along u (columns); periodic surfaces use wrap-around differences
    if closed_u:
        core = P[:, :-1]                            # last column duplicates the first
        d = np.roll(core, -1, axis=1) - np.roll(core, 1, axis=1)
        dPdu = np.concatenate([d, d[:, :1]], axis=1)
    else:
        dPdu = np.gradient(P, axis=1)
    dPdv = np.gradient(P, axis=0)

    N, length = _normalize(np.cross(dPdu, dPdv))
    if flip:
        N = -N

    # Degenerate rows (poles of a sphere, apex of a cone: dP/du = 0)
    # get the averaged normal of the neighbouring row (points along the axis).
    for r in range(nv):
        bad = length[r] < 1e-9 * max(1.0, float(np.abs(P).max()))
        if bad.any():
            nb = r + 1 if r + 1 < nv else r - 1
            avg = N[nb].mean(axis=0)
            if np.linalg.norm(avg) < 1e-9:
                avg = N[nb][0]
            N[r][bad] = avg / max(np.linalg.norm(avg), 1e-12)

    T, tl = _normalize(dPdu)
    T[tl < 1e-12] = np.array([1.0, 0.0, 0.0])

    uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    uv = np.stack([uu * uv_scale[0], vv * uv_scale[1]], axis=-1)

    # two triangles per grid cell
    idx = np.arange(nv * nu).reshape(nv, nu)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d_ = idx[1:, :-1], idx[1:, 1:]
    tris = np.stack([a, b, d_, a, d_, c], axis=-1).reshape(-1)
    if flip:
        tris = tris.reshape(-1, 3)[:, ::-1].reshape(-1)

    return PatchMesh(name, P.reshape(-1, 3), N.reshape(-1, 3), uv.reshape(-1, 2),
                     T.reshape(-1, 3), tris)


# ---------------------------------------------------------------------------
# Surface constructors - each returns a point grid P[nv, nu, 3]
# ---------------------------------------------------------------------------
def revolve(r, y, nu, u0=0.0, u1=2 * math.pi):
    """
    Surface of revolution around the Y axis.
    r, y : profile samples (length nv). x = r cos(u), z = -r sin(u)
    With the profile traversed bottom -> top, N = dP/du x dP/dv points outward.
    """
    u = np.linspace(u0, u1, nu)
    R = np.asarray(r)[:, None]
    X = R * np.cos(u)[None, :]
    Z = -R * np.sin(u)[None, :]
    Y = np.repeat(np.asarray(y)[:, None], nu, axis=1)
    return np.stack([X, Y, Z], axis=-1)


def profile_segments(spec, samples):
    """
    Split a 2D profile (start + line/bezier segments in (r, y)) into samples.
    Returns a list of (segment_name, r_array, y_array).
    """
    cur = np.array(spec["start"], dtype=float)
    out = []
    for k, seg in enumerate(spec["segments"]):
        end = np.array(seg["to"], dtype=float)
        name = seg.get("name", f"segment_{k + 1}")
        if seg["type"] == "line":
            t = np.linspace(0, 1, max(2, samples // 3))
            pts = cur[None, :] * (1 - t[:, None]) + end[None, :] * t[:, None]
        elif seg["type"] == "bezier":
            c1, c2 = np.array(seg["c1"], float), np.array(seg["c2"], float)
            pts = bezier(cur, c1, c2, end, np.linspace(0, 1, samples))
        else:
            raise ValueError("Unknown profile segment type: " + seg["type"])
        out.append((name, np.maximum(pts[:, 0], 0.0), pts[:, 1]))
        cur = end
    return out


def superellipsoid(a, e1, e2, nu, nv):
    """
    Barr superellipsoid. a = (ax, ay, az) half-sizes, e1 controls the vertical
    roundness, e2 the horizontal roundness (small values -> rounded box).
    """
    def spow(b, e):
        return np.sign(b) * np.abs(b) ** e

    w = np.linspace(-math.pi, math.pi, nu)          # longitude (u)
    eta = np.linspace(-math.pi / 2, math.pi / 2, nv)  # latitude (v), bottom -> top
    W, E = np.meshgrid(w, eta)
    X = a[0] * spow(np.cos(E), e1) * spow(np.cos(W), e2)
    Y = a[1] * spow(np.sin(E), e1)
    Z = -a[2] * spow(np.cos(E), e1) * spow(np.sin(W), e2)
    return np.stack([X, Y, Z], axis=-1)


def rotation_minimizing_frames(points, tangents):
    """
    Double reflection method (Wang et al., 2008): propagates a normal vector
    along a curve with no unnecessary twist (better than Frenet frames, which
    flip at inflection points and are undefined on straight parts).
    """
    T, _ = _normalize(tangents)
    n0 = np.cross(T[0], [0.0, 1.0, 0.0])
    if np.linalg.norm(n0) < 1e-6:
        n0 = np.cross(T[0], [1.0, 0.0, 0.0])
    N = [n0 / np.linalg.norm(n0)]
    for i in range(len(points) - 1):
        v1 = points[i + 1] - points[i]
        c1 = v1 @ v1
        if c1 < 1e-16:
            N.append(N[-1])
            continue
        rL = N[-1] - (2.0 / c1) * (v1 @ N[-1]) * v1
        tL = T[i] - (2.0 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        n = rL - (2.0 / c2) * (v2 @ rL) * v2 if c2 > 1e-16 else rL
        N.append(n / np.linalg.norm(n))
    N = np.array(N)
    B = np.cross(T, N)
    return T, N, B


def tube(spine, r0, r1, nu, nv):
    """Generalised cylinder: circle of radius r(t) swept along a cubic Bezier spine."""
    p = [np.array(c, dtype=float) for c in spine]
    t = np.linspace(0, 1, nv)
    C = bezier(*p, t)
    T, N, B = rotation_minimizing_frames(C, bezier_tangent(*p, t))
    ang = np.linspace(0, 2 * math.pi, nu)
    rad = (r0 + (r1 - r0) * t)[:, None, None]
    ring = np.cos(ang)[None, :, None] * N[:, None, :] + np.sin(ang)[None, :, None] * B[:, None, :]
    return C[:, None, :] + rad * ring


def plane(size_x, size_z, nu, nv):
    x = np.linspace(-size_x / 2, size_x / 2, nu)
    z = np.linspace(size_z / 2, -size_z / 2, nv)
    X, Z = np.meshgrid(x, z)
    return np.stack([X, np.zeros_like(X), Z], axis=-1)


# ---------------------------------------------------------------------------
# Build all PatchMesh objects described by one "patch" entry of scene.json
# ---------------------------------------------------------------------------
def build_patch(spec, quality):
    """
    Returns a list of PatchMesh. A revolution patch returns one mesh per
    profile segment, every other type returns exactly one mesh.
    """
    kind = spec["type"]
    nu = int(spec.get("segments_u", quality["around"]))
    uv_scale = spec.get("uv_scale", [1.0, 1.0])
    name = spec.get("name", kind)
    flip = bool(spec.get("flip", False))

    if kind == "revolution":
        u0, u1 = [math.radians(a) for a in spec.get("arc", [0.0, 360.0])]
        closed = abs(u1 - u0 - 2 * math.pi) < 1e-6
        meshes = []
        for seg_name, r, y in profile_segments(spec["profile"], quality["profile"]):
            P = revolve(r, y, nu, u0, u1)
            meshes.append(grid_to_mesh(f"{name}.{seg_name}", P, uv_scale, closed, flip))
        return meshes

    if kind == "sphere":
        R = spec["radius"]
        nv = int(spec.get("segments_v", quality["around"] // 2))
        phi = np.linspace(0, math.pi, nv)
        P = revolve(R * np.sin(phi), -R * np.cos(phi), nu)
        return [grid_to_mesh(name, P, uv_scale, True, flip)]

    if kind == "torus":
        R, a = spec["major_radius"], spec["minor_radius"]
        u0, u1 = [math.radians(x) for x in spec.get("arc", [0.0, 360.0])]
        nv = int(spec.get("segments_v", quality["around"] // 2))
        phi = np.linspace(0, 2 * math.pi, nv)
        P = revolve(R + a * np.cos(phi), a * np.sin(phi), nu, u0, u1)
        closed = abs(u1 - u0 - 2 * math.pi) < 1e-6
        return [grid_to_mesh(name, P, uv_scale, closed, flip)]

    if kind == "superellipsoid":
        nv = int(spec.get("segments_v", quality["around"]))
        P = superellipsoid(spec["size"], spec["e1"], spec["e2"], nu, nv)
        return [grid_to_mesh(name, P, uv_scale, True, flip)]

    if kind == "tube":
        nv = int(spec.get("segments_v", quality["profile"] * 2))
        P = tube(spec["spine"], spec["radius_start"], spec["radius_end"], nu, nv)
        return [grid_to_mesh(name, P, uv_scale, True, flip)]

    if kind == "plane":
        P = plane(spec["size"][0], spec["size"][1], 2, 2)
        return [grid_to_mesh(name, P, uv_scale, False, flip)]

    raise ValueError("Unknown patch type: " + kind)
