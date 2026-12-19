"""
transforms.py - 4x4 homogeneous matrices for 3D transformations and projections.

Matrices are row-major NumPy arrays acting on column vectors (p' = M @ p).
They are uploaded to OpenGL with transpose=GL_TRUE.

Author: Edvards Hazners, student code st81589
"""
import math
import numpy as np


def identity():
    return np.eye(4, dtype=np.float64)


def translate(x, y, z):
    m = identity()
    m[:3, 3] = (x, y, z)
    return m


def scale(sx, sy, sz):
    return np.diag([sx, sy, sz, 1.0])


def rotate_x(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float)


def rotate_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float)


def rotate_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


def rotate_euler(rx, ry, rz):
    """Euler angles in degrees, M = Rz . Ry . Rx (the X rotation is applied first)."""
    return rotate_z(rz) @ rotate_y(ry) @ rotate_x(rx)


def rotate_axis(axis, deg):
    """Rodrigues' rotation formula: rotation by 'deg' about an arbitrary unit axis."""
    a = np.asarray(axis, dtype=float)
    a = a / (np.linalg.norm(a) or 1.0)
    x, y, z = a
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s, 0],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s, 0],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C, 0],
        [0, 0, 0, 1]], dtype=float)


def shear(xy=0.0, xz=0.0, yx=0.0, yz=0.0, zx=0.0, zy=0.0):
    """Shear: x' = x + xy*y + xz*z, y' = y + yx*x + yz*z, z' = z + zx*x + zy*y."""
    return np.array([[1, xy, xz, 0], [yx, 1, yz, 0], [zx, zy, 1, 0], [0, 0, 0, 1]], dtype=float)


def reflect(fx, fy, fz):
    """Mirror in the YZ / XZ / XY planes (negative scale factors)."""
    return scale(-1.0 if fx else 1.0, -1.0 if fy else 1.0, -1.0 if fz else 1.0)


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def orthographic(left, right, bottom, top, near, far):
    m = identity()
    m[0, 0] = 2 / (right - left)
    m[1, 1] = 2 / (top - bottom)
    m[2, 2] = -2 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:
        s = np.cross(f, (0.0, 0.0, 1.0))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = identity()
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def normal_matrix(model):
    """Inverse-transpose of the upper 3x3 part: keeps normals perpendicular under
    non-uniform scaling, shear and reflection."""
    return np.linalg.inv(model[:3, :3]).T


def srgb_to_linear(c):
    return [float(x) ** 2.2 for x in c]
