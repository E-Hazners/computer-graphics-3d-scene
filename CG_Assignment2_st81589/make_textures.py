"""
make_textures.py - generates every texture image used by the scene.

All textures are created procedurally (fractal value noise), so the project
contains no third-party images. Run once before main.py:  python make_textures.py

Output folder: textures/
  wood.png, wood_normal.png      - table wood (albedo + tangent-space normal map)
  marble.png                     - vase
  globe.png                      - equirectangular "planet" map for the globe
  hammered_normal.png            - dented metal normal map for the kettle
  sky_px.png ... sky_nz.png      - 6 faces of the sky cube map

Author: Edvards Hazners, student code st81589
"""
import os
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
rng = np.random.default_rng(81589)          # fixed seed -> identical textures every run


def tileable_noise(w, h, cells_x, cells_y):
    """One octave of value noise that wraps seamlessly (random lattice tiled 3x3,
    bicubic up-sampled, centre cropped)."""
    lattice = rng.random((cells_y, cells_x)).astype(np.float32)
    big = np.tile(lattice, (3, 3))
    img = Image.fromarray(big, mode="F").resize((w * 3, h * 3), Image.BICUBIC)
    return np.asarray(img)[h:2 * h, w:2 * w]


def fbm(w, h, base=4, octaves=5, aspect=1.0):
    """Fractal Brownian motion: sum of noise octaves with halving amplitude."""
    total, amp, norm = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        cx = int(base * aspect * 2 ** o)
        cy = int(base * 2 ** o)
        total += amp * tileable_noise(w, h, max(cx, 1), max(cy, 1))
        norm += amp
        amp *= 0.5
    t = total / norm
    return (t - t.min()) / (t.max() - t.min())


def lerp_color(c0, c1, t):
    t = t[..., None]
    return np.asarray(c0) * (1 - t) + np.asarray(c1) * t


def save_rgb(arr, name):
    Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT, name))


def height_to_normal(hgt, strength):
    """Tangent-space normal map from a height field (Sobel-like central differences)."""
    dx = (np.roll(hgt, -1, axis=1) - np.roll(hgt, 1, axis=1)) * strength
    dy = (np.roll(hgt, -1, axis=0) - np.roll(hgt, 1, axis=0)) * strength
    n = np.stack([-dx, dy, np.ones_like(hgt)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def make_wood(size=1024):
    y = np.linspace(0, 1, size, endpoint=False)[:, None]
    warp = fbm(size, size, base=3, octaves=5, aspect=0.25)
    rings = np.sin((y * 14 + warp * 2.5) * 2 * np.pi) * 0.5 + 0.5
    grain = fbm(size, size, base=6, octaves=4, aspect=0.05)
    t = np.clip(0.65 * rings ** 1.5 + 0.35 * grain, 0, 1)
    rgb = lerp_color([0.52, 0.31, 0.15], [0.80, 0.56, 0.33], t)
    save_rgb(rgb, "wood.png")
    save_rgb(height_to_normal(0.6 * rings + 0.4 * grain, 2.5), "wood_normal.png")


def make_marble(size=1024):
    x = np.linspace(0, 1, size, endpoint=False)[None, :]
    turb = fbm(size, size, base=4, octaves=6)
    veins = np.abs(np.sin((x * 3 + turb * 4.0) * np.pi)) ** 0.35
    rgb = lerp_color([0.42, 0.44, 0.50], [0.95, 0.94, 0.92], veins)
    save_rgb(rgb, "marble.png")


def make_globe(w=2048, h=1024):
    land = fbm(w, h, base=4, octaves=6, aspect=2.0)
    lat = np.abs(np.linspace(-1, 1, h))[:, None]
    ocean = lerp_color([0.03, 0.12, 0.35], [0.10, 0.35, 0.65], np.clip(land / 0.55, 0, 1))
    hills = np.clip((land - 0.55) / 0.45, 0, 1)
    ground = lerp_color([0.20, 0.50, 0.18], [0.60, 0.48, 0.28], hills)
    is_land = (land > 0.55)[..., None]
    rgb = np.where(is_land, ground, ocean)
    ice = np.clip((lat - 0.82) / 0.06, 0, 1)[..., None]
    rgb = rgb * (1 - ice) + np.array([0.93, 0.95, 0.98]) * ice
    save_rgb(rgb, "globe.png")


def make_hammered(size=512):
    dents = fbm(size, size, base=16, octaves=2)
    save_rgb(height_to_normal(dents, 6.0), "hammered_normal.png")


def make_sky(size=512):
    """Cube map faces. Each pixel is converted to a 3D direction (OpenGL cube map
    conventions) and coloured by its elevation; clouds are projected noise."""
    s = (np.arange(size) + 0.5) / size * 2 - 1
    S, T = np.meshgrid(s, s)
    one = np.ones_like(S)
    faces = {
        "px": (one, -T, -S), "nx": (-one, -T, S),
        "py": (S, one, T), "ny": (S, -one, -T),
        "pz": (S, -T, one), "nz": (-S, -T, -one),
    }
    cloud_tex = fbm(1024, 1024, base=5, octaves=5)
    for name, (x, y, z) in faces.items():
        d = np.stack([x, y, z], axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        el = d[..., 1]
        sky = lerp_color([0.78, 0.86, 0.95], [0.20, 0.42, 0.80], np.clip(el, 0, 1) ** 0.6)
        ground = lerp_color([0.55, 0.58, 0.52], [0.22, 0.26, 0.20], np.clip(-el * 3, 0, 1))
        rgb = np.where((el >= 0)[..., None], sky, ground)
        # clouds: project upper hemisphere onto a plane y = 1
        up = np.clip(el, 0.02, 1)
        u = ((d[..., 0] / up) * 0.15 + 0.5) % 1.0
        v = ((d[..., 2] / up) * 0.15 + 0.5) % 1.0
        c = cloud_tex[(v * 1023).astype(int), (u * 1023).astype(int)]
        cover = np.clip((c - 0.5) * 3, 0, 1) * np.clip(el * 6, 0, 1)
        rgb = rgb * (1 - cover[..., None]) + cover[..., None] * 0.97
        save_rgb(rgb, f"sky_{name}.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    for fn in (make_wood, make_marble, make_globe, make_hammered, make_sky):
        fn()
        print("generated:", fn.__name__)
    print("Textures written to", OUT)


if __name__ == "__main__":
    main()
