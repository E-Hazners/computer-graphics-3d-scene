# Computer Graphics – 3D Scene (Practical Assignment 2)

An interactive 3D tabletop scene written in **Python** with **OpenGL 3.3 core profile** (GLSL shaders).
Six objects built from 38 curved parametric surfaces are lit by three different light sources with shadow mapping, textured with image, procedural, normal-map and cube-map textures, and can be transformed with the mouse, the keyboard and an on-screen control panel.

**Video demonstration:** https://failiem.lv/f/tyf478ahsbu9mma4

![Scene overview](docs/preview.jpg)

## Features

| Area | What is implemented |
|---|---|
| Objects | Table, vase, kettle, globe, ring, pawn – 38 surface patches, ~114 000 triangles |
| Curved surfaces | Surfaces of revolution with cubic Bézier profiles, spheres, tori, superellipsoid, swept tubes (rotation-minimising frames) |
| Lights | Directional sun, orbiting point light, sweeping spotlight; Blinn-Phong per pixel; shadow mapping with 3×3 PCF |
| Textures | Image textures, procedural shader textures (checker, stripes), normal maps, cube map (sky + reflections) |
| Texture transformation | 3×3 UV matrix (offset, scale, rotation), animated and editable |
| Scene transformations | Translate, rotate, scale, reflect, shear objects; orbit / fly camera; perspective / orthographic; objects, lights and camera animate simultaneously |
| Interaction | Mouse (ray picking, dragging), keyboard, Dear ImGui control panel, live reload of `scene.json` (F5), screenshots (F12) |
| Data file | Every object, material, light and the camera is described in `scene.json` |

![Objects, lights and camera animated at the same time](docs/animation.jpg)

## Quick start

Requires **Python 3.10+** and a graphics card or driver with OpenGL 3.3.

```bash
git clone https://github.com/E-Hazners/computer-graphics-3d-scene.git
cd computer-graphics-3d-scene/CG_Assignment2_st81589
pip install -r requirements.txt
python main.py
```

The textures are already included. To regenerate them, run `python make_textures.py`.

### Windows executable

Run `build_exe.bat` inside `CG_Assignment2_st81589`. It installs the dependencies and PyInstaller, then creates `dist/CG_Assignment2.exe`. Keep `scene.json` and the `textures` folder next to the exe (the script copies them).

## Controls

Press **H** in the program to print this list to the console.

**Mouse**

| Action | Effect |
|---|---|
| Left click | Select object (ray picking) |
| Left drag on object | Move object on the table |
| Left drag on empty space | Orbit camera (fly mode: look around) |
| Right drag | Rotate selected object |
| Middle drag | Pan camera |
| Wheel / Shift+wheel / Ctrl+wheel | Zoom / scale object / field of view |

**Keyboard**

| Keys | Effect |
|---|---|
| 1–6, Tab | Select object |
| Arrows, PgUp/PgDn | Move object (X/Z, Y) |
| I/K, J/L, U/O | Rotate object about X, Y, Z |
| + / −, [ / ] | Scale / shear object |
| X, Y, Z | Mirror object |
| W A S D, Q E | Move / orbit camera |
| C, P, V | Orbit ↔ fly camera, perspective ↔ orthographic, auto-orbit |
| Space, T | Animate objects + lights, animate textures |
| F1, F2, F3 | Toggle sun, lantern, desk lamp |
| B, N, M, G | Shadows, normal maps, wireframe, hide panel |
| R, Backspace | Reset object, reset scene |
| F5, F12, Esc | Reload `scene.json`, screenshot, quit |

## Project structure

```
CG_Assignment2_st81589/
├── main.py            window, main loop, input, ray picking, ImGui panel
├── renderer.py        OpenGL 3.3 renderer, GLSL shaders, shadow map, skybox
├── scene.py           scene, objects, lights, camera, animation
├── geometry.py        parametric surfaces -> triangle meshes (normals, UVs, tangents)
├── transforms.py      4x4 transformation and projection matrices
├── make_textures.py   procedural texture generator
├── scene.json         data file describing the scene
├── textures/          generated textures and sky cube map
├── requirements.txt
└── build_exe.bat      Windows build script (PyInstaller)
```

## Editing the scene

Objects in `scene.json` are lists of surface patches. For example, a surface of revolution is defined by a 2D profile of lines and cubic Bézier curves in (radius, height):

```json
{"name": "vase", "type": "revolution",
 "profile": {"start": [0.0, 0.0], "segments": [
   {"type": "line",   "to": [0.45, 0.0], "name": "base_bottom"},
   {"type": "bezier", "c1": [1.0, 0.45], "c2": [1.0, 0.95], "to": [0.5, 1.2], "name": "belly"}
 ]}}
```

Change a value while the program is running and press **F5** to see the result immediately.

![Wireframe view of the tessellated surfaces](docs/wireframe.jpg)

## Built with

Python 3 · PyOpenGL · GLFW · NumPy · Pillow · imgui-bundle (Dear ImGui) · PyInstaller

## Author

Edvards Hāzners (st81589) – Computer Graphics module, Practical Assignment 2, 2026.

Released under the [MIT License](LICENSE).
