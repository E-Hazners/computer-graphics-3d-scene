"""
renderer.py - OpenGL 3.3 core-profile renderer (programmable pipeline).

Passes per frame:
  1. Shadow pass   - scene depth rendered from the sun into a 2048x2048 depth texture.
  2. Main pass     - Blinn-Phong lighting for three lights (directional, point, spot)
                     with shadow mapping (3x3 PCF), image / procedural textures,
                     normal mapping, environment reflection and texture transformation.
  3. Skybox        - cube map drawn behind everything (depth = 1).
  4. Gizmos        - unlit markers showing where the lights are.

Author: Edvards Hazners, student code st81589
"""
import ctypes
import os
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403
from PIL import Image

import geometry as geo
import transforms as tf
from scene import uv_matrix

SHADOW_SIZE = 2048

# ---------------------------------------------------------------------------
# GLSL shaders
# ---------------------------------------------------------------------------
MAIN_VS = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in vec3 aTangent;

uniform mat4 uModel, uView, uProj, uLightVP;
uniform mat3 uNormalMat;
uniform mat3 uUVMat;

out vec3 vWorld;
out vec3 vNormal;
out vec3 vTangent;
out vec2 vUV;
out vec4 vLightSpace;

void main() {
    vec4 world  = uModel * vec4(aPos, 1.0);
    vWorld      = world.xyz;
    vNormal     = normalize(uNormalMat * aNormal);
    vTangent    = normalize(mat3(uModel) * aTangent);
    vUV         = (uUVMat * vec3(aUV, 1.0)).xy;      // texture transformation
    vLightSpace = uLightVP * world;
    gl_Position = uProj * uView * world;
}
"""

MAIN_FS = """
#version 330 core
in vec3 vWorld;
in vec3 vNormal;
in vec3 vTangent;
in vec2 vUV;
in vec4 vLightSpace;
out vec4 FragColor;

struct Light {
    int   type;        // 0 directional, 1 point, 2 spot
    bool  enabled;
    vec3  position;
    vec3  direction;   // direction the light travels
    vec3  color;
    float intensity;
    vec3  attenuation; // constant, linear, quadratic
    float cosInner;
    float cosOuter;
};
uniform Light uLights[3];

uniform int   uTexMode;          // -1 unlit, 0 colour, 1 image, 2 checker, 3 stripes
uniform vec3  uAlbedo;
uniform vec3  uColor2;
uniform sampler2D   uTexture;
uniform sampler2D   uNormalMap;
uniform bool  uUseNormalMap;
uniform float uNormalStrength;
uniform sampler2D   uShadowMap;
uniform bool  uShadows;
uniform samplerCube uEnv;
uniform float uSpecular;
uniform float uShininess;
uniform float uReflectivity;
uniform vec3  uCameraPos;
uniform vec3  uAmbientSky;
uniform vec3  uAmbientGround;
uniform bool  uMirrored;         // model matrix has negative determinant
uniform float uHighlight;        // selection rim glow 0..1
uniform float uExposure;

float shadowFactor(vec3 N, vec3 L) {
    vec3 p = vLightSpace.xyz / vLightSpace.w * 0.5 + 0.5;
    if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;
    float bias = max(0.0025 * (1.0 - dot(N, L)), 0.0006);
    vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y) {
            float d = texture(uShadowMap, p.xy + vec2(x, y) * texel).r;
            lit += (p.z - bias > d) ? 0.0 : 1.0;
        }
    return lit / 9.0;   // 3x3 percentage-closer filtering
}

vec3 baseColor(vec2 uv) {
    if (uTexMode == 1) return uAlbedo * texture(uTexture, uv).rgb;
    if (uTexMode == 2) {                                   // anti-aliased checkerboard
        vec2 f = fract(uv) - 0.5;
        vec2 w = fwidth(uv) * 1.5;
        vec2 s = smoothstep(-w, w, f);
        float c = s.x + s.y - 2.0 * s.x * s.y;           // XOR of the two square waves
        return mix(uAlbedo, uColor2, c);
    }
    if (uTexMode == 3) {                                   // smooth stripes
        float s = 0.5 + 0.5 * sin(uv.x * 6.2831853);
        float w = fwidth(uv.x) * 6.0;
        return mix(uColor2, uAlbedo, smoothstep(0.5 - w, 0.5 + w, s));
    }
    return uAlbedo;
}

void main() {
    if (uTexMode == -1) {                                  // unlit gizmo
        FragColor = vec4(pow(uAlbedo, vec3(1.0 / 2.2)), 1.0);
        return;
    }
    vec3 N = normalize(vNormal);
    bool front = gl_FrontFacing;
    if (uMirrored) front = !front;
    if (!front) N = -N;                                    // two-sided lighting

    if (uUseNormalMap) {                                   // tangent-space normal mapping
        vec3 T = normalize(vTangent - dot(vTangent, N) * N);
        vec3 B = cross(N, T);
        vec3 n = texture(uNormalMap, vUV).xyz * 2.0 - 1.0;
        n.xy *= uNormalStrength;
        N = normalize(mat3(T, B, N) * n);
    }

    vec3 V = normalize(uCameraPos - vWorld);
    vec3 albedo = baseColor(vUV);

    // hemispherical ambient light
    vec3 color = albedo * mix(uAmbientGround, uAmbientSky, N.y * 0.5 + 0.5);

    for (int i = 0; i < 3; ++i) {
        if (!uLights[i].enabled) continue;
        vec3 L;
        float att = 1.0;
        if (uLights[i].type == 0) {
            L = -uLights[i].direction;
        } else {
            vec3 d = uLights[i].position - vWorld;
            float dist = length(d);
            L = d / dist;
            vec3 a = uLights[i].attenuation;
            att = 1.0 / (a.x + a.y * dist + a.z * dist * dist);
            if (uLights[i].type == 2) {                    // spotlight cone, soft edge
                float cd = dot(-L, uLights[i].direction);
                att *= smoothstep(uLights[i].cosOuter, uLights[i].cosInner, cd);
            }
        }
        float ndl = max(dot(N, L), 0.0);
        if (ndl <= 0.0 || att <= 0.0) continue;
        vec3 H = normalize(L + V);                         // Blinn-Phong half vector
        float spec = pow(max(dot(N, H), 0.0), uShininess) * uSpecular;
        float sh = 1.0;
        if (i == 0 && uShadows) sh = shadowFactor(N, L);
        color += (albedo * ndl + vec3(spec) * ndl) * uLights[i].color * uLights[i].intensity * att * sh;
    }

    if (uReflectivity > 0.0) {                             // environment reflection + Schlick Fresnel
        vec3 R = reflect(-V, N);
        float F = uReflectivity + (1.0 - uReflectivity) * pow(1.0 - max(dot(N, V), 0.0), 5.0) * uReflectivity;
        color = mix(color, texture(uEnv, R).rgb, clamp(F, 0.0, 1.0));
    }

    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5) * uHighlight;
    color += rim * vec3(1.0, 0.85, 0.2);

    color = vec3(1.0) - exp(-color * uExposure);          // exposure tone mapping
    FragColor = vec4(pow(color, vec3(1.0 / 2.2)), 1.0);   // gamma correction
}
"""

DEPTH_VS = """
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uLightVP, uModel;
void main() { gl_Position = uLightVP * uModel * vec4(aPos, 1.0); }
"""
DEPTH_FS = """
#version 330 core
void main() { }
"""

SKY_VS = """
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uViewRot, uProj;
out vec3 vDir;
void main() {
    vDir = aPos;
    vec4 p = uProj * uViewRot * vec4(aPos, 1.0);
    gl_Position = p.xyww;          // depth = 1.0 -> always behind the scene
}
"""
SKY_FS = """
#version 330 core
in vec3 vDir;
out vec4 FragColor;
uniform samplerCube uEnv;
uniform float uExposure;
void main() {
    vec3 c = texture(uEnv, normalize(vDir)).rgb;
    c = vec3(1.0) - exp(-c * uExposure * 1.6);
    FragColor = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compile_program(vs_src, fs_src):
    def compile_one(src, kind):
        sh = glCreateShader(kind)
        glShaderSource(sh, src)
        glCompileShader(sh)
        if not glGetShaderiv(sh, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(sh).decode())
        return sh
    prog = glCreateProgram()
    shaders = [compile_one(vs_src, GL_VERTEX_SHADER), compile_one(fs_src, GL_FRAGMENT_SHADER)]
    for s in shaders:
        glAttachShader(prog, s)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(prog).decode())
    for s in shaders:
        glDeleteShader(s)
    return Program(prog)


class Program:
    """Shader program with a uniform-location cache and typed setters."""

    def __init__(self, pid):
        self.id = pid
        self.loc = {}

    def u(self, name):
        if name not in self.loc:
            self.loc[name] = glGetUniformLocation(self.id, name)
        return self.loc[name]

    def mat4(self, name, m):
        glUniformMatrix4fv(self.u(name), 1, GL_TRUE, np.asarray(m, np.float32))

    def mat3(self, name, m):
        glUniformMatrix3fv(self.u(name), 1, GL_TRUE, np.asarray(m, np.float32))

    def vec3(self, name, v):
        glUniform3f(self.u(name), *[float(x) for x in v])

    def f(self, name, v):
        glUniform1f(self.u(name), float(v))

    def i(self, name, v):
        glUniform1i(self.u(name), int(v))


class GpuMesh:
    """VAO + VBO (interleaved pos/normal/uv/tangent) + EBO."""

    def __init__(self, mesh):
        data = mesh.interleaved()
        self.count = len(mesh.indices)
        self.vao = glGenVertexArrays(1)
        self.vbo, self.ebo = glGenBuffers(2)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh.indices.nbytes, mesh.indices, GL_STATIC_DRAW)
        stride = 11 * 4
        for loc, size, off in ((0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 3, 8)):
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(off * 4))
        glBindVertexArray(0)

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.count, GL_UNSIGNED_INT, None)

    def delete(self):
        glDeleteVertexArrays(1, [self.vao])
        glDeleteBuffers(2, [self.vbo, self.ebo])


def load_texture_2d(path, srgb):
    img = Image.open(path).convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
    data = np.asarray(img, np.uint8)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    fmt = GL_SRGB8_ALPHA8 if srgb else GL_RGBA8
    glTexImage2D(GL_TEXTURE_2D, 0, fmt, img.width, img.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
    glGenerateMipmap(GL_TEXTURE_2D)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    try:                                   # anisotropic filtering, if the driver offers it
        glTexParameterf(GL_TEXTURE_2D, 0x84FE, 8.0)
    except Exception:
        pass
    return tex


def load_cubemap(paths):
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex)
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_SRGB8, img.width, img.height, 0,
                     GL_RGB, GL_UNSIGNED_BYTE, np.asarray(img, np.uint8))
    for p, v in ((GL_TEXTURE_MIN_FILTER, GL_LINEAR), (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                 (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
                 (GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE)):
        glTexParameteri(GL_TEXTURE_CUBE_MAP, p, v)
    return tex


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
class Renderer:
    def __init__(self, base_dir):
        self.base = base_dir
        self.main = compile_program(MAIN_VS, MAIN_FS)
        self.depth = compile_program(DEPTH_VS, DEPTH_FS)
        self.sky = compile_program(SKY_VS, SKY_FS)
        self.textures = {}
        self.env = None
        self.white = self._solid_texture([255, 255, 255, 255])
        self.flat_normal = self._solid_texture([128, 128, 255, 255])
        self._init_shadow_map()
        self._init_skybox_mesh()
        self.gizmo = GpuMesh(geo.build_patch({"type": "sphere", "radius": 0.13}, {"around": 16, "profile": 8})[0])
        # render switches (changed from the GUI / keyboard)
        self.shadows = True
        self.normal_maps = True
        self.textures_on = True
        self.reflections = True
        self.wireframe = False
        self.exposure = 1.1
        self.light_vp = np.eye(4)

    # ---- resources -----------------------------------------------------
    def _solid_texture(self, rgba):
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, np.array(rgba, np.uint8))
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        return tex

    def _init_shadow_map(self):
        self.shadow_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.shadow_tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0,
                     GL_DEPTH_COMPONENT, GL_FLOAT, None)
        for p, v in ((GL_TEXTURE_MIN_FILTER, GL_NEAREST), (GL_TEXTURE_MAG_FILTER, GL_NEAREST),
                     (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER)):
            glTexParameteri(GL_TEXTURE_2D, p, v)
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, [1.0, 1.0, 1.0, 1.0])
        self.shadow_fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.shadow_fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.shadow_tex, 0)
        glDrawBuffer(GL_NONE)
        glReadBuffer(GL_NONE)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def _init_skybox_mesh(self):
        v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float32)
        idx = np.array([0, 1, 2, 2, 3, 0, 4, 6, 5, 6, 4, 7, 0, 3, 7, 7, 4, 0,
                        1, 5, 6, 6, 2, 1, 3, 2, 6, 6, 7, 3, 0, 4, 5, 5, 1, 0], np.uint32)
        self.sky_vao = glGenVertexArrays(1)
        vbo, ebo = glGenBuffers(2)
        glBindVertexArray(self.sky_vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, v.nbytes, v, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, None)
        glBindVertexArray(0)

    def load_scene(self, scene):
        """Upload textures and every patch mesh of the scene to the GPU."""
        tex_dir = os.path.join(self.base, "textures")
        for name, t in scene.data.get("textures", {}).items():
            if name not in self.textures:
                self.textures[name] = load_texture_2d(os.path.join(tex_dir, t["file"]), t["kind"] == "color")
        if self.env is None:
            self.env = load_cubemap([os.path.join(tex_dir, f) for f in scene.data["skybox"]])
        for obj in scene.objects:
            for p in obj.patches:
                p.gpu = GpuMesh(p.mesh)

    def unload_scene(self, scene):
        for obj in scene.objects:
            for p in obj.patches:
                if p.gpu:
                    p.gpu.delete()
                    p.gpu = None

    # ---- frame ---------------------------------------------------------
    def compute_light_vp(self, sun_dir):
        centre = np.array([0.0, 2.0, 0.0])
        eye = centre - sun_dir * 20.0
        up = (0, 1, 0) if abs(sun_dir[1]) < 0.99 else (0, 0, 1)
        return tf.orthographic(-9, 9, -9, 9, 1.0, 45.0) @ tf.look_at(eye, centre, up)

    def render(self, scene, times, fb_size, selected=None):
        """times = {"obj": (t, on), "light": (t, on), "tex": t} - independent clocks."""
        w, h = fb_size
        cam = scene.camera
        t, animating = times["obj"]
        tex_time = times["tex"]
        glDisable(GL_BLEND)
        glDisable(GL_SCISSOR_TEST)
        glDisable(GL_CULL_FACE)
        lights = [(l, *l.evaluate(*times["light"])) for l in scene.lights]
        sun = next((x for x in lights if x[0].kind == "directional"), None)
        self.light_vp = self.compute_light_vp(sun[2]) if sun else np.eye(4)

        drawables = []
        for obj in scene.objects:
            M = obj.model(t, animating)
            for p in obj.patches:
                drawables.append((obj, p, M @ p.matrix(t, animating)))

        # 1) shadow pass -------------------------------------------------
        if self.shadows and sun and sun[0].enabled:
            glBindFramebuffer(GL_FRAMEBUFFER, self.shadow_fbo)
            glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE)
            glClear(GL_DEPTH_BUFFER_BIT)
            glEnable(GL_POLYGON_OFFSET_FILL)
            glPolygonOffset(2.0, 4.0)
            glUseProgram(self.depth.id)
            self.depth.mat4("uLightVP", self.light_vp)
            for obj, p, M in drawables:
                if obj.environment:
                    continue
                self.depth.mat4("uModel", M)
                p.gpu.draw()
            glDisable(GL_POLYGON_OFFSET_FILL)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)

        # 2) main pass ---------------------------------------------------
        glViewport(0, 0, w, h)
        glClearColor(0.05, 0.06, 0.08, 1)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        view, proj = cam.view(), cam.projection(w / max(h, 1))

        pr = self.main
        glUseProgram(pr.id)
        pr.mat4("uView", view)
        pr.mat4("uProj", proj)
        pr.mat4("uLightVP", self.light_vp)
        pr.vec3("uCameraPos", cam.eye)
        pr.vec3("uAmbientSky", tf.srgb_to_linear(scene.ambient_sky))
        pr.vec3("uAmbientGround", tf.srgb_to_linear(scene.ambient_ground))
        pr.i("uShadows", self.shadows and sun is not None and sun[0].enabled)
        pr.f("uExposure", self.exposure)
        for k, (l, pos, d, inner, outer) in enumerate(lights[:3]):
            b = f"uLights[{k}]."
            pr.i(b + "type", l.TYPES[l.kind])
            pr.i(b + "enabled", l.enabled)
            pr.vec3(b + "position", pos)
            pr.vec3(b + "direction", d)
            pr.vec3(b + "color", tf.srgb_to_linear(l.color))
            pr.f(b + "intensity", l.intensity)
            pr.vec3(b + "attenuation", l.attenuation)
            pr.f(b + "cosInner", np.cos(np.radians(inner)))
            pr.f(b + "cosOuter", np.cos(np.radians(outer)))
        for k in range(len(lights), 3):
            pr.i(f"uLights[{k}].enabled", 0)
        pr.i("uTexture", 0)
        pr.i("uNormalMap", 1)
        pr.i("uShadowMap", 2)
        pr.i("uEnv", 3)
        glActiveTexture(GL_TEXTURE2)
        glBindTexture(GL_TEXTURE_2D, self.shadow_tex)
        glActiveTexture(GL_TEXTURE3)
        glBindTexture(GL_TEXTURE_CUBE_MAP, self.env)

        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if self.wireframe else GL_FILL)
        for obj, p, M in drawables:
            self._set_material(p.material, tex_time)
            pr.mat4("uModel", M)
            pr.mat3("uNormalMat", tf.normal_matrix(M))
            pr.i("uMirrored", np.linalg.det(M[:3, :3]) < 0)
            pr.f("uHighlight", 0.9 if obj is selected else 0.0)
            p.gpu.draw()
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        # 3) light gizmos ------------------------------------------------
        pr.i("uTexMode", -1)
        pr.i("uMirrored", 0)
        for l, pos, d, inner, outer in lights:
            if l.kind == "directional":
                continue
            pr.vec3("uAlbedo", tf.srgb_to_linear(l.color) if l.enabled else [0.15, 0.15, 0.15])
            pr.mat4("uModel", tf.translate(*pos))
            pr.mat3("uNormalMat", np.eye(3))
            self.gizmo.draw()

        # 4) skybox ------------------------------------------------------
        glUseProgram(self.sky.id)
        vr = view.copy()
        vr[:3, 3] = 0
        self.sky.mat4("uViewRot", vr)
        self.sky.mat4("uProj", cam.projection(w / max(h, 1)) if not cam.orthographic
                      else tf.perspective(cam.fov, w / max(h, 1), 0.1, 10))
        self.sky.f("uExposure", self.exposure)
        self.sky.i("uEnv", 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_CUBE_MAP, self.env)
        glBindVertexArray(self.sky_vao)
        glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)
        return lights

    def _set_material(self, m, tex_time):
        pr = self.main
        mode = 0
        tex = self.white
        if self.textures_on:
            if m.get("texture"):
                mode, tex = 1, self.textures[m["texture"]]
            elif m.get("procedural") == "checker":
                mode = 2
            elif m.get("procedural") == "stripes":
                mode = 3
        pr.i("uTexMode", mode)
        pr.vec3("uAlbedo", tf.srgb_to_linear(m["albedo"]))
        pr.vec3("uColor2", tf.srgb_to_linear(m["color2"]))
        pr.mat3("uUVMat", uv_matrix(m, tex_time))
        nm = m.get("normal_map") if self.normal_maps else None
        pr.i("uUseNormalMap", bool(nm))
        pr.f("uNormalStrength", m.get("normal_strength", 1.0))
        pr.f("uSpecular", m["specular"])
        pr.f("uShininess", m["shininess"])
        pr.f("uReflectivity", m["reflectivity"] if self.reflections else 0.0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, tex)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self.textures[nm] if nm else self.flat_normal)
