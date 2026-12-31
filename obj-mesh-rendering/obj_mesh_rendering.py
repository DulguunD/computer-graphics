
"""
OBJ Mesh Rendering with Smooth Phong Shading

An interactive OpenGL application that loads Wavefront OBJ models,
maps 2D textures onto 3D surfaces, and computes smooth per-fragment
illumination using multiple point lights.

Features:
    - Wavefront OBJ parsing and triangulation
    - Bounding-box mesh normalization
    - Texture mapping with mipmap filtering
    - Smooth Phong shading using vertex normals
    - Mouse-controlled rotation and zoom
    - GPU-based rendering with OpenGL and GLSL

Dependencies:
    pip install numpy glfw PyOpenGL Pillow
"""

import ctypes
import math
import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image


# ==============================================================================
# CONFIGURATION
# ==============================================================================

OBJ_FILE = "Cat.obj"
TEX_FILE = "Cat.tga"
WINDOW_WIDTH, WINDOW_HEIGHT = 900, 700


# ==============================================================================
# WAVEFRONT OBJ PARSER & MESH NORMALIZATION
# ==============================================================================

def unpack_face_vertex(token, raw_v, raw_vt, raw_vn, out_v, out_vt, out_vn):
    """
    Resolve an OBJ face token into its corresponding vertex position,
    texture coordinate, and normal.

    OBJ stores these attributes using independent index arrays.
    Expanding them into matching output arrays allows the mesh
    to be rendered using glDrawArrays.
    """
    indices = token.split('/')

    # Convert the OBJ's positive, one-based vertex index to a NumPy index.
    v_idx = int(indices[0]) - 1
    out_v.append(raw_v[v_idx])

    # Use a default UV coordinate when texture coordinates are missing.
    if len(indices) > 1 and indices[1]:
        out_vt.append(raw_vt[int(indices[1]) - 1])
    else:
        out_vt.append([0.0, 0.0])

    # Use an upward-facing default normal when no normal is specified.
    if len(indices) > 2 and indices[2]:
        out_vn.append(raw_vn[int(indices[2]) - 1])
    else:
        out_vn.append([0.0, 1.0, 0.0])


def load_obj(filename):
    """
    Parse an ASCII Wavefront OBJ file containing triangular or
    quadrilateral faces into float32 arrays of positions, UVs,
    and vertex normals.
    """
    raw_v, raw_vt, raw_vn = [], [], []
    vertices, uvs, normals = [], [], []

    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue

            parts = line.strip().split()

            if not parts:
                continue

            tag = parts[0]

            # OBJ stores positions, texture coordinates, and normals separately.
            if tag == 'v':
                raw_v.append([
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3])
                ])

            elif tag == 'vt':
                raw_vt.append([
                    float(parts[1]),
                    float(parts[2])
                ])

            elif tag == 'vn':
                raw_vn.append([
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3])
                ])

            elif tag == 'f':
                face_tokens = parts[1:]

                # Emit the first triangle using the original vertex order.
                for idx in [0, 1, 2]:
                    unpack_face_vertex(
                        face_tokens[idx],
                        raw_v, raw_vt, raw_vn,
                        vertices, uvs, normals
                    )

                # Split a quadrilateral along the diagonal from vertex 0 to 2.
                # OpenGL can then render both triangles using GL_TRIANGLES.
                if len(face_tokens) == 4:
                    for idx in [0, 2, 3]:
                        unpack_face_vertex(
                            face_tokens[idx],
                            raw_v, raw_vt, raw_vn,
                            vertices, uvs, normals
                        )
    return (
        np.array(vertices, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(normals, dtype=np.float32),
    )


def standardize_mesh(vertices):
    """
    Center the mesh at the origin and uniformly scale its largest
    dimension to fit within [-0.8, 0.8].
    """
    min_pt = vertices.min(axis=0)
    max_pt = vertices.max(axis=0)

    # Translate the bounding-box center to the origin.
    center = (min_pt + max_pt) / 2.0
    vertices -= center

    # Uniform scaling preserves the original proportions of the model.
    max_extent = np.max(max_pt - min_pt)

    if max_extent > 0:
        scale = 1.6 / max_extent
        vertices *= scale

    return vertices


# ==============================================================================
# GLSL SHADERS — SMOOTH PHONG SHADING
# ==============================================================================

VERTEX_SHADER_SRC = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec2 aUv;
layout (location = 2) in vec3 aNormal;

uniform mat4 uModelView;
uniform mat4 uPersp;

out vec3 vPoint;
out vec2 vUv;
out vec3 vNormal;

void main() {
    // Transform positions into eye space so lighting calculations
    // use the same coordinate system as the camera and lights.
    vPoint = (uModelView * vec4(aPos, 1.0)).xyz;

    // Apply perspective projection to obtain clip-space coordinates.
    gl_Position = uPersp * vec4(vPoint, 1.0);

    // UV coordinates are interpolated across each triangle.
    vUv = aUv;

    // Use w = 0 because normals represent directions rather than positions.
    // Translation therefore has no effect on the transformed normal.
    // The model-view matrix contains only rotation and translation.
    vNormal = normalize((uModelView * vec4(aNormal, 0.0)).xyz);
}
"""


FRAGMENT_SHADER_SRC = """
#version 330 core

in vec3 vPoint;
in vec2 vUv;
in vec3 vNormal;

out vec4 FragColor;

uniform sampler2D uTexture;

uniform int uNumLights;
uniform vec3 uLights[8];

uniform float uAmb = 0.25;
uniform float uDif = 0.70;
uniform float uSpc = 0.40;

void main() {
    // Interpolation can change the length of vertex normals.
    // Renormalize them to obtain unit-length surface directions.
    vec3 N = normalize(vNormal);

    // The camera is located at the origin in eye space.
    vec3 E = normalize(-vPoint);

    float totalDiffuse = 0.0;
    float totalSpecular = 0.0;

    // Accumulate illumination from each point light independently.
    for (int i = 0; i < uNumLights; i++) {
        // Direction from the current surface point toward the light.
        vec3 L = normalize(uLights[i] - vPoint);

        // Lambertian diffuse reflection depends on the angle
        // between the surface normal and the light direction.
        totalDiffuse += max(0.0, dot(N, L));

        // Phong specular reflection produces view-dependent highlights.
        // The exponent controls the concentration of the highlight.
        vec3 R = reflect(-L, N);
        totalSpecular += pow(max(0.0, dot(R, E)), 32.0);
    }

    // Sample the texture using the interpolated UV coordinates.
    vec3 texColor = texture(uTexture, vUv).rgb;

    // Combine ambient, diffuse, and specular illumination.
    float lighting = min(1.0, uAmb + uDif * totalDiffuse)
                   + uSpc * totalSpecular;

    // Modulate the sampled texture color by the lighting intensity.
    FragColor = vec4(lighting * texColor, 1.0);
}
"""


# ==============================================================================
# CAMERA STATE & MATRIX TRANSFORMATIONS
# ==============================================================================

class CameraState:
    """Stores rotation, viewing distance, and mouse interaction state."""

    def __init__(self):
        self.rot_x = 15.0
        self.rot_y = -30.0
        self.distance = 2.6

        self.dragging = False
        self.last_x = 0.0
        self.last_y = 0.0


def perspective_matrix(fov_deg, aspect, z_near, z_far):
    """
    Construct a perspective projection matrix from the vertical
    field of view, aspect ratio, and near/far clipping planes.
    """
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)

    M = np.zeros((4, 4), dtype=np.float32)

    # Adjust horizontal scaling to preserve proportions across aspect ratios.
    M[0, 0] = f / aspect
    M[1, 1] = f

    # Map camera-space depth into OpenGL's clip-space depth range.
    M[2, 2] = (z_far + z_near) / (z_near - z_far)
    M[2, 3] = (2.0 * z_far * z_near) / (z_near - z_far)

    # Set clip-space w to -z, enabling perspective division.
    M[3, 2] = -1.0

    return M


def modelview_matrix(cam):
    """Construct the model-view matrix from rotation and viewing distance."""

    rx = math.radians(cam.rot_x)
    ry = math.radians(cam.rot_y)

    # Pitch rotation around the X-axis.
    Rx = np.array([
        [1, 0, 0, 0],
        [0, math.cos(rx), -math.sin(rx), 0],
        [0, math.sin(rx), math.cos(rx), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)

    # Yaw rotation around the Y-axis.
    Ry = np.array([
        [math.cos(ry), 0, math.sin(ry), 0],
        [0, 1, 0, 0],
        [-math.sin(ry), 0, math.cos(ry), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)

    # Move the model along negative Z so it lies in front of the camera.
    T = np.eye(4, dtype=np.float32)
    T[2, 3] = -cam.distance

    # Apply yaw first, then pitch, followed by translation into eye space.
    return T @ Rx @ Ry


# ==============================================================================
# TEXTURE LOADING & GPU ALLOCATION
# ==============================================================================

def load_texture(filepath):
    """
    Load an RGB image using Pillow and upload it as an OpenGL
    texture with mipmap-based filtering.
    """
    # Pillow uses a top-left image origin, while OpenGL texture
    # coordinates conventionally use a bottom-left origin.
    img = Image.open(filepath).convert("RGB")
    img = img.transpose(Image.FLIP_TOP_BOTTOM)

    img_data = np.ascontiguousarray(
        np.array(img, dtype=np.uint8)
    )

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)

    # RGB rows contain three bytes per pixel and may not be
    # divisible by four. Byte alignment prevents incorrect row reads.
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

    # Repeat the texture when UV coordinates extend outside [0, 1].
    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT
    )
    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT
    )

    # Trilinear minification reduces aliasing when the model is distant.
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_LINEAR_MIPMAP_LINEAR
    )

    # Bilinear magnification smooths enlarged texture samples.
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_LINEAR
    )

    # Upload the image pixels into GPU texture memory.
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGB,
        img.width,
        img.height,
        0,
        GL_RGB,
        GL_UNSIGNED_BYTE,
        img_data
    )

    # Generate progressively smaller texture levels for minification.
    glGenerateMipmap(GL_TEXTURE_2D)

    glBindTexture(GL_TEXTURE_2D, 0)

    return tex_id


# ==============================================================================
# MAIN RENDERING APPLICATION
# ==============================================================================

def main():
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    # Request a modern OpenGL 3.3 core-profile context.
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(
        glfw.OPENGL_PROFILE,
        glfw.OPENGL_CORE_PROFILE
    )

    # Forward compatibility is required for core-profile contexts on macOS.
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL_TRUE)

    window = glfw.create_window(
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
        "OBJ Mesh Rendering | Smooth Phong Shading",
        None,
        None
    )

    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)

    # Depth testing ensures that closer surfaces occlude farther surfaces.
    glEnable(GL_DEPTH_TEST)

    # Bind a VAO before shader compilation to support core-profile
    # shader program validation, particularly on macOS.
    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)

    cam = CameraState()

    # --------------------------------------------------------------------------
    # Mouse Interaction
    # --------------------------------------------------------------------------

    def mouse_button_cb(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            cam.dragging = (action == glfw.PRESS)
            cam.last_x, cam.last_y = glfw.get_cursor_pos(win)

    def cursor_pos_cb(win, xpos, ypos):
        if cam.dragging:
            dx = xpos - cam.last_x
            dy = ypos - cam.last_y

            # Horizontal movement controls yaw; vertical movement controls pitch.
            # The sensitivity converts cursor displacement into rotation angles.
            cam.rot_y += dx * 0.4
            cam.rot_x += dy * 0.4

            cam.last_x, cam.last_y = xpos, ypos

    def scroll_cb(win, xoffset, yoffset):
        # Adjust viewing distance while preventing excessive zoom.
        cam.distance = max(
            0.8,
            min(10.0, cam.distance - yoffset * 0.2)
        )

    glfw.set_mouse_button_callback(window, mouse_button_cb)
    glfw.set_cursor_pos_callback(window, cursor_pos_cb)
    glfw.set_scroll_callback(window, scroll_cb)

    # --------------------------------------------------------------------------
    # Shader Compilation
    # --------------------------------------------------------------------------

    program = compileProgram(
        compileShader(VERTEX_SHADER_SRC, GL_VERTEX_SHADER),
        compileShader(FRAGMENT_SHADER_SRC, GL_FRAGMENT_SHADER),
    )

    # --------------------------------------------------------------------------
    # Mesh Loading & GPU Buffers
    # --------------------------------------------------------------------------

    vertices, uvs, normals = load_obj(OBJ_FILE)

    if len(vertices) == 0:
        raise RuntimeError(f"No mesh vertices loaded from {OBJ_FILE}")

    vertices = standardize_mesh(vertices)

    # Interleave vertex attributes into a single contiguous buffer:
    # [x, y, z, u, v, nx, ny, nz]
    # Each vertex contains eight float32 values, totaling 32 bytes.
    interleaved = np.hstack(
        (vertices, uvs, normals)
    ).astype(np.float32)

    interleaved = np.ascontiguousarray(interleaved)

    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)

    # Upload static geometry once rather than transferring it every frame.
    glBufferData(
        GL_ARRAY_BUFFER,
        interleaved.nbytes,
        interleaved,
        GL_STATIC_DRAW
    )

    stride = 8 * interleaved.itemsize

    # Attribute 0: vertex position — three floats at byte offset 0.
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE,
        stride, ctypes.c_void_p(0)
    )
    glEnableVertexAttribArray(0)

    # Attribute 1: texture coordinates — two floats at byte offset 12.
    glVertexAttribPointer(
        1, 2, GL_FLOAT, GL_FALSE,
        stride, ctypes.c_void_p(12)
    )
    glEnableVertexAttribArray(1)

    # Attribute 2: vertex normal — three floats at byte offset 20.
    glVertexAttribPointer(
        2, 3, GL_FLOAT, GL_FALSE,
        stride, ctypes.c_void_p(20)
    )
    glEnableVertexAttribArray(2)

    # The VAO retains the vertex attribute layout for subsequent draw calls.
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    texture_id = load_texture(TEX_FILE)

    # --------------------------------------------------------------------------
    # Shader Uniforms & Lighting
    # --------------------------------------------------------------------------

    # Cache uniform locations to avoid repeated lookups during rendering.
    u_mv_loc = glGetUniformLocation(program, "uModelView")
    u_persp_loc = glGetUniformLocation(program, "uPersp")
    u_num_lights_loc = glGetUniformLocation(program, "uNumLights")
    u_lights_loc = glGetUniformLocation(program, "uLights")
    u_tex_loc = glGetUniformLocation(program, "uTexture")

    # Two fixed eye-space point lights illuminate the model from
    # different directions, improving visibility of surface details.
    lights = np.array([
        [2.5, 3.0, 3.0],
        [-2.5, -1.5, 2.0],
    ], dtype=np.float32)

    # --------------------------------------------------------------------------
    # Render Loop
    # --------------------------------------------------------------------------

    while not glfw.window_should_close(window):
        glfw.poll_events()

        # Use framebuffer dimensions to support high-DPI displays.
        fb_w, fb_h = glfw.get_framebuffer_size(window)

        # Skip rendering while the framebuffer has no drawable area.
        if fb_w == 0 or fb_h == 0:
            continue

        glViewport(0, 0, fb_w, fb_h)

        # Reset color and depth information before rendering each frame.
        glClearColor(0.12, 0.14, 0.18, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glUseProgram(program)

        # Recalculate projection and model-view matrices to reflect
        # window resizing and the latest mouse interaction.
        aspect = fb_w / fb_h

        persp = perspective_matrix(
            45.0, aspect, 0.1, 100.0
        )

        mv = modelview_matrix(cam)

        # Transpose row-major NumPy matrices during uniform upload
        # to match OpenGL's column-major matrix convention.
        glUniformMatrix4fv(
            u_persp_loc, 1, GL_TRUE, persp
        )

        glUniformMatrix4fv(
            u_mv_loc, 1, GL_TRUE, mv
        )

        # Upload the number and positions of active point lights.
        glUniform1i(u_num_lights_loc, len(lights))
        glUniform3fv(u_lights_loc, len(lights), lights)

        # Associate the texture sampler with texture unit zero.
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, texture_id)
        glUniform1i(u_tex_loc, 0)

        # The OBJ parser expands faces into individual triangle vertices,
        # allowing the mesh to be rendered without an element buffer.
        glBindVertexArray(vao)
        glDrawArrays(GL_TRIANGLES, 0, len(vertices))
        glBindVertexArray(0)

        # Present the completed frame using double buffering.
        glfw.swap_buffers(window)

    # --------------------------------------------------------------------------
    # Resource Cleanup
    # --------------------------------------------------------------------------

    # Release GPU resources before destroying the OpenGL context.
    glDeleteVertexArrays(1, [vao])
    glDeleteBuffers(1, [vbo])
    glDeleteTextures(1, [texture_id])
    glDeleteProgram(program)

    glfw.terminate()


if __name__ == "__main__":
    main()
