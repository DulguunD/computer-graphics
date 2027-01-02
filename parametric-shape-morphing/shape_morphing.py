
"""
Parametric Shape Morphing: Sphere to Capsule

An interactive OpenGL application that smoothly transforms a
tessellated sphere into a capsule using corresponding parametric
vertices and interpolated surface normals.

Features:
    - Procedural sphere and capsule geometry generation
    - Shared parametric grid and indexed mesh topology
    - Configurable tessellation resolution
    - Smoothstep-based morphing animation
    - Vertex position and surface normal interpolation
    - Multi-light smooth Phong shading
    - Solid and wireframe rendering modes
    - Mouse-controlled orbit camera
    - Dynamic GPU buffer updates

Dependencies:
    python -m pip install numpy glfw PyOpenGL
"""

import sys
import ctypes
import numpy as np
import glfw
from OpenGL.GL import *


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Parametric grid resolution.
N_LAT = 40
N_LON = 60

# Select wireframe or solid shaded rendering before launching.
W = True

# Angular frequency of the morphing animation in radians per second.
ANIM_SPEED = 0.8

# Shared radius and height of the capsule's cylindrical section.
RADIUS = 0.55
HEIGHT = 0.90


# ==============================================================================
# GLSL SHADERS
# ==============================================================================

VERTEX_SHADER_SRC = """#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;

uniform mat4 uModelView;
uniform mat4 uPersp;

out vec3 vPoint;
out vec3 vNormal;

void main() {
    // Transform vertex positions into eye space for lighting calculations.
    vPoint = (uModelView * vec4(aPos, 1.0)).xyz;

    // Apply perspective projection to obtain clip-space coordinates.
    gl_Position = uPersp * vec4(vPoint, 1.0);

    // Normals represent directions, so w = 0 excludes translation.
    // The model-view matrix contains only rotation and translation.
    vNormal = normalize((uModelView * vec4(aNormal, 0.0)).xyz);
}
"""


FRAGMENT_SHADER_SRC = """#version 330 core

in vec3 vPoint;
in vec3 vNormal;

out vec4 FragColor;

// Light positions are supplied in eye space.
uniform vec3 uLightPositions[3];

// Material color and Phong reflection coefficients.
uniform vec3 uBaseColor = vec3(0.25, 0.65, 0.95);
uniform float uAmb = 0.20;
uniform float uDif = 0.75;
uniform float uSpc = 0.45;

void main() {
    // Rasterization interpolates vertex normals across each triangle.
    // Renormalize them before computing per-fragment illumination.
    vec3 N = normalize(vNormal);

    // The camera is located at the origin in eye space.
    vec3 E = normalize(-vPoint);

    float totalDiffuse = 0.0;
    float totalSpecular = 0.0;

    // Accumulate diffuse and specular contributions from three point lights.
    for (int i = 0; i < 3; i++) {
        vec3 L = normalize(uLightPositions[i] - vPoint);

        // Lambertian diffuse reflection depends on the angle
        // between the surface normal and the light direction.
        float diff = max(0.0, dot(N, L));
        totalDiffuse += diff;

        // Phong specular reflection produces view-dependent highlights.
        // The exponent controls the concentration of the highlight.
        vec3 R = reflect(-L, N);
        float specAngle = max(0.0, dot(R, E));
        totalSpecular += pow(specAngle, 32.0);
    }

    // Combine ambient, diffuse, and specular illumination.
    float lighting = min(1.0, uAmb + uDif * totalDiffuse)
                   + uSpc * totalSpecular;

    FragColor = vec4(lighting * uBaseColor, 1.0);
}
"""


# ==============================================================================
# PARAMETRIC GEOMETRY & TESSELLATION
# ==============================================================================

def generate_tessellated_shapes(n_lat, n_lon, radius, height):
    """
    Generate sphere and capsule meshes over an identical parametric grid.

    Both shapes contain the same number of vertices and share an index
    buffer, establishing a one-to-one vertex correspondence for morphing.

    Returns:
        sphere_verts: Sphere vertex positions.
        sphere_normals: Sphere surface normals.
        capsule_verts: Capsule vertex positions.
        capsule_normals: Capsule surface normals.
        index_array: Shared triangle connectivity.
    """

    num_verts = (n_lat + 1) * (n_lon + 1)

    sphere_verts = np.zeros((num_verts, 3), dtype=np.float32)
    sphere_normals = np.zeros((num_verts, 3), dtype=np.float32)

    capsule_verts = np.zeros((num_verts, 3), dtype=np.float32)
    capsule_normals = np.zeros((num_verts, 3), dtype=np.float32)

    half_h = height / 2.0
    vert_idx = 0

    for i in range(n_lat + 1):

        # The vertical parameter progresses from the south to the north pole.
        v = float(i) / float(n_lat)

        for j in range(n_lon + 1):

            # The horizontal parameter completes one revolution around Y.
            u = float(j) / float(n_lon)

            # Convert normalized parameters into spherical angles.
            theta = 2.0 * np.pi * u
            pi_sphere = np.pi * v - np.pi / 2.0

            cos_t = np.cos(theta)
            sin_t = np.sin(theta)

            # ------------------------------------------------------------------
            # Sphere Geometry
            # ------------------------------------------------------------------

            # Evaluate the spherical parameterization at longitude theta
            # and latitude pi_sphere.
            x = radius * np.cos(pi_sphere) * cos_t
            y = radius * np.sin(pi_sphere)
            z = radius * np.cos(pi_sphere) * sin_t

            sphere_verts[vert_idx] = [x, y, z]

            # For a sphere centered at the origin, the outward unit normal
            # is the radial position vector divided by the sphere radius.
            sphere_normals[vert_idx] = (
                sphere_verts[vert_idx] / radius
            )

            # ------------------------------------------------------------------
            # Capsule Geometry
            # ------------------------------------------------------------------

            # Divide the vertical parameter into three regions:
            # [0.00, 0.25): Lower hemisphere
            # [0.25, 0.75]: Cylindrical body
            # (0.75, 1.00]: Upper hemisphere

            if v < 0.25:

                # Remap the lower quarter of the grid to a hemisphere
                # and translate its center downward by half the cylinder height.
                pi_shifted_down = 2 * np.pi * v - np.pi / 2

                cos_pi_down = np.cos(pi_shifted_down)
                sin_pi_down = np.sin(pi_shifted_down)

                x = radius * cos_pi_down * cos_t
                y = radius * sin_pi_down - half_h
                z = radius * cos_pi_down * sin_t

                capsule_verts[vert_idx] = [x, y, z]

                # The normal is radial relative to the hemisphere's center.
                # Translating the hemisphere does not change its normals.
                capsule_normals[vert_idx] = [
                    cos_pi_down * cos_t,
                    sin_pi_down,
                    cos_pi_down * sin_t
                ]

            elif v > 0.75:

                # Remap the upper quarter of the grid to a hemisphere
                # and translate its center upward by half the cylinder height.
                pi_shifted_up = 2 * np.pi * (v - 0.75)

                cos_pi_up = np.cos(pi_shifted_up)
                sin_pi_up = np.sin(pi_shifted_up)

                x = radius * cos_pi_up * cos_t
                y = radius * sin_pi_up + half_h
                z = radius * cos_pi_up * sin_t

                capsule_verts[vert_idx] = [x, y, z]

                capsule_normals[vert_idx] = [
                    cos_pi_up * cos_t,
                    sin_pi_up,
                    cos_pi_up * sin_t
                ]

            else:

                # Remap the middle half of the grid to the cylinder's
                # vertical interval [-half_h, half_h].
                t_c = (v - 0.25) / 0.5

                x = radius * cos_t
                y = -half_h + t_c * height
                z = radius * sin_t

                capsule_verts[vert_idx] = [x, y, z]

                # Cylinder normals point radially outward in the XZ plane.
                # Their vertical component is zero.
                capsule_normals[vert_idx] = [
                    cos_t, 0, sin_t
                ]

            vert_idx += 1

    # --------------------------------------------------------------------------
    # Shared Triangle Connectivity
    # --------------------------------------------------------------------------

    indices = []

    for i in range(n_lat):
        for j in range(n_lon):

            # Convert two-dimensional grid coordinates into linear indices.
            # Each grid cell has four corners arranged across adjacent rows.
            A = i * (n_lon + 1) + j
            B = (i + 1) * (n_lon + 1) + j
            C = (i + 1) * (n_lon + 1) + (j + 1)
            D = i * (n_lon + 1) + (j + 1)

            # Split each quadrilateral along the A-C diagonal.
            # Both target shapes use the same triangle connectivity.
            indices.extend([A, B, C, A, C, D])

    index_array = np.array(indices, dtype=np.uint32)

    # Each grid cell contributes two triangles, or six indices.
    if index_array.size != 6 * n_lat * n_lon:
        raise RuntimeError("Invalid tessellation index count.")

    return (
        sphere_verts,
        sphere_normals,
        capsule_verts,
        capsule_normals,
        index_array
    )


# ==============================================================================
# SMOOTHSTEP EASING
# ==============================================================================

def smoothstep(t):
    """
    Apply cubic Hermite easing to an interpolation parameter.

    The polynomial 3t² - 2t³ has zero first derivatives at both
    endpoints, producing smooth acceleration and deceleration.
    """

    t = np.clip(t, 0.0, 1.0)

    return 3 * t**2 - 2 * t**3


# ==============================================================================
# INTERACTIVE CAMERA & MATRIX TRANSFORMATIONS
# ==============================================================================

class ArcballCamera:
    """Mouse-controlled orbit camera using pitch and yaw rotations."""

    def __init__(self, distance=3.2):
        self.distance = distance

        self.rot_x = 15.0
        self.rot_y = -35.0

        self.last_x = 0.0
        self.last_y = 0.0
        self.is_dragging = False

    def on_press(self, x, y):
        """Begin tracking mouse movement."""

        self.is_dragging = True
        self.last_x = x
        self.last_y = y

    def on_release(self):
        """Stop camera rotation when the mouse button is released."""

        self.is_dragging = False

    def on_drag(self, x, y):
        """Convert cursor displacement into angular camera movement."""

        if not self.is_dragging:
            return

        dx = x - self.last_x
        dy = y - self.last_y

        self.last_x = x
        self.last_y = y

        # Horizontal movement controls yaw; vertical movement controls pitch.
        self.rot_y += dx * 0.4
        self.rot_x += dy * 0.4

        # Limit pitch to avoid crossing the vertical poles.
        self.rot_x = np.clip(self.rot_x, -89.0, 89.0)

    def get_view_matrix(self):
        """Construct the model-view matrix from rotation and distance."""

        rad_x = np.radians(self.rot_x)
        rad_y = np.radians(self.rot_y)

        # Rotation around the X-axis.
        Rx = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, np.cos(rad_x), -np.sin(rad_x), 0.0],
            [0.0, np.sin(rad_x), np.cos(rad_x), 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float32)

        # Rotation around the Y-axis.
        Ry = np.array([
            [np.cos(rad_y), 0.0, np.sin(rad_y), 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-np.sin(rad_y), 0.0, np.cos(rad_y), 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float32)

        # Translate the model along negative Z into the camera's view.
        T = np.identity(4, dtype=np.float32)
        T[2, 3] = -self.distance

        # Apply yaw, followed by pitch and eye-space translation.
        return T @ Rx @ Ry


def make_perspective(fov_rad, aspect, near, far):
    """
    Construct a perspective projection matrix from the vertical
    field of view, aspect ratio, and clipping planes.
    """

    tan_half = np.tan(fov_rad / 2.0)

    res = np.zeros((4, 4), dtype=np.float32)

    # Account for the framebuffer aspect ratio to preserve proportions.
    res[0, 0] = 1.0 / (aspect * tan_half)
    res[1, 1] = 1.0 / tan_half

    # Map eye-space depth into OpenGL's clip-space depth range.
    res[2, 2] = -(far + near) / (far - near)
    res[2, 3] = -(2.0 * far * near) / (far - near)

    # Set clip-space w to -z for perspective division.
    res[3, 2] = -1.0

    return res


# ==============================================================================
# SHADER COMPILATION & LINKING
# ==============================================================================

def compile_shader(source, shader_type):
    """Compile a GLSL shader and report compilation errors."""

    shader = glCreateShader(shader_type)

    glShaderSource(shader, source)
    glCompileShader(shader)

    if not glGetShaderiv(shader, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(shader).decode())

    return shader


def build_program():
    """Compile and link the vertex and fragment shaders."""

    vs = compile_shader(
        VERTEX_SHADER_SRC, GL_VERTEX_SHADER
    )

    fs = compile_shader(
        FRAGMENT_SHADER_SRC, GL_FRAGMENT_SHADER
    )

    prog = glCreateProgram()

    glAttachShader(prog, vs)
    glAttachShader(prog, fs)
    glLinkProgram(prog)

    if not glGetProgramiv(prog, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(prog).decode())

    # Individual shader objects are no longer needed after linking.
    glDeleteShader(vs)
    glDeleteShader(fs)

    return prog


# ==============================================================================
# MAIN APPLICATION
# ==============================================================================

def main():

    # Validate the configured tessellation resolution and geometry dimensions.
    if not (8 <= N_LAT <= 120 and 8 <= N_LON <= 120):
        raise ValueError("N_LAT and N_LON must be between 8 and 120.")

    if RADIUS <= 0 or HEIGHT < 0:
        raise ValueError("Radius must be positive and height nonnegative.")

    if not glfw.init():
        sys.exit("Failed to initialize GLFW.")

    # Request an OpenGL 3.3 core-profile context.
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)

    glfw.window_hint(
        glfw.OPENGL_PROFILE,
        glfw.OPENGL_CORE_PROFILE
    )

    # Enable forward compatibility for macOS OpenGL contexts.
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, GL_TRUE)

    window = glfw.create_window(
        900,
        750,
        "Parametric Shape Morphing | Sphere to Capsule",
        None,
        None
    )

    if not window:
        glfw.terminate()
        sys.exit("Failed to create GLFW window.")

    glfw.make_context_current(window)

    # Depth testing ensures correct visibility of overlapping surfaces.
    glEnable(GL_DEPTH_TEST)

    n_lat, n_lon = N_LAT, N_LON

    # Select polygon rasterization mode using the configuration flag.
    glPolygonMode(
        GL_FRONT_AND_BACK,
        GL_LINE if W else GL_FILL
    )

    print(f"Resolution: {N_LAT} x {N_LON}; wireframe: {W}")
    print("Drag with the left mouse button to rotate. Close the window to exit.")

    camera = ArcballCamera(distance=3.0)

    # --------------------------------------------------------------------------
    # Mouse Interaction
    # --------------------------------------------------------------------------

    def mouse_button_callback(w, button, action, mods):

        if button == glfw.MOUSE_BUTTON_LEFT:

            if action == glfw.PRESS:
                x, y = glfw.get_cursor_pos(w)
                camera.on_press(x, y)

            elif action == glfw.RELEASE:
                camera.on_release()

    def cursor_pos_callback(w, x, y):
        camera.on_drag(x, y)

    glfw.set_mouse_button_callback(
        window, mouse_button_callback
    )

    glfw.set_cursor_pos_callback(
        window, cursor_pos_callback
    )

    # --------------------------------------------------------------------------
    # Target Mesh Generation
    # --------------------------------------------------------------------------

    # Generate both target geometries once because their topology
    # and original vertex attributes remain constant throughout animation.
    sphere_v, sphere_n, capsule_v, capsule_n, indices = (
        generate_tessellated_shapes(
            n_lat, n_lon, RADIUS, HEIGHT
        )
    )

    num_verts = len(sphere_v)
    num_indices = len(indices)

    # Interleave positions and normals in a single vertex buffer:
    # [x, y, z, nx, ny, nz]
    # Each vertex contains six float32 values, totaling 24 bytes.
    interleaved_data = np.zeros(
        (num_verts, 6), dtype=np.float32
    )

    # --------------------------------------------------------------------------
    # GPU Buffer Allocation
    # --------------------------------------------------------------------------

    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)

    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)

    # Vertex attributes change every frame during morphing.
    glBufferData(
        GL_ARRAY_BUFFER,
        interleaved_data.nbytes,
        None,
        GL_DYNAMIC_DRAW
    )

    ebo = glGenBuffers(1)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)

    # Triangle connectivity remains constant, so the index buffer
    # only needs to be uploaded once.
    glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        indices.nbytes,
        indices,
        GL_STATIC_DRAW
    )

    stride = 6 * interleaved_data.itemsize

    # Attribute 0: vertex position — three floats at byte offset 0.
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE,
        stride, ctypes.c_void_p(0)
    )

    glEnableVertexAttribArray(0)

    # Attribute 1: surface normal — three floats at byte offset 12.
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE,
        stride, ctypes.c_void_p(3 * 4)
    )

    glEnableVertexAttribArray(1)

    glBindVertexArray(0)

    # --------------------------------------------------------------------------
    # Shader Uniforms & Lighting
    # --------------------------------------------------------------------------

    program = build_program()

    # Cache uniform locations instead of querying them every frame.
    loc_mv = glGetUniformLocation(program, "uModelView")
    loc_pj = glGetUniformLocation(program, "uPersp")
    loc_lights = glGetUniformLocation(program, "uLightPositions")

    # Three world-space lights illuminate the mesh from different directions.
    world_lights = np.array([
        [3.0, 3.5, 3.0],     # Upper-right key light
        [-3.0, -1.5, 2.0],   # Lower-left fill light
        [0.0, 2.0, -3.5]     # Back rim light
    ], dtype=np.float32)

    # --------------------------------------------------------------------------
    # Render Loop
    # --------------------------------------------------------------------------

    start_time = glfw.get_time()

    while not glfw.window_should_close(window):

        # Use framebuffer dimensions to support high-DPI displays.
        w, h = glfw.get_framebuffer_size(window)

        # Avoid invalid projection matrices when the window is minimized.
        if w == 0 or h == 0:
            glfw.poll_events()
            continue

        glViewport(0, 0, w, h)

        aspect = w / float(h)

        glClearColor(0.80, 0.82, 0.86, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # ----------------------------------------------------------------------
        # Time-Based Morphing Parameter
        # ----------------------------------------------------------------------

        curr_time = glfw.get_time() - start_time

        # Remap a sinusoidal oscillation from [-1, 1] to [0, 1].
        # The phase shift ensures the animation starts at the sphere.
        raw_t = (
            0.5
            + 0.5 * np.sin(ANIM_SPEED * curr_time - np.pi / 2)
        )

        # Apply cubic easing for smoother transitions near both target shapes.
        s = smoothstep(raw_t)

        # ----------------------------------------------------------------------
        # Vertex Position & Normal Interpolation
        # ----------------------------------------------------------------------

        # Corresponding vertices are blended using linear interpolation:
        # P(s) = (1 - s) * P_sphere + s * P_capsule
        #
        # s = 0 produces the sphere.
        # s = 1 produces the capsule.
        current_verts = (
            (1 - s) * sphere_v + s * capsule_v
        )

        # Blend corresponding normals to maintain smooth shading
        # throughout the geometric transition.
        current_normals = (
            (1 - s) * sphere_n + s * capsule_n
        )

        # Linear interpolation does not preserve unit vector length.
        # Renormalize each normal before using it for lighting.
        current_normals = current_normals / np.linalg.norm(
            current_normals,
            axis=1,
            keepdims=True
        )

        # ----------------------------------------------------------------------
        # Dynamic GPU Buffer Update
        # ----------------------------------------------------------------------

        interleaved_data[:, 0:3] = current_verts
        interleaved_data[:, 3:6] = current_normals

        # Replace vertex attributes without reallocating GPU memory.
        # The element buffer remains unchanged throughout the animation.
        glBindBuffer(GL_ARRAY_BUFFER, vbo)

        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            interleaved_data.nbytes,
            interleaved_data
        )

        glBindBuffer(GL_ARRAY_BUFFER, 0)

        # ----------------------------------------------------------------------
        # Camera & Lighting Transformations
        # ----------------------------------------------------------------------

        MV = camera.get_view_matrix()

        P = make_perspective(
            np.radians(45.0),
            aspect,
            0.1,
            50.0
        )

        # Transform world-space lights into eye space so positions,
        # normals, light directions, and view directions share
        # the same coordinate system.
        eye_lights = []

        for lpos in world_lights:

            # Light positions use homogeneous w = 1 because
            # both rotation and translation must affect them.
            p4 = np.array([
                lpos[0],
                lpos[1],
                lpos[2],
                1.0
            ], dtype=np.float32)

            transformed = (MV @ p4)[:3]

            eye_lights.extend(transformed)

        eye_lights_arr = np.array(
            eye_lights, dtype=np.float32
        )

        # ----------------------------------------------------------------------
        # Indexed Mesh Rendering
        # ----------------------------------------------------------------------

        glUseProgram(program)

        # Transpose row-major NumPy matrices during uniform upload
        # to match OpenGL's column-major matrix convention.
        glUniformMatrix4fv(
            loc_mv, 1, GL_TRUE, MV
        )

        glUniformMatrix4fv(
            loc_pj, 1, GL_TRUE, P
        )

        glUniform3fv(
            loc_lights, 3, eye_lights_arr
        )

        # Render the interpolated geometry using the shared index buffer.
        glBindVertexArray(vao)

        glDrawElements(
            GL_TRIANGLES,
            num_indices,
            GL_UNSIGNED_INT,
            None
        )

        glBindVertexArray(0)

        # Present the completed frame and process user input.
        glfw.swap_buffers(window)
        glfw.poll_events()

    # --------------------------------------------------------------------------
    # Resource Cleanup
    # --------------------------------------------------------------------------

    # Release GPU resources before destroying the OpenGL context.
    glDeleteVertexArrays(1, [vao])
    glDeleteBuffers(1, [vbo])
    glDeleteBuffers(1, [ebo])
    glDeleteProgram(program)

    glfw.terminate()


if __name__ == "__main__":
    main()
