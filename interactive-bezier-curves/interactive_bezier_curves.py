
"""
Interactive Piecewise Cubic Bézier Curves

An interactive OpenGL application for constructing and manipulating
two connected cubic Bézier curves while maintaining C1 continuity
at their shared junction.

Features:
    - Cubic Bézier evaluation using Bernstein polynomials
    - Interactive control point selection and dragging
    - Automatic C1 continuity enforcement
    - Real-time curve and control polygon visualization
    - Bidirectional animation along the composite curve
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
# GLSL SHADERS
# ==============================================================================

VERTEX_SHADER_SRC = """#version 330 core
layout(location = 0) in vec2 aPos;

void main() {
    // Vertex positions are already expressed in normalized device coordinates.
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

FRAGMENT_SHADER_SRC = """#version 330 core
out vec4 FragColor;
uniform vec4 uColor;

void main() {
    // A uniform color allows the same shader to render curves and markers.
    FragColor = uColor;
}
"""


# ==============================================================================
# BÉZIER MATHEMATICS & C1 CONTINUITY
# ==============================================================================

# Two cubic Bézier segments share P3 as their common endpoint.
# All initial control points are defined in normalized device coordinates.
control_points = np.array([
    [-0.8, -0.4],  # P0: First segment start
    [-0.6,  0.5],  # P1: First segment control handle
    [-0.2,  0.4],  # P2: Incoming tangent handle
    [ 0.0,  0.0],  # P3: Shared junction
    [ 0.2, -0.4],  # P4: Outgoing tangent handle
    [ 0.6, -0.5],  # P5: Second segment control handle
    [ 0.8,  0.4]   # P6: Second segment endpoint
], dtype=np.float32)


def evaluate_cubic_bezier(p0, p1, p2, p3, n_samples=100):
    """
    Evaluate a cubic Bézier curve using Bernstein basis polynomials.

    Returns an (n_samples, 2) float32 array of sampled curve positions.
    """

    # Sample the parameter interval uniformly, including both endpoints.
    # Reshape t into a column vector for broadcasting across X and Y.
    t = np.linspace(0, 1, n_samples, dtype=np.float32)[:, None]

    # Each control point contributes according to its Bernstein basis weight.
    curve = (
        (1 - t)**3 * p0
        + 3 * (1 - t)**2 * t * p1
        + 3 * (1 - t) * t**2 * p2
        + t**3 * p3
    )

    return curve.astype(np.float32)


def evaluate_single_point(p0, p1, p2, p3, t):
    """
    Evaluate a single position on a cubic Bézier curve at parameter t.
    """

    # Use the same Bernstein basis as the sampled curve so the animated
    # marker follows the mathematical curve rather than its line approximation.
    curve = (
        (1 - t)**3 * p0
        + 3 * (1 - t)**2 * t * p1
        + 3 * (1 - t) * t**2 * p2
        + t**3 * p3
    )

    return curve.astype(np.float32)


# ==============================================================================
# INTERACTIVE STATE & MOUSE CALLBACKS
# ==============================================================================

selected_point_idx = None

# Maximum distance between the cursor and a selectable control point in NDC.
PICK_RADIUS = 0.06


def screen_to_ndc(window, xpos, ypos):
    """
    Convert GLFW cursor coordinates into normalized device coordinates.
    """

    # Cursor positions are expressed in window coordinates rather than
    # framebuffer pixels. Using window dimensions supports high-DPI displays.
    width, height = glfw.get_window_size(window)

    if width == 0 or height == 0:
        return 0.0, 0.0

    # Map horizontal coordinates from [0, width] to [-1, 1].
    x_ndc = (2 * xpos) / width - 1.0

    # Invert the vertical axis because window coordinates increase downward,
    # while OpenGL normalized device coordinates increase upward.
    y_ndc = 1.0 - (2 * ypos) / height

    return x_ndc, y_ndc


def mouse_button_callback(window, button, action, mods):
    """Select or release a control point using the left mouse button."""

    global selected_point_idx

    if button == glfw.MOUSE_BUTTON_LEFT:

        if action == glfw.PRESS:
            x, y = glfw.get_cursor_pos(window)
            x_ndc, y_ndc = screen_to_ndc(window, x, y)

            mouse_pos = np.array(
                [x_ndc, y_ndc], dtype=np.float32
            )

            # Compute Euclidean distances between the cursor and all
            # control points using vectorized NumPy operations.
            distances = np.linalg.norm(
                control_points - mouse_pos, axis=1
            )

            nearest_index = np.argmin(distances)

            # Restrict selection to nearby points to prevent accidental
            # dragging when clicking empty space.
            if distances[nearest_index] <= PICK_RADIUS:
                selected_point_idx = nearest_index
            else:
                selected_point_idx = None

        elif action == glfw.RELEASE:
            selected_point_idx = None


def cursor_pos_callback(window, xpos, ypos):
    """
    Update the selected control point while preserving C1 continuity
    between the two cubic Bézier segments.
    """

    global selected_point_idx, control_points

    if selected_point_idx is None:
        return

    x_ndc, y_ndc = screen_to_ndc(window, xpos, ypos)

    new_pos = np.array(
        [x_ndc, y_ndc], dtype=np.float32
    )

    # Store the displacement before updating the selected point.
    delta = new_pos - control_points[selected_point_idx]

    idx = selected_point_idx
    control_points[idx] = new_pos

    # C0 continuity is guaranteed because both segments share P3.
    #
    # For C1 continuity, the endpoint derivatives must also match:
    #
    #     C1'(1) = 3(P3 - P2)
    #     C2'(0) = 3(P4 - P3)
    #
    # Equating these derivatives gives:
    #
    #     P4 = 2P3 - P2
    #
    # Therefore, P2 and P4 must remain symmetric about P3.

    if idx == 2:
        # Reflect the incoming tangent handle across the junction.
        control_points[4] = (
            2 * control_points[3] - control_points[2]
        )

    elif idx == 4:
        # Reflect the outgoing tangent handle across the junction.
        control_points[2] = (
            2 * control_points[3] - control_points[4]
        )

    elif idx == 3:
        # Translate both tangent handles with the shared junction
        # to preserve their relative positions and endpoint derivatives.
        control_points[2] += delta
        control_points[4] += delta

    # All other control points can move independently without
    # affecting continuity at the shared junction.


# ==============================================================================
# SHADER COMPILATION & LINKING
# ==============================================================================

def compile_shader(source, shader_type):
    """Compile a GLSL shader and report compilation errors."""

    s = glCreateShader(shader_type)
    glShaderSource(s, source)
    glCompileShader(s)

    if not glGetShaderiv(s, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(s).decode())

    return s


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

    # Individual shader objects are no longer needed after successful linking.
    glDeleteShader(vs)
    glDeleteShader(fs)

    return prog


# ==============================================================================
# MAIN APPLICATION
# ==============================================================================

def main():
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
        700,
        "Interactive Bézier Curves | C1 Continuity",
        None,
        None
    )

    if not window:
        glfw.terminate()
        sys.exit("Failed to create GLFW window.")

    glfw.make_context_current(window)

    glfw.set_mouse_button_callback(
        window, mouse_button_callback
    )

    glfw.set_cursor_pos_callback(
        window, cursor_pos_callback
    )

    # --------------------------------------------------------------------------
    # Dynamic GPU Buffer Allocation
    # --------------------------------------------------------------------------

    vao = glGenVertexArrays(1)
    vbo = glGenBuffers(1)

    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)

    # Allocate enough GPU memory for 1024 two-dimensional vertices.
    # GL_DYNAMIC_DRAW indicates that the buffer contents change frequently.
    glBufferData(
        GL_ARRAY_BUFFER,
        1024 * 2 * 4,
        None,
        GL_DYNAMIC_DRAW
    )

    # Each vertex contains two float32 coordinates: [x, y].
    glVertexAttribPointer(
        0,
        2,
        GL_FLOAT,
        GL_FALSE,
        2 * 4,
        ctypes.c_void_p(0)
    )

    glEnableVertexAttribArray(0)
    glBindVertexArray(0)

    program = build_program()
    color_loc = glGetUniformLocation(program, "uColor")

    # The vertex shader does not assign gl_PointSize.
    # Disable programmable point sizing so glPointSize controls marker sizes.
    glDisable(GL_PROGRAM_POINT_SIZE)

    # --------------------------------------------------------------------------
    # Render Loop
    # --------------------------------------------------------------------------

    while not glfw.window_should_close(window):

        # Framebuffer dimensions account for high-DPI display scaling.
        w, h = glfw.get_framebuffer_size(window)
        glViewport(0, 0, w, h)

        glClearColor(0.50, 0.52, 0.75, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        glUseProgram(program)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)

        # ----------------------------------------------------------------------
        # Control Polygon
        # ----------------------------------------------------------------------

        # Use a one-pixel line width for core-profile compatibility.
        glLineWidth(1.0)

        # Update the existing GPU buffer rather than reallocating it each frame.
        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            control_points.nbytes,
            control_points
        )

        glUniform4f(color_loc, 0.95, 0.9, 0.92, 1.0)

        # Connect consecutive control points to visualize the control polygon.
        glDrawArrays(GL_LINE_STRIP, 0, 7)

        # ----------------------------------------------------------------------
        # Bézier Curve Evaluation & Rendering
        # ----------------------------------------------------------------------

        # Reevaluate both segments every frame so changes to control
        # points are immediately reflected in the rendered curves.
        curve1_pts = evaluate_cubic_bezier(
            control_points[0],
            control_points[1],
            control_points[2],
            control_points[3],
            n_samples=100
        )

        curve2_pts = evaluate_cubic_bezier(
            control_points[3],
            control_points[4],
            control_points[5],
            control_points[6],
            n_samples=100
        )

        # Render the first segment in cyan.
        glLineWidth(1.0)

        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            curve1_pts.nbytes,
            curve1_pts
        )

        glUniform4f(color_loc, 0.0, 0.95, 0.95, 1.0)

        # Approximate the continuous curve using connected line segments.
        glDrawArrays(GL_LINE_STRIP, 0, len(curve1_pts))

        # Render the second segment in yellow.
        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            curve2_pts.nbytes,
            curve2_pts
        )

        glUniform4f(color_loc, 0.95, 0.85, 0.2, 1.0)
        glDrawArrays(GL_LINE_STRIP, 0, len(curve2_pts))

        # ----------------------------------------------------------------------
        # Control Point Visualization
        # ----------------------------------------------------------------------

        glPointSize(12.0)

        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            control_points.nbytes,
            control_points
        )

        # Distinguish curve endpoints and the shared junction from
        # the intermediate control handles using different colors.
        for i in range(7):

            if i in [0, 3, 6]:
                # Endpoints and shared junction: green.
                glUniform4f(color_loc, 0.2, 0.9, 0.4, 1.0)

            else:
                # Intermediate control handles: orange.
                glUniform4f(color_loc, 1.0, 0.55, 0.1, 1.0)

            glDrawArrays(GL_POINTS, i, 1)

        # ----------------------------------------------------------------------
        # Bidirectional Curve Animation
        # ----------------------------------------------------------------------

        # Map elapsed time into a repeating four-second cycle.
        # The composite parameter increases from 0 to 2 during the
        # first half and decreases from 2 to 0 during the second half.
        time = glfw.get_time() % 4.0

        if time <= 2.0:
            t = time
        else:
            t = 4.0 - time

        # Each cubic segment has a local parameter in [0, 1].
        # Convert the composite parameter into the appropriate local parameter.
        if t <= 1.0:
            dot_pos = evaluate_single_point(
                control_points[0],
                control_points[1],
                control_points[2],
                control_points[3],
                t
            )

        else:
            dot_pos = evaluate_single_point(
                control_points[3],
                control_points[4],
                control_points[5],
                control_points[6],
                t - 1.0
            )

        # Evaluate the marker directly on the current curve so it
        # remains attached even while the control points are being dragged.
        dot_data = np.array([dot_pos], dtype=np.float32)

        glPointSize(16.0)

        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            dot_data.nbytes,
            dot_data
        )

        glUniform4f(color_loc, 1.0, 0.15, 0.15, 1.0)
        glDrawArrays(GL_POINTS, 0, 1)

        # Present the completed frame and process user input.
        glBindVertexArray(0)
        glfw.swap_buffers(window)
        glfw.poll_events()

    # --------------------------------------------------------------------------
    # Resource Cleanup
    # --------------------------------------------------------------------------

    # Release GPU resources before destroying the OpenGL context.
    glDeleteVertexArrays(1, [vao])
    glDeleteBuffers(1, [vbo])
    glDeleteProgram(program)

    glfw.terminate()


if __name__ == "__main__":
    main()
