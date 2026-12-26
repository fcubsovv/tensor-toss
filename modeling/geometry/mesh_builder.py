"""3D vertex/face mesh generation for morphing equivalent boxes and sensor markers."""

from __future__ import annotations

import numpy as np

from ..schemas import FloatArray, IntArray, ModelingError, normalize_quaternion

# Right-handed unit cube corner signs in principal frame (x=a, y=b, z=c)
_UNIT_CORNERS: FloatArray = np.array(
    [
        [-0.5, -0.5, -0.5],
        [+0.5, -0.5, -0.5],
        [+0.5, +0.5, -0.5],
        [-0.5, +0.5, -0.5],
        [-0.5, -0.5, +0.5],
        [+0.5, -0.5, +0.5],
        [+0.5, +0.5, +0.5],
        [-0.5, +0.5, +0.5],
    ],
    dtype=np.float64,
)

BOX_FACES: IntArray = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ],
    dtype=np.int64,
)

BOX_EDGES: IntArray = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=np.int64,
)


def quat_to_rotmat(q: FloatArray) -> FloatArray:
    """Convert scalar-first unit quaternion ``[w, x, y, z]`` to 3x3 rotation matrix."""
    qn = normalize_quaternion(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def build_morphing_box_frames(
    box_dims: FloatArray,
    quaternions: FloatArray,
    *,
    principal_axes_body: FloatArray | None = None,
    positions_world: FloatArray | None = None,
    sensor_0_offset_body: FloatArray | None = None,
    sensor_1_offset_body: FloatArray | None = None,
) -> tuple[FloatArray, IntArray, IntArray, FloatArray, FloatArray, FloatArray]:
    """Build world-frame vertices, topology, principal axes, and sensor markers per frame.

    Args:
        box_dims: Array ``(N, 3)`` of box edge lengths ``(a, b, c)``.
        quaternions: Array ``(N, 4)`` of scalar-first body-to-world attitudes.
        principal_axes_body: Optional ``(N, 3, 3)`` eigenframe mapping principal -> body frame.
        positions_world: Optional ``(N, 3)`` body COM translation in world frame.
        sensor_0_offset_body: Optional ``(3,)`` position of sensor 0 in body frame.
        sensor_1_offset_body: Optional ``(3,)`` position of sensor 1 in body frame (default
            placed on box corner/offset when lever arm is unobservable).

    Returns:
        Tuple ``(vertices, faces, edges, principal_axes_world, sensor_0_world, sensor_1_world)``.
    """
    dims = np.asarray(box_dims, dtype=np.float64)
    quats = normalize_quaternion(np.asarray(quaternions, dtype=np.float64))
    if dims.ndim != 2 or dims.shape[1] != 3:
        raise ModelingError(f"Expected box_dims shape (N, 3), got {dims.shape}.")
    n = dims.shape[0]
    if quats.shape != (n, 4):
        raise ModelingError(f"Expected quaternions shape ({n}, 4), got {quats.shape}.")

    pos = (
        np.zeros((n, 3), dtype=np.float64)
        if positions_world is None
        else np.asarray(positions_world, dtype=np.float64)
    )
    if pos.shape != (n, 3):
        raise ModelingError(f"Expected positions_world shape ({n}, 3), got {pos.shape}.")

    s0_off = (
        np.zeros(3, dtype=np.float64)
        if sensor_0_offset_body is None
        else np.asarray(sensor_0_offset_body, dtype=np.float64)
    )
    s1_off = (
        None
        if sensor_1_offset_body is None
        else np.asarray(sensor_1_offset_body, dtype=np.float64)
    )

    vertices = np.empty((n, 8, 3), dtype=np.float64)
    axes_world = np.empty((n, 3, 3), dtype=np.float64)
    s0_world = np.empty((n, 3), dtype=np.float64)
    s1_world = np.empty((n, 3), dtype=np.float64)

    for k in range(n):
        R_wb = quat_to_rotmat(quats[k])
        Q_bp = (
            np.eye(3, dtype=np.float64)
            if principal_axes_body is None
            else np.asarray(principal_axes_body[k], dtype=np.float64)
        )
        R_wp = R_wb @ Q_bp
        axes_world[k] = R_wp

        scaled_corners = _UNIT_CORNERS * dims[k][None, :]
        vertices[k] = scaled_corners @ R_wp.T + pos[k][None, :]

        # Anchor marker sits at sensor 0 body offset; secondary uses lever arm or surface proxy.
        s0_world[k] = pos[k] + R_wb @ s0_off
        if s1_off is not None and float(np.linalg.norm(s1_off)) > 1e-6:
            s1_world[k] = pos[k] + R_wb @ s1_off
        else:
            local_proxy = np.array([0.5 * dims[k, 0], 0.0, 0.5 * dims[k, 2]], dtype=np.float64)
            s1_world[k] = pos[k] + R_wp @ local_proxy

    return vertices, BOX_FACES.copy(), BOX_EDGES.copy(), axes_world, s0_world, s1_world
