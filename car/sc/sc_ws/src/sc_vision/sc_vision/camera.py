"""Pinhole camera of the patrol robot and ground projection.

Intrinsics follow the gz camera sensor in sc_description/urdf/sc_robot.urdf.xacro:
1280 x 960, horizontal FOV 100 deg, square pixels, principal point at the image
centre (fx = fy = 640 / tan 50 deg = 537.0 px).

Extrinsics: base_footprint -> camera_link = (0.16, 0, 0.12) m, rpy (0, -15 deg, 0).
In the URDF / ROS convention a negative pitch lifts the optical axis: the camera
looks 15 deg UP. This was checked against the phase-1 renders (figure feet,
lamp and plate rows, far wall foot): see tools/offline_test.py --geometry.
camera_optical_frame = camera_link rotated by rpy (-pi/2, 0, -pi/2)
(z forward, x right, y down).

At run time the node uses TF map -> camera_optical_frame (robot_state_publisher
from the same URDF + AMCL), so nothing here has to be kept in sync by hand; the
from_pose() constructor is the fallback / offline path.
"""
import math

import numpy as np

WIDTH, HEIGHT = 1280, 960
HFOV_DEG = 100.0
CAM_XYZ = (0.16, 0.0, 0.12)          # base_footprint -> camera_link (URDF camera_joint)
CAM_PITCH_DEG = -15.0                # URDF rpy pitch; negative = optical axis tilted up

R_LINK_OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])  # columns: optical x, y, z in link


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def intrinsics(width=WIDTH, height=HEIGHT, hfov_deg=HFOV_DEG):
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return f, f, width / 2.0, height / 2.0


class Camera:
    """R: optical frame -> world rotation (columns = optical axes in world), t: centre in world."""

    def __init__(self, R, t, width=WIDTH, height=HEIGHT, hfov_deg=HFOV_DEG):
        self.R = np.asarray(R, float)
        self.t = np.asarray(t, float)
        self.width, self.height = width, height
        self.fx, self.fy, self.cx, self.cy = intrinsics(width, height, hfov_deg)

    @classmethod
    def from_pose(cls, x, y, yaw, cam_xyz=CAM_XYZ, pitch_deg=CAM_PITCH_DEG, base_z=0.0, **kw):
        Rwb = rot_z(yaw)
        Rwl = Rwb @ rot_y(math.radians(pitch_deg))
        t = np.array([x, y, base_z]) + Rwb @ np.asarray(cam_xyz, float)
        return cls(Rwl @ R_LINK_OPTICAL, t, **kw)

    @classmethod
    def from_transform(cls, translation, quaternion, **kw):
        """TF map -> camera_optical_frame: translation (x, y, z), quaternion (x, y, z, w)."""
        return cls(quat_to_matrix(*quaternion), translation, **kw)

    @property
    def position(self):
        return self.t

    def yaw(self):
        f = self.R[:, 2]
        return math.atan2(f[1], f[0])

    def pitch_up_deg(self):
        f = self.R[:, 2]
        return math.degrees(math.atan2(f[2], math.hypot(f[0], f[1])))

    def ray(self, u, v):
        d = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        return self.R @ d

    def ground_point(self, u, v, z=0.0):
        """World (x, y) where the pixel ray meets the plane at height z, or None above the horizon."""
        d = self.ray(u, v)
        if d[2] >= -1e-6:
            return None
        s = (z - self.t[2]) / d[2]
        if s <= 0:
            return None
        p = self.t + s * d
        return float(p[0]), float(p[1])

    def project(self, points):
        """World points (N x 3) -> pixels (N x 2) and depth along the optical axis (N)."""
        P = np.atleast_2d(np.asarray(points, float))
        pc = (P - self.t) @ self.R          # = R^T (P - t) per row
        z = pc[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.fx * pc[:, 0] / z + self.cx
            v = self.fy * pc[:, 1] / z + self.cy
        return np.stack([u, v], axis=1), z

    def inside(self, uv, depth, margin=0.0):
        u, v = uv[:, 0], uv[:, 1]
        return (depth > 0.02) & (u >= margin) & (u <= self.width - margin) & (v >= margin) & (v <= self.height - margin)
