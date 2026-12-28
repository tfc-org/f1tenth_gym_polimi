"""The camera's mode and lens values (plumb_bob distortion), its mount and its pose. No ROS imports."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from polimi_sim.common.gym_config import load_yaml, require
from polimi_sim.common.overlay import Resolved, resolve

FloatArray = npt.NDArray[np.float64]
MODE_KEYS: tuple[str, ...] = ('color_width', 'color_height', 'color_fps')
LENS_KEYS: tuple[str, ...] = ('fx', 'fy', 'cx', 'cy', 'd')
DEFAULT_CAMERA = 'gemini_335l'
CAR_MODE = 'car'
MOUNT_KEYS: tuple[str, ...] = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
BODY_TO_OPTICAL: FloatArray = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
OPTICAL_RPY: tuple[float, float, float] = (-math.pi / 2, 0.0, -math.pi / 2)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole and plumb_bob distortion (d = k1 k2 p1 p2 k3), as in camera_info."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    d: tuple[float, ...]

    @property
    def k(self) -> FloatArray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def project(self, points: FloatArray) -> FloatArray:
        """Optical-frame points (n, 3), z > 0, to undistorted pixels (n, 2)."""
        uv: FloatArray = points[:, :2] / points[:, 2:3] * (self.fx, self.fy) + (self.cx, self.cy)
        return uv


@dataclass(frozen=True)
class Camera:
    """What to draw: the car's mode or a profile of the simulator; color_in_link is camera_link -> colour sensor in m."""

    profile: str
    rate_hz: float
    intrinsics: Intrinsics
    color_in_link: tuple[float, float, float]


def camera_files(camera: str, profile: str, config_dir: str, defaults_dir: str) -> dict[str, Resolved]:
    """load_camera's files: the car's mode and lens values, and for a profile the simulator's list of modes."""
    profiles = resolve(f'sim/camera/{camera}.yaml', config_dir, defaults_dir)
    if not profile and camera != DEFAULT_CAMERA:
        raise ValueError(f"camera {camera} needs a profile (has {', '.join(load_yaml(profiles.path).get('profiles', {}))}): "
                         "without one the car's own camera is drawn")
    files = {'camera_mode': resolve('car/camera.yaml', config_dir, defaults_dir),
             'camera_calibration': resolve('car/camera_calibration.yaml', config_dir, defaults_dir)}
    return {**files, 'camera_profiles': profiles} if profile else files


def load_camera(camera_mode: str, camera_calibration: str, camera_profiles: str = '', profile: str = '') -> Camera:
    """The car's mode, or a profile of the simulator's file; the lens values are the profile's own, else the car's for that size."""
    calibration = load_yaml(camera_calibration)
    lens: dict[str, Any] = {}
    if profile:
        profiles: dict[str, Any] = load_yaml(camera_profiles).get('profiles', {})
        if profile not in profiles:
            raise ValueError(f'{camera_profiles}: no profile {profile!r} (has {", ".join(profiles) or "none"})')
        p, lens_source = profiles[profile], f'{camera_profiles}: {profile}'
        require(p, ('width', 'height', 'rate_hz'), lens_source)
        width, height, rate_hz = int(p['width']), int(p['height']), float(p['rate_hz'])
        lens = {k: p[k] for k in LENS_KEYS if k in p}
    else:
        mode = load_yaml(camera_mode)
        require(mode, MODE_KEYS, camera_mode)
        width, height, rate_hz = int(mode['color_width']), int(mode['color_height']), float(mode['color_fps'])
    if not lens:
        sizes: dict[str, Any] = calibration.get('sizes', {})
        size = f'{width}x{height}'
        if size not in sizes:
            raise ValueError(f'{camera_calibration}: no lens values for {size}, mode {profile or CAR_MODE} '
                             f'(has {", ".join(sizes) or "none"})')
        lens, lens_source = sizes[size], f'{camera_calibration}: {size}'
    require(lens, LENS_KEYS, lens_source)
    d = tuple(float(v) for v in lens['d'])
    if len(d) != 5:
        raise ValueError(f'{lens_source}: d takes the 5 plumb_bob coefficients, got {len(d)}')
    intrinsics = Intrinsics(width, height, float(lens['fx']), float(lens['fy']), float(lens['cx']), float(lens['cy']), d)
    offset = calibration.get('color_in_camera_link', {})
    return Camera(profile or CAR_MODE, rate_hz, intrinsics,
                  (float(offset.get('x', 0.0)), float(offset.get('y', 0.0)), float(offset.get('z', 0.0))))


def load_camera_mount(path: str) -> dict[str, float]:
    """base_link -> camera_link: x, y, z, roll, pitch, yaw."""
    mount = load_yaml(path).get('base_link_to_camera_link', {})
    require(mount, MOUNT_KEYS, path)
    return {k: float(mount[k]) for k in MOUNT_KEYS}


def rotation_rpy(roll: float, pitch: float, yaw: float) -> FloatArray:
    """R = Rz(yaw) Ry(pitch) Rx(roll), the ROS fixed-axis convention."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    r: FloatArray = rz @ ry @ rx
    return r


@dataclass(frozen=True)
class OpticalMount:
    """The colour optical frame in base_link: rotation (columns are the optical axes) and position."""

    rotation: FloatArray
    position: FloatArray


def optical_mount(mount: dict[str, float], color_in_link: tuple[float, float, float]) -> OpticalMount:
    """base_link -> camera_link (the mount) -> colour sensor -> optical axes (x right, y down, z forward)."""
    r_link = rotation_rpy(mount['roll'], mount['pitch'], mount['yaw'])
    position = np.array([mount['x'], mount['y'], mount['z']]) + r_link @ np.asarray(color_in_link)
    return OpticalMount(r_link @ BODY_TO_OPTICAL, position)


def camera_in_world(x: float, y: float, yaw: float, mount: OpticalMount) -> tuple[FloatArray, FloatArray]:
    """(R, C) of the optical frame in the world, for base_link at (x, y, yaw) on the floor."""
    r_base = rotation_rpy(0.0, 0.0, yaw)
    return r_base @ mount.rotation, np.array([x, y, 0.0]) + r_base @ mount.position


def distortion_maps(intrinsics: Intrinsics) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None:
    """cv2.remap maps that turn an undistorted drawing into the distorted image, or None without distortion.

    remap reads, for each output (distorted) pixel, the source (undistorted) pixel: undistortPoints on the
    distorted pixel grid. initUndistortRectifyMap gives the opposite direction.
    """
    if not any(intrinsics.d):
        return None
    w, h = intrinsics.width, intrinsics.height
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    grid = np.stack((u.ravel(), v.ravel()), axis=1).reshape(-1, 1, 2)
    k = intrinsics.k
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)
    ideal = cv2.undistortPoints(grid, k, np.asarray(intrinsics.d), None, None, k, criteria).reshape(h, w, 2)
    return ideal[..., 0].astype(np.float32), ideal[..., 1].astype(np.float32)
