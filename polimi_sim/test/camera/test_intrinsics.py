import math
import pathlib

import cv2
import numpy as np
import pytest

from polimi_sim.camera.intrinsics import (
    BODY_TO_OPTICAL,
    OPTICAL_RPY,
    Camera,
    Intrinsics,
    camera_files,
    camera_in_world,
    distortion_maps,
    load_camera,
    load_camera_mount,
    optical_mount,
    rotation_rpy,
)

DEFAULTS = pathlib.Path(__file__).parents[2] / 'config' / 'defaults'
LENS = '{fx: 407.0, fy: 407.5, cx: 423.0, cy: 241.0, d: [-0.03, 0.03, 0.0, 0.0, -0.01]}'
MOUNT = str(DEFAULTS / 'car' / 'camera_mount.yaml')
DISTORTED = Intrinsics(1280, 720, 596.8, 596.8, 639.5, 359.5, (-0.12, 0.03, 0.001, -0.0015, -0.004))


def _config(tmp_path: pathlib.Path, **files: str) -> str:
    """A car's config directory at 848x480, 60 Hz, with one lens and a simulator that knows two other modes."""
    content = {
        'car/camera.yaml': 'color_width: 848\ncolor_height: 480\ncolor_fps: 60\ncolor_format: YUYV\n',
        'car/camera_calibration.yaml': f'sizes: {{848x480: {LENS}}}\ncolor_in_camera_link: {{x: 0.0, y: -0.02, z: 0.0}}\n',
        'sim/camera/gemini_335l.yaml': 'profiles: {slow: {width: 848, height: 480, rate_hz: 15}, '
                                       'big: {width: 1280, height: 720, rate_hz: 30}}\n',
        'sim/camera/other.yaml': f'profiles: {{own: {{width: 640, height: 400, rate_hz: 30, {LENS[1:-1].replace("407.0", "300.0")}}}}}\n',
        **files,
    }
    for name, text in content.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return str(tmp_path)


def _load(config_dir: str, camera: str = 'gemini_335l', profile: str = '') -> Camera:
    files = camera_files(camera, profile, config_dir, str(DEFAULTS))
    return load_camera(**{key: file.path for key, file in files.items()}, profile=profile)


def test_the_defaults_are_the_720p_crop_of_the_94_degree_sensor_in_both_modes() -> None:
    for profile in ('', '720p30'):
        camera = _load('', profile=profile)
        k = camera.intrinsics
        assert (camera.profile, k.width, k.height, camera.rate_hz) == (profile or 'car', 1280, 720, 30.0)
        assert math.degrees(2 * math.atan(k.width / 2 / k.fx)) == pytest.approx(94.0, abs=0.05)
        assert math.degrees(2 * math.atan(k.height / 2 / k.fy)) == pytest.approx(62.2, abs=0.1)
        assert not any(k.d)


def test_without_a_profile_the_cars_mode_and_lens_are_drawn(tmp_path: pathlib.Path) -> None:
    camera = _load(_config(tmp_path))
    assert (camera.profile, camera.rate_hz, camera.color_in_link) == ('car', 60.0, (0.0, -0.02, 0.0))
    assert camera.intrinsics == Intrinsics(848, 480, 407.0, 407.5, 423.0, 241.0, (-0.03, 0.03, 0.0, 0.0, -0.01))


def test_a_profile_takes_the_cars_lens_for_its_size_unless_it_has_its_own(tmp_path: pathlib.Path) -> None:
    config = _config(tmp_path)
    slow = _load(config, profile='slow')
    assert (slow.rate_hz, slow.intrinsics) == (15.0, _load(config).intrinsics)
    own = _load(config, 'other', 'own')
    assert (own.intrinsics.width, own.intrinsics.fx) == (640, 300.0)


@pytest.mark.parametrize(('camera', 'profile', 'files', 'message'), [
    ('gemini_335l', 'nope', {}, r"gemini_335l.yaml: no profile 'nope' \(has slow, big\)"),
    ('gemini_335l', 'big', {}, r'camera_calibration.yaml: no lens values for 1280x720, mode big \(has 848x480\)'),
    ('gemini_335l', '', {'car/camera.yaml': 'color_width: 640\ncolor_height: 480\ncolor_fps: 60\n'},
     r'no lens values for 640x480, mode car \(has 848x480\)'),
    ('gemini_335l', '', {'car/camera.yaml': 'color_width: 848\ncolor_height: 480\n'}, 'camera.yaml is missing color_fps'),
    ('gemini_335l', 'half', {'sim/camera/gemini_335l.yaml': 'profiles: {half: {width: 848, height: 480, rate_hz: 30, fx: 400.0}}\n'},
     'gemini_335l.yaml: half is missing fy, cx, cy, d'),
    ('gemini_335l', '', {'car/camera_calibration.yaml': 'sizes: {848x480: {fx: 1, fy: 1, cx: 1, cy: 1, d: [0, 0, 0, 0, 0, 0, 0, 0]}}\n'},
     'camera_calibration.yaml: 848x480: d takes the 5 plumb_bob coefficients, got 8'),
    ('other', '', {}, r'camera other needs a profile \(has own\)'),
])
def test_a_camera_that_cannot_be_drawn_says_why(tmp_path: pathlib.Path, camera: str, profile: str, files: dict[str, str],
                                                message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _load(_config(tmp_path, **files), camera, profile)


def test_an_unknown_camera_is_named_even_without_a_profile(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match='sim/camera/typo.yaml'):
        _load(_config(tmp_path), 'typo')


def test_the_mount_needs_every_key(tmp_path: pathlib.Path) -> None:
    assert load_camera_mount(MOUNT)['pitch'] == pytest.approx(math.radians(15.0), abs=1e-4)
    path = tmp_path / 'mount.yaml'
    path.write_text('base_link_to_camera_link: {x: 0.2, y: 0.0, z: 0.2}\n')
    with pytest.raises(ValueError, match='roll, pitch, yaw'):
        load_camera_mount(str(path))


def test_no_distortion_needs_no_remap() -> None:
    assert distortion_maps(_load('').intrinsics) is None


def test_the_maps_take_each_distorted_pixel_to_its_ideal_source() -> None:
    maps = distortion_maps(DISTORTED)
    assert maps is not None
    k = DISTORTED
    for u, v in [(0, 0), (1279, 719), (100, 600), (640, 360), (1200, 40)]:
        ideal_u, ideal_v = maps[0][v, u], maps[1][v, u]
        ray = np.array([[(ideal_u - k.cx) / k.fx, (ideal_v - k.cy) / k.fy, 1.0]])
        back, _ = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), k.k, np.asarray(k.d))
        assert back.ravel() == pytest.approx([u, v], abs=0.05)


def test_the_optical_axis_follows_the_mount_pitch_and_the_car_yaw() -> None:
    mount = {'x': 0.2, 'y': 0.0, 'z': 0.2, 'roll': 0.0, 'pitch': math.radians(15.0), 'yaw': 0.0}
    r, c = camera_in_world(1.0, 2.0, math.pi / 2, optical_mount(mount, (0.0, -0.02, 0.0)))
    assert c == pytest.approx([1.02, 2.2, 0.2])
    forward, right, down = r[:, 2], r[:, 0], r[:, 1]
    assert forward == pytest.approx([0.0, math.cos(math.radians(15.0)), -math.sin(math.radians(15.0))])
    assert right == pytest.approx([1.0, 0.0, 0.0])
    assert down[2] < 0.0


def test_the_optical_tf_rotation_is_the_one_the_drawing_uses() -> None:
    assert rotation_rpy(*OPTICAL_RPY) == pytest.approx(BODY_TO_OPTICAL)
