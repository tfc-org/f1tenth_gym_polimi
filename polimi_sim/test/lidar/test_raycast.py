"""Needs f1tenth_gym and f1tenth_gym_ros (sim images only)."""
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip('f1tenth_gym')
pytest.importorskip('f1tenth_gym_ros')

from f1tenth_gym.envs.track import Track  # noqa: E402
from polimi_sim.common.gym_config import (  # noqa: E402
    build_gym_config,
    laser_yaw,
    load_car_lidar,
    load_lidar,
    load_mount,
    load_yaml,
)
from polimi_sim.common.se2 import Pose2D  # noqa: E402
from polimi_sim.lidar.effects import distorted_scan, scan_geometry  # noqa: E402
from polimi_sim.lidar.raycast import BlockCaster, load_gym_track  # noqa: E402

CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'defaults'

GEOMETRY = scan_geometry(40.0, 270.0, 0.2)
MOUNT = Pose2D(0.27, 0.0, 0.0)
START = Pose2D(-12.0, 0.0, 0.0)


@pytest.fixture(scope='module')
def track(tmp_path_factory: pytest.TempPathFactory) -> Track:
    gym_config = build_gym_config(
        load_yaml(f'{CONFIG}/sim/gym.yaml'),
        load_yaml(f'{CONFIG}/sim/maps/levine.yaml'),
        load_lidar(f'{CONFIG}/sim/lidar/sl450.yaml'),
        load_mount(f'{CONFIG}/car/laser_mount.yaml'),
    )
    path = tmp_path_factory.mktemp('gym') / 'gym.yaml'
    path.write_text(yaml.safe_dump(gym_config))
    return load_gym_track(str(path))


@pytest.fixture(scope='module')
def caster(track: Track) -> BlockCaster:
    return BlockCaster(track, GEOMETRY, 25.0, 8)


def test_blocks_match_a_single_cast(track: Track, caster: BlockCaster) -> None:
    single = BlockCaster(track, GEOMETRY, 25.0, 1)
    plain = single.cast(Pose2D(START.x + MOUNT.x, START.y, 0.0), 0, GEOMETRY.num_beams)
    blocks = distorted_scan(caster.cast, lambda t: START, MOUNT, GEOMETRY, 8, 0.0)
    assert plain.shape == (1351,) and 0.2 < plain.min() and plain.max() <= 25.0
    assert np.max(np.abs(blocks - plain)) < 1e-4


def test_only_the_fixed_blocks_cast(caster: BlockCaster) -> None:
    with pytest.raises(KeyError):
        caster.cast(START, 0, 10)


def test_cast_budget(caster: BlockCaster) -> None:
    runs = 200
    t0 = time.perf_counter()
    for i in range(runs):
        pose = Pose2D(START.x + 0.01 * i, 0.0, 0.0)
        distorted_scan(caster.cast, lambda t, pose=pose: pose, MOUNT, GEOMETRY, 8, 0.0)
    per_scan_ms = (time.perf_counter() - t0) / runs * 1e3
    print(f'\n8-block scan of 1351 beams: {per_scan_ms:.3f} ms')
    assert per_scan_ms < 5.0


def test_the_shipped_sl450_sees_the_same_walls_with_its_front_at_180_deg(track: Track, caster: BlockCaster) -> None:
    lidar = {**load_lidar(f'{CONFIG}/sim/lidar/sl450.yaml'), **load_car_lidar(f'{CONFIG}/car/lidar.yaml')}
    geometry = scan_geometry(lidar['rate_hz'], lidar['fov_deg'], lidar['resolution_deg'], lidar['front_deg'])
    assert np.degrees([geometry.angle_min, geometry.angle_max]) == pytest.approx([45.0, 315.0])
    mount = Pose2D(MOUNT.x, MOUNT.y, laser_yaw(load_mount(f'{CONFIG}/car/laser_mount.yaml'), lidar))
    turned = distorted_scan(BlockCaster(track, geometry, 25.0, 8).cast, lambda t: START, mount, geometry, 8, 0.0)
    plain = distorted_scan(caster.cast, lambda t: START, MOUNT, GEOMETRY, 8, 0.0)
    assert np.median(np.abs(turned - plain)) < 0.01
    assert np.median(np.abs(turned - plain[::-1])) > 0.1  # the corridor is not symmetric, so a mirrored scan would show
