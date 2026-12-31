"""The simulator as the car: gym + LiDAR / actuation / odometry models + the car's frames. The mux is the stack's (polimi_bringup)."""
from __future__ import annotations

import os

import launch.logging
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_entity import LaunchDescriptionEntity
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap

from polimi_sim.camera.intrinsics import DEFAULT_CAMERA, OPTICAL_RPY, camera_files, load_camera, load_camera_mount
from polimi_sim.common.gym_config import (
    build_gym_config,
    laser_yaw,
    load_body,
    load_car_lidar,
    load_lidar,
    load_mount,
    load_yaml,
    resolve_relative,
    write_gym_config,
)
from polimi_sim.common.overlay import report, resolve
from polimi_sim.common.vehicle import vehicle_preset

# ideal:=true: the models pass everything through, to compare against the normal run.
# Safety behaviour (the VESC timeout, steering clamp) and the 40 Hz scan rate stay.
IDEAL_LIDAR: dict[str, bool | int | float] = {'effects_enabled': False, 'blocks': 1, 'publish_delay': 0.0}
IDEAL_ACTUATION: dict[str, float] = {
    'command_delay': 0.0, 'servo_delay': 0.0, 'steer_offset': 0.0,
    'servo_rate': 1000.0, 'accel_max': 1000.0, 'brake_max': 1000.0,
}
IDEAL_ODOM: dict[str, float] = {'speed_scale_error': 0.0, 'speed_noise_std': 0.0, 'speed_deadband': 0.0}
# /map and /initialpose belong to the stack (SLAM, AMCL). Each rule names its node, so it never
# reaches the foxglove_bridge that the gym's launch starts.
GYM_REMAPS: tuple[tuple[str, str], ...] = (
    ('bridge:/initialpose', '/sim/initialpose'),
    ('map_server:/map', '/sim/map'),
)


def with_gym_remaps(gym: LaunchDescriptionEntity) -> GroupAction:
    """The gym's include, scoped with the node-scoped remaps of GYM_REMAPS."""
    return GroupAction([*(SetRemap(src=src, dst=dst) for src, dst in GYM_REMAPS), gym])


def teleop_parameters(params_file: str, teleop_topic: str) -> list[str | dict[str, str]]:
    """teleop_bridge's parameters: its file, and the topic it publishes on (ackermann_cmd alone, manual/key/drive under polimi_sim_bringup)."""
    return [params_file, {'output_topic': teleop_topic}]


def _setup(context: LaunchContext) -> list[LaunchDescriptionEntity]:
    def arg(name: str) -> str:
        return os.path.expanduser(LaunchConfiguration(name).perform(context))

    ideal = arg('ideal').lower() in ('true', '1')
    if arg('ideal').lower() not in ('true', '1', 'false', '0'):
        raise RuntimeError("ideal must be 'true' or 'false'")
    # Wheel odometry still drifts from tyre slip: in ideal mode draw everything on the truth.
    map_to_odom = 'truth' if ideal and arg('debug_map_to_odom') == 'off' else arg('debug_map_to_odom')

    # Independent files: which map, which laser, where the laser sits, the gym's common part and
    # the models. Each comes from config_dir if it has it, else from the package's defaults.
    config_dir = arg('config_dir')
    world_source = os.path.join(arg('maps_dir'), 'src', f"{arg('map')}.yaml")
    if config_dir and os.path.isfile(world_source):
        # A room world: regenerate it at every start (fast and byte-identical), so an edit needs no extra step.
        from polimi_sim.world.car import load_car
        from polimi_sim.world.generate import generate

        try:
            car, truth_frame = load_car(config_dir)
            for line in generate(world_source, config_dir, car, truth_frame=truth_frame):
                launch.logging.get_logger('make_world').info(line)
        except (ValueError, KeyError, FileNotFoundError) as ex:
            raise RuntimeError(f'make_world {world_source}: {ex}') from ex
    defaults = os.path.join(get_package_share_directory('polimi_sim'), 'config', 'defaults')
    relative = {
        'map': f"sim/maps/{arg('map')}.yaml", 'lidar': f"sim/lidar/{arg('lidar')}.yaml", 'car_lidar': 'car/lidar.yaml',
        'mount': 'car/laser_mount.yaml', 'body': 'car/body.yaml', 'gym': 'sim/gym.yaml',
        'actuation': 'sim/actuation_model.yaml', 'odom': 'sim/odom_model.yaml', 'teleop': 'sim/teleop_bridge.yaml',
    }
    overrides = {'actuation': arg('actuation_params'), 'odom': arg('odom_params'), 'teleop': arg('teleop_params')}
    camera = arg('camera')
    try:
        files = {k: resolve(rel, config_dir, defaults) for k, rel in relative.items() if not overrides.get(k)}
        has_scene = 'scene' in load_yaml(files['map'].path).get('world', {})
        if has_scene and camera != 'none':
            files.update(camera_files(camera, arg('camera_profile'), config_dir, defaults))
            files['camera_mount'] = resolve('car/camera_mount.yaml', config_dir, defaults)
    except (FileNotFoundError, ValueError) as ex:
        raise RuntimeError(str(ex)) from ex
    info, warnings = report(list(files.values()), config_dir)
    logger = launch.logging.get_logger('sim_car')
    for line in info:
        logger.info(line)
    for line in warnings:
        logger.warning(line)
    for key, path in overrides.items():
        if path:
            logger.info(f'config: {relative[key]} <- {path} (argument)')
    path_of = {**{k: f.path for k, f in files.items()}, **{k: v for k, v in overrides.items() if v}}
    map_file, lidar_file, mount_file, gym_file = (path_of[k] for k in ('map', 'lidar', 'mount', 'gym'))
    try:
        mount = load_mount(mount_file)
        car_lidar = load_car_lidar(path_of['car_lidar'])
    except ValueError as ex:
        raise RuntimeError(str(ex)) from ex
    lidar = {**load_lidar(lidar_file), **car_lidar}
    yaw = laser_yaw(mount, lidar)
    body = load_body(path_of['body'])
    map_dir = os.path.dirname(map_file)
    world = {k: resolve_relative(str(v), map_dir) for k, v in load_yaml(map_file).get('world', {}).items()}
    gym_params = build_gym_config(load_yaml(gym_file), load_yaml(map_file), lidar, mount, map_dir)
    preset = vehicle_preset(str(gym_params['bridge']['ros__parameters']['vehicle_params']))
    gym_config = write_gym_config(gym_params, f"{arg('map')}_{arg('lidar')}")

    gym = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('f1tenth_gym_ros'), 'launch', 'gym_bridge_launch.py'
        )),
        launch_arguments={
            'config': gym_config, 'open_foxglove': 'false', 'foxglove_port': arg('foxglove_port'),
            'foxglove_layout': os.path.join(
                get_package_share_directory('polimi_sim'), 'config', 'foxglove', 'polimi_sim.json'
            ),
        }.items(),
    )
    lidar_model = Node(
        package='polimi_sim', executable='lidar_model', name='lidar_model', output='screen',
        parameters=[lidar_file, car_lidar, {
            'sim_config': gym_config,
            'lidar_map': str(world.get('room_lidar', '')),
            'mount_x': mount['x'],
            'mount_y': mount['y'],
            'mount_yaw': yaw,
        }, IDEAL_LIDAR if ideal else {}],
    )
    actuation_model = Node(
        package='polimi_sim', executable='actuation_model', name='actuation_model', output='screen',
        parameters=[path_of['actuation'], {
            'max_steer_left': body['steer_max_left'], 'max_steer_right': body['steer_max_right'],
        }, IDEAL_ACTUATION if ideal else {}],
    )
    odom_model = Node(
        package='polimi_sim', executable='odom_model', name='odom_model', output='screen',
        parameters=[path_of['odom'], {'debug_map_to_odom': map_to_odom, 'wheelbase': preset.lf + preset.lr}, IDEAL_ODOM if ideal else {}],
    )
    teleop_bridge = Node(
        package='polimi_sim', executable='teleop_bridge', name='teleop_bridge', output='screen',
        parameters=teleop_parameters(path_of['teleop'], arg('teleop_topic')),
    )
    static_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', name='static_baselink_to_laser',
        arguments=[
            '--x', str(mount['x']), '--y', str(mount['y']), '--z', str(mount['z']),
            '--yaw', str(yaw), '--roll', str(mount['roll']),
            '--frame-id', 'base_link', '--child-frame-id', 'laser',
        ],
    )
    start = gym_params['bridge']['ros__parameters']
    truth_frame = str(start.get('truth_frame', 'map'))
    sim_reset = Node(
        package='polimi_sim', executable='sim_reset', name='sim_reset', output='screen',
        parameters=[{'sx': float(start['sx']), 'sy': float(start['sy']), 'stheta': float(start['stheta']),
                     'truth_frame': truth_frame}],
    )
    nodes = [with_gym_remaps(gym), lidar_model, actuation_model, odom_model, teleop_bridge, static_tf,
             sim_reset]
    if 'tape' in world:  # a room world: the track's truth and its evaluation
        nodes.append(Node(
            package='polimi_sim', executable='world_publisher', name='world_publisher', output='screen',
            parameters=[{'tape': world['tape'], 'truth_frame': truth_frame}],
        ))
        nodes.append(Node(
            package='polimi_sim', executable='track_monitor', name='track_monitor', output='screen',
            parameters=[{'tape': world['tape'], 'world': arg('map'), 'lr': preset.lr,
                         'track_width': body['track_width']}],
        ))
    if 'camera_mount' in path_of:
        keys: tuple[str, ...] = ('camera_mode', 'camera_calibration', 'camera_profiles')
        camera_paths = {k: path_of[k] for k in keys if k in path_of}
        nodes += _camera_nodes(camera_paths, path_of['camera_mount'], arg('camera_profile'), world, arg('map'))
    elif not has_scene:
        logger.info(f"camera: off, sim/maps/{arg('map')}.yaml has no world: block (the camera draws room worlds only)")
    else:
        logger.info('camera: off (camera:=none)')
    return nodes


def camera_tf_arguments(mount: dict[str, float], color_in_link: tuple[float, float, float]) -> tuple[list[str], list[str]]:
    """static_transform_publisher arguments: base_link -> camera_link (the mount), camera_link -> colour optical frame."""
    keys = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
    optical = dict(zip(keys, (*color_in_link, *OPTICAL_RPY), strict=True))
    return ([a for k in keys for a in (f'--{k}', str(mount[k]))] + ['--frame-id', 'base_link', '--child-frame-id', 'camera_link'],
            [a for k in keys for a in (f'--{k}', str(optical[k]))]
            + ['--frame-id', 'camera_link', '--child-frame-id', 'camera_color_optical_frame'])


def _camera_nodes(files: dict[str, str], mount_file: str, profile: str, world: dict[str, str], name: str) -> list[Node]:
    """camera_model and the camera's static TFs: base_link -> camera_link (the mount), camera_link -> optical frame."""
    try:
        camera = load_camera(**files, profile=profile)
        mount = load_camera_mount(mount_file)
    except ValueError as ex:
        raise RuntimeError(str(ex)) from ex
    mount_args, optical_args = camera_tf_arguments(mount, camera.color_in_link)
    return [
        Node(package='tf2_ros', executable='static_transform_publisher', name='static_baselink_to_camera_link',
             arguments=mount_args),
        Node(package='tf2_ros', executable='static_transform_publisher', name='static_camera_link_to_color_optical',
             arguments=optical_args),
        Node(
            package='polimi_sim', executable='camera_model', name='camera_model', output='screen',
            parameters=[{'scene': world['scene'], 'tape': world['tape'], **files, 'profile': profile,
                         'world': name, **{f'mount_{key}': value for key, value in mount.items()}}],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    arguments = [
        ('map', 'spielberg', 'Map: a file name in sim/maps/ (defaults: spielberg | levine).'),
        ('lidar', 'sl450', "Laser: a file name in sim/lidar/; its rate and front are the car's (car/lidar.yaml)."),
        ('config_dir', '', "A car's config directory; each file it lacks comes from the defaults."),
        ('maps_dir', '~/ws/maps', 'Room worlds: <maps_dir>/src/<map>.yaml is regenerated into config_dir at start.'),
        ('actuation_params', '', 'actuation_model parameter file; empty = sim/actuation_model.yaml from the overlay.'),
        ('odom_params', '', 'odom_model parameter file; empty = sim/odom_model.yaml from the overlay.'),
        ('teleop_params', '', 'teleop_bridge parameter file; empty = sim/teleop_bridge.yaml from the overlay.'),
        ('teleop_topic', 'ackermann_cmd', 'teleop_bridge output: ackermann_cmd drives directly; polimi_sim_bringup sets manual/key/drive.'),
        ('ideal', 'false', 'true: no sensor or actuator imperfections, and debug_map_to_odom truth.'),
        ('debug_map_to_odom', 'off', 'map -> odom for debugging: off | static | truth. off with SLAM.'),
        ('foxglove_port', '8765', 'Port foxglove_bridge listens on; the scripts pass FOXGLOVE_PORT, published 1:1 on the host.'),
        ('camera', DEFAULT_CAMERA, 'Camera: a file name in sim/camera/, drawn on a map with a world: block; none = no camera.'),
        ('camera_profile', '', "A mode in the camera's file (720p30); empty = the car's own mode (car/camera.yaml)."),
    ]
    return LaunchDescription([
        *[DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in arguments],
        OpaqueFunction(function=_setup),
    ])
