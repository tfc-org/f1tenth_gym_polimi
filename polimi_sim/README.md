# polimi_sim

The simulator as the car: f1tenth_gym_ros (the package next to this folder) plus models of the car's LiDAR, camera, actuation and wheel odometry, and the car's frames. It stops at the car interface: everything above `/ackermann_cmd`, the mux included, is the stack's (`polimi_bringup` in f1tenth_polimi), so the stack talks to it through the same topics and frames as on the real car.

The design (each model, its parameters, the frames, the known limits) is in `TDD_Gym`, in [f1tenth_polimi](https://github.com/tfc-org/f1tenth_polimi) under `docs/software/PDF_Documentation/sim/`.

## What the workspace needs

- This repo (branch `dev-jazzy-polimi`): `f1tenth_gym_ros` and `polimi_sim`. colcon and rosdep don't look inside a package, so name this folder explicitly: `colcon build --base-paths src src/f1tenth_gym_ros/polimi_sim`, and the same paths for `rosdep install --from-paths`.
- f1tenth_gym `dev-jax`, installed with pip (Python 3.12, ROS 2 Jazzy). Set `JAX_PLATFORMS=cpu` when there is no GPU.

## Run

```bash
ros2 launch polimi_sim sim_car.launch.py                                # defaults: spielberg, sl450
ros2 launch polimi_sim sim_car.launch.py map:=levine ideal:=true        # no imperfections
ros2 launch polimi_sim sim_car.launch.py config_dir:=$HOME/ws/config    # a real car's configs
```

There is no mux here. Alone, `teleop_bridge` publishes `/cmd_vel` straight on `/ackermann_cmd` (`teleop_topic`, default `ackermann_cmd`): it drives, with no 0.2 s timeout and no autonomy input. Under `polimi_bringup`'s `stack.launch.py hw:=sim`, `teleop_topic:=teleop` feeds the stack's mux, as the joystick does on the car.

## Configs

`config/defaults/` holds every file the launch needs, at stock f1tenth and datasheet values, never a measured car; each file says so on its first line:

| File | What |
|---|---|
| `sim/gym.yaml` | the bridge's common parameters |
| `maps/spielberg.yaml`, `maps/levine.yaml` | map and start pose (rear axle) |
| `lidar/sl450.yaml` | the laser model; `front_deg` is the angle the sensor calls its front (SL450: 180, it counts from its cable) |
| `car/laser_mount.yaml` | `base_link` to `laser`: where the sensor sits and its front points. The TF's yaw is this yaw minus `front_deg` |
| `car/body.yaml` | track width and the servo clamp on each side |
| `camera/gemini_335l.yaml` | camera profile (`720p30`), intrinsics, `plumb_bob` distortion |
| `car/camera_mount.yaml` | `base_link` to `camera_link` (placeholder until chosen and measured) |
| `actuation_model.yaml`, `odom_model.yaml`, `teleop_bridge.yaml` | the other models |

With `config_dir:=<dir>`, each file is taken from `<dir>/<same path>` if it exists, else from the defaults. The launch logs where each one came from:

```
config: car/laser_mount.yaml <- /home/me/ws/config
config: sim/gym.yaml <- defaults
config: 2 from /home/me/ws/config, 5 defaults
```

It warns when `config_dir` lacks one of the measured car's files (`car/`, `lidar/`, `camera/`); the other defaults are expected. `actuation_params:=`, `odom_params:=` and `teleop_params:=` take a model file directly.

## Room worlds and evaluation

- `ros2 run polimi_sim make_world <maps>/src/<world>.yaml --config-dir <config>` turns one source file (room, objects, taped track, start) into `<maps>/<world>/` (collision map, LiDAR slice, `scene.yaml`, `tape.yaml`, `centerline.csv`) and `<config>/maps/<world>.yaml`. The launch does it at every start when `<maps_dir>/src/<map>.yaml` exists (`maps_dir:=`, default `~/ws/maps`).
- On such a map, `camera_model` draws the Gemini 335L colour stream from the world at the truth pose: `/camera/color/image_raw` (`rgb8`, 30 Hz) and `camera_info`, with the TFs `base_link -> camera_link -> camera_color_optical_frame`; `camera:=none` switches it off. In Foxglove use the JPEG preview `/camera/color/image_raw/compressed` (10 Hz, half size, encoded only while subscribed), never the raw topic. It writes its render-speed benchmark to `~/ws/runs/benchmarks/` after 60 s.
- `ros2 run polimi_sim render_frame <world> --pose x y yaw --out frame.png` draws one frame without ROS; `--footprint` prints the floor the camera mount sees and where the tape lines come into view.
- On such a map, `world_publisher` draws the tape on `/sim/truth/tape` and `track_monitor` publishes `/sim/eval/*` and `/sim/health/*` and writes a CSV line per lap to `~/ws/runs`. `sim_reset` (every map) serves `/sim/reset` and `/sim/reset_pose`.

## Truth frame and the stack's topics

- The gym's truth is in `sim_world` (`truth_frame` in `sim/gym.yaml`, a parameter of this fork's bridge): the TF `sim_world -> ego_racecar/base_link`, `/ego_racecar/odom` and the gym's map. `map` stays free for SLAM and AMCL.
- Two gym topics move out of the stack's way: the bridge's `/initialpose` to `/sim/initialpose` (a pose there teleports the car) and map_server's `/map` to `/sim/map`. Each remap names its node (`bridge:/initialpose`), because the gym's launch also starts `foxglove_bridge`, which an unscoped remap would reach too.
- `odom_model`'s `debug_map_to_odom` (`static`, `truth`) publishes `map -> odom` under its `map_frame`, plus a static identity `sim_world -> map`, so the stack's tree and the truth line up.
- Foxglove: open `config/foxglove/polimi_sim.json` (fixed frame `sim_world`, `/sim/map`, `/scan` and the tape `/sim/truth/tape` in both 3D panels, the pose tool on `/sim/initialpose`); the launch logs its path. Topic visibility is per panel. `/scan` is in the car's `laser` frame, so it shows only when something publishes `map -> odom`: `debug_map_to_odom:=truth`, `make sim-ideal`, or localization.

## Tests

```bash
python3 -m pytest test -q
```

`test/lidar/test_raycast.py` needs f1tenth_gym and f1tenth_gym_ros, and `test/launch/` needs `launch_ros`, so they run only in a simulator image. Lint and types: `ruff check .` and `mypy` from this folder (`pyproject.toml`).
