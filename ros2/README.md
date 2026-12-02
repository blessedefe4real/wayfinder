# Wayfinder on a real Pioneer P3-DX (ROS 2)

`wayfinder_bridge.py` runs the step-5 `MissionController` on a robot through ROS 2.

> **Status: untested on hardware.** It was written against RosAria / ros2aria topic
> conventions without access to ROS 2 or a robot. The conversions it uses
> (`wayfinder/ros_conversions.py`) are unit-tested; the node itself is not.

## Topics (parameters, with defaults)

| Parameter | Default | Type | Used for |
|---|---|---|---|
| `sonar_topic` | `/sonar_pointcloud2` | sensor_msgs/PointCloud2 | 8 front sonar ranges (binned by beam angle) |
| `odom_topic` | `/pose` | nav_msgs/Odometry | wheel speeds from the twist (motion model input) |
| `image_topic` | `/camera/image_raw` | sensor_msgs/Image (rgb8/bgr8) | CNN target detection (resized to 64x48) |
| `cmd_topic` | `/cmd_vel` | geometry_msgs/Twist | wheel speeds -> linear.x, angular.z |

## Before driving a real robot

1. **No odometry calibration lab needed (step 7).** The bridge runs
   `WAYFINDER_V7_RAW`, which starts from raw encoder odometry and learns the wheel
   errors itself while driving, using MCL against your map. In simulation this
   matched the lab-calibrated stack (93% vs 93% of held-out missions). If you do have
   motion capture, `wayfinder/ml/odometry_learning.py` can still fit a lab model.
2. **Map your room, or fit a lidar.** MCL and the person-vs-furniture test need walls
   and furniture as segments / circles: replace `report_map()` in the node. **No map?**
   Fit a 2-D lidar (an RPLIDAR-class scanner on `/scan`) and start the node with
   `-p stack:=v1.3`: it builds its own map with the lidar, uses it for safety, and tracks
   the person in it too (steps 11-13). In simulation, with no map and wheels it was never calibrated on, it
   completed 90% of held-out hard missions with no collisions; sonar-only SLAM managed
   5%. Set `lidar_x`, `lidar_y`, `lidar_yaw` to the scanner's mounting position.
   Sonar-only SLAM (`WAYFINDER_V8`) is only worth trying on wheels it was calibrated on.
3. **Fine-tune the CNN on real camera frames** of your target. It was trained only on
   rendered 64x48 frames.
4. **The bridge runs the step-7 stack** (`WAYFINDER_V7_RAW` in `wayfinder/mission.py`):
   step 6's swept-path safety envelope, safe give-up on blocked waypoints, map
   maintenance and robust MCL, plus self-calibration from raw odometry. Watch the
   learned parameters (`controller.calib.params`): the scrub term should settle near a
   small negative number within a few minutes of driving.
5. Start slowly, with the e-stop in reach. RosAria stops the robot if `cmd_vel` goes
   quiet for 600 ms, so a crashed node stops the robot.

```bash
pip install -e /path/to/wayfinder     # needs numpy only
python3 ros2/wayfinder_bridge.py --ros-args -p image_topic:=/your/camera/image_raw
```
