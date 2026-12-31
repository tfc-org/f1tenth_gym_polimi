from collections.abc import Iterator

import pytest

rclpy = pytest.importorskip('rclpy')

from nav_msgs.msg import Odometry  # noqa: E402
from std_srvs.srv import Empty  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from polimi_sim.odom.node import OdomModelNode  # noqa: E402


class _Sent:
    def __init__(self) -> None:
        self.messages: list[TFMessage] = []

    def publish(self, msg: TFMessage) -> None:
        self.messages.append(msg)

    def odom_x(self) -> float:
        """Where the last message, all that a late subscriber gets, puts odom."""
        return {t.child_frame_id: t.transform.translation.x for t in self.messages[-1].transforms}['odom']


@pytest.fixture
def node() -> Iterator[OdomModelNode]:
    rclpy.init(args=['--ros-args', '-p', 'debug_map_to_odom:=static'], domain_id=98)
    node = OdomModelNode()
    node._static_tf = _Sent()
    yield node
    node.destroy_node()
    rclpy.shutdown()


def _truth(node: OdomModelNode, x: float) -> None:
    msg = Odometry()
    msg.header.frame_id = 'sim_world'
    msg.pose.pose.position.x = x
    msg.pose.pose.orientation.w = 1.0
    node._on_truth(msg)


@pytest.mark.parametrize('gym_first', [True, False])
def test_a_reset_moves_the_pin_whichever_comes_first(node: OdomModelNode, gym_first: bool) -> None:
    _truth(node, 0.0)
    node._odometry.update(0.02, 2.0, 0.0)
    if gym_first:
        _truth(node, 5.0)
        assert node._static_tf.odom_x() == 0.0
    node._on_reset(Empty.Request(), Empty.Response())
    if not gym_first:
        _truth(node, 0.04)   # the gym has not moved the car yet
    _truth(node, 5.0)
    assert node._static_tf.odom_x() == 5.0


def test_the_pin_stays_once_the_car_drives(node: OdomModelNode) -> None:
    _truth(node, 0.0)
    _truth(node, 0.0)
    node._odometry.update(0.02, 2.0, 0.0)
    _truth(node, 0.04)
    assert len(node._static_tf.messages) == 1
