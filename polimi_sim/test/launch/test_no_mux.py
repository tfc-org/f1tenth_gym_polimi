"""The simulator starts no mux: the mux is the stack's (TDD_F1tenth DEC-08). Reads the launch file's syntax, so it runs on the host."""
import ast
import pathlib

LAUNCH_FILE = pathlib.Path(__file__).parents[2] / 'launch' / 'sim_car.launch.py'


def test_no_mux_in_the_simulator() -> None:
    strings = {node.value for node in ast.walk(ast.parse(LAUNCH_FILE.read_text()))
               if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert 'ackermann_mux' not in strings
