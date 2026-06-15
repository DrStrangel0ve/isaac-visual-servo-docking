from visual_servo_docking.controller import VisualServoController


def test_controller_searches_when_target_is_lost():
    controller = VisualServoController()

    command = controller.command(offset=0.0, visibility=0.1)

    assert command.reason == "searching"
    assert command.linear_mps == 0.0
    assert command.angular_rps > 0.0


def test_controller_turns_toward_visible_offset():
    controller = VisualServoController(max_linear_mps=0.2, max_angular_rps=1.0)

    command = controller.command(offset=0.5, visibility=1.0, area_fraction=0.01)

    assert command.reason == "tracking"
    assert 0.0 < command.linear_mps < 0.2
    assert command.angular_rps < 0.0


def test_controller_stops_when_close():
    controller = VisualServoController(close_area_threshold=0.1)

    command = controller.command(offset=0.02, visibility=1.0, area_fraction=0.12)

    assert command.reason == "docked"
    assert command.should_stop
    assert command.linear_mps == 0.0
    assert command.angular_rps == 0.0

