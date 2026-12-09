"""Position and torque commands for the Niryo Ned Gripper 1."""
import json
import time

import websocket


GRIPPER_ID = 11


class GripperRegisterReadError(ValueError):
    """The TTL driver could not read feedback from the gripper."""


def require_healthy(status):
    errors=[(n,c) for n,c in zip(status.motor_names,status.hardware_errors) if c]
    if errors or not status.connection_up or status.calibration_needed or status.calibration_in_progress:
        print('Hardware details:',vars(status))
        raise ValueError(f'Hardware not ready: {errors}.')


def ros_service(ip_address, service, arguments):
    """Make one ROS service call. A lost response must never resend an actuator command."""
    request_id = 'dice-gripper-' + service.rsplit('/', 1)[-1]
    connection = websocket.create_connection(f'ws://{ip_address}:9090', timeout=8)
    try:
        connection.send(json.dumps(dict(op='call_service', service=service, args=arguments, id=request_id)))
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            connection.settimeout(max(.01, deadline - time.monotonic()))
            reply = json.loads(connection.recv())
            if reply.get('id') != request_id:
                continue
            if reply.get('op') == 'status' and reply.get('level') == 'error':
                raise ValueError(f'ROS service error: {reply.get("msg")}')
            if reply.get('op') == 'service_response':
                if reply.get('result') is not True:
                    raise ValueError(f'ROS service rejected {service}: {reply.get("values")}')
                return reply['values']
        raise TimeoutError(f'No response from {service}. Command will not be retried.')
    finally:
        connection.close()


def read_gripper_specs(robot, ip_address):
    status = robot.get_hardware_status()
    require_healthy(status)
    motors = dict(zip(status.motor_names, status.motor_types))
    if (status.hardware_version != 'ned' or motors.get('Tool') != 'xl320'
            or robot.get_current_tool_id().value != GRIPPER_ID):
        raise ValueError('Custom gripper commands require Ned with Gripper 1 (XL-320, ID 11).')
    parameters = ros_service(ip_address, '/rosapi/get_param', {'name': '/niryo_robot_tools_commander/tool_list'})
    tools = json.loads(parameters['value'])
    tool = next((entry for entry in tools if entry.get('id') == GRIPPER_ID and entry.get('type') == 'gripper'), None)
    if tool is None:
        raise ValueError('Gripper 1 setup not found in the robot configuration.')
    return tool['specs']


def wait_for_gripper_register(robot, ip_address, address, target, tolerance, label):
    # The driver may acknowledge before applying the corresponding actuator command.
    deadline = time.monotonic() + 2.0
    while True:
        require_healthy(robot.get_hardware_status())
        reading = ros_service(ip_address, '/niryo_robot/ttl_driver/read_custom_value', dict(
            id=GRIPPER_ID, reg_address=address, byte_number=2,
        ))
        actual = reading.get('value')
        if reading.get('status') == -119:
            raise GripperRegisterReadError(f'Cannot verify actual Gripper 1 {label}: {reading}')
        if reading.get('status') != 1 or type(actual) is not int or not 0 <= actual <= 1023:
            raise ValueError(f'Cannot verify actual Gripper 1 {label}: {reading}')
        if abs(actual - target) <= tolerance:
            require_healthy(robot.get_hardware_status())
            return actual
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(
                f'Gripper 1 did not reach {target} counts within 2 seconds. '
                f'Last {label}: {actual} counts (tolerance: {tolerance} counts).'
            )
        time.sleep(min(0.1, remaining))


def prepare_partial_open(robot, percent, *, speed, ip_address):
    """Read the mounted Ned1 Gripper 1 settings and prepare a verified partial-opening command."""
    if type(percent) is not int or not 1 <= percent <= 99:
        raise ValueError('Partial opening must be an integer percent from 1 to 99.')
    specs = read_gripper_specs(robot, ip_address)
    closed, opened = specs['close_position'], specs['open_position']
    hold, maximum = specs['open_hold_torque'], specs['open_max_torque']
    if any(type(value) is not int for value in (closed, opened, hold, maximum)) or not (
        0 <= closed < opened <= 1023 and 0 <= hold <= maximum <= 1023
    ):
        raise ValueError('Invalid Gripper 1 positions or opening torque in the robot configuration.')
    position = round(closed + (opened - closed) * percent / 100)
    speed_limits = specs['limit_open_speed']
    if not closed < position < opened or not speed_limits['min'] <= speed <= speed_limits['max']:
        raise ValueError('Partial position or opening speed is outside the configured tool range.')
    print(f'Partial opening: {position} counts ({percent}% of configured travel {closed} to {opened}).')
    print('Opening torque settings are copied from the installed Gripper 1 configuration.')

    def open_partially(**options):
        if options['speed'] != speed:
            raise ValueError('Opening speed changed after validation.')
        require_healthy(robot.get_hardware_status())
        if robot.get_current_tool_id().value != GRIPPER_ID:
            raise ValueError('The selected tool changed before opening.')
        print(f'Sending partial opening: target {position}, speed {speed}.', flush=True)
        reply = ros_service(ip_address, '/niryo_robot/tools/open_gripper', dict(
            id=GRIPPER_ID, position=position, speed=speed, hold_torque=hold, max_torque=maximum,
        ))
        # Niryo ToolsInterfaceCore reports GRIPPER_STATE_OPEN (0x10) after sending the opening commands.
        if reply.get('state') != 0x10:
            raise ValueError(f'Unexpected gripper response: {reply}. No retry.')
        print('Partial opening acknowledged. Checking actual position.', flush=True)
        # XL-320 Present Position is a two-byte read-only register at address 37.
        actual = wait_for_gripper_register(robot, ip_address, 37, position, 8, 'position')
        print(f'Partial opening target: {position} counts. Actual position: {actual} counts.', flush=True)

    return open_partially


def prepare_reduced_close(robot, percent, *, speed, ip_address):
    """Scale both configured closing torques and verify the applied hold limit."""
    if type(percent) is not int or not 1 <= percent <= 99:
        raise ValueError('Closing torque must be an integer percent from 1 to 99.')
    specs = read_gripper_specs(robot, ip_address)
    position = specs['close_position']
    configured_hold, configured_max = specs['close_hold_torque'], specs['close_max_torque']
    if any(type(value) is not int for value in (position, configured_hold, configured_max)) or not (
        0 <= position <= 1023 and 0 < configured_hold <= configured_max <= 1023
    ):
        raise ValueError('Invalid Gripper 1 closing position or torque in the robot configuration.')
    speed_limits = specs['limit_close_speed']
    if not speed_limits['min'] <= speed <= speed_limits['max']:
        raise ValueError('Closing speed is outside the configured tool range.')
    hold = round(configured_hold * percent / 100)
    maximum = round(configured_max * percent / 100)
    if not 0 < hold <= maximum:
        raise ValueError('Requested closing torque rounds to a zero limit.')
    print(f'Closing torque: {percent}% of configured limits. '
          f'Peak {maximum}/{configured_max}, hold {hold}/{configured_hold}.')

    def close_with_reduced_torque(**options):
        if options['speed'] != speed:
            raise ValueError('Closing speed changed after validation.')
        require_healthy(robot.get_hardware_status())
        if robot.get_current_tool_id().value != GRIPPER_ID:
            raise ValueError('The selected tool changed before closing.')
        reply = ros_service(ip_address, '/niryo_robot/tools/close_gripper', dict(
            id=GRIPPER_ID, position=position, speed=speed, hold_torque=hold, max_torque=maximum,
        ))
        if reply.get('state') != 0x11:
            raise ValueError(f'Unexpected gripper close response: {reply}. No retry.')
        # XL-320 Torque Limit is a two-byte register at address 35.
        actual = wait_for_gripper_register(robot, ip_address, 35, hold, 0, 'holding torque limit')
        print(f'Gripper holding torque limit verified: {actual} counts.', flush=True)

    return close_with_reduced_torque
