"""Confirmed empty-gripper diagnostics without arm commands or resets."""
import json
import time

import websocket
from pyniryo import NiryoRobot

ROBOT_IP='169.254.200.200'
DEFAULT_GRIPPER_SPEED = 300


def require_healthy(status):
    errors=[(n,c) for n,c in zip(status.motor_names,status.hardware_errors) if c]
    if errors or not status.connection_up or status.calibration_needed or status.calibration_in_progress:
        print('Hardware details:',vars(status))
        raise ValueError(f'Hardware not ready: {errors}. No retry or reset.')


def test_empty_open(robot, confirm=input, watch_seconds=15):
    if not robot.get_current_tool_id().name.startswith('GRIPPER_'):
        raise ValueError('A gripper must be selected in Studio.')
    require_healthy(robot.get_hardware_status())
    if robot.get_learning_mode():
        raise ValueError('Disable Learning Mode and release manual controls first.')
    print(f'ONE EMPTY OPEN TEST: opens once at speed {DEFAULT_GRIPPER_SPEED}, then reads status for {watch_seconds} seconds.')
    print('No arm commands, closing, calibration or reset. Gripper must be EMPTY, free of contact.')
    print('Keep hands away from fingers; stop manual controls before confirming.')
    if confirm('Type TEST EMPTY OPEN, anything else cancels: ').strip() != 'TEST EMPTY OPEN':
        print('Cancelled. No actuator command sent.')
        return False
    require_healthy(robot.get_hardware_status())
    if robot.get_learning_mode():
        raise ValueError('Learning Mode changed. No actuator command sent.')
    # Speed is the supported control for Ned1; torque percentages are Ned2-only.
    robot.open_gripper(speed=DEFAULT_GRIPPER_SPEED,max_torque_percentage=30,hold_torque_percentage=10)
    deadline=time.monotonic()+watch_seconds
    while True:
        status=robot.get_hardware_status()
        require_healthy(status)
        if time.monotonic() >= deadline:
            print('EMPTY OPEN PASSED: no hardware errors during the observation window.')
            print('This does not yet test gripping or release with an object.')
            return True
        time.sleep(.5)



def ros_service(service, arguments):
    """Make one ROS service call. A lost response must never resend an actuator command."""
    request_id = 'empty-gripper-' + service.rsplit('/', 1)[-1]
    connection = websocket.create_connection(f'ws://{ROBOT_IP}:9090', timeout=8)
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


def prepare_partial_open(robot):
    """Read the mounted Ned1 Gripper 1 settings and prepare one 90% opening."""
    status = robot.get_hardware_status()
    require_healthy(status)
    motors = dict(zip(status.motor_names, status.motor_types))
    if status.hardware_version != 'ned' or motors.get('Tool') != 'xl320' or robot.get_current_tool_id().value != 11:
        raise ValueError('Partial opening is only verified for Ned with Gripper 1 (XL-320, ID 11).')
    parameters = ros_service('/rosapi/get_param', {'name': '/niryo_robot_tools_commander/tool_list'})
    tools = json.loads(parameters['value'])
    tool = next((entry for entry in tools if entry.get('id') == 11 and entry.get('type') == 'gripper'), None)
    if tool is None:
        raise ValueError('Gripper 1 setup not found in the robot configuration.')
    specs = tool['specs']
    closed, opened = specs['close_position'], specs['open_position']
    hold, maximum = specs['open_hold_torque'], specs['open_max_torque']
    if any(type(value) is not int for value in (closed, opened, hold, maximum)) or not (
        0 <= closed < opened <= 1023 and 0 <= hold <= maximum <= 1023
    ):
        raise ValueError('Invalid Gripper 1 positions or opening torque in the robot configuration.')
    position = round(closed + .9 * (opened - closed))
    if not closed < position < opened or not specs['limit_open_speed']['min'] <= DEFAULT_GRIPPER_SPEED <= specs['limit_open_speed']['max']:
        raise ValueError('Partial position or diagnostic speed is outside the configured tool range.')
    print(f'Partial opening: {position} counts (90% of configured travel {closed} to {opened}).')
    print('Opening torque settings are copied from the installed Gripper 1 configuration.')

    def open_partially(**options):
        if robot.get_current_tool_id().value != 11:
            raise ValueError('The selected tool changed before opening.')
        reply = ros_service('/niryo_robot/tools/open_gripper', dict(
            id=11, position=position, speed=options['speed'], hold_torque=hold, max_torque=maximum,
        ))
        # Niryo ToolsInterfaceCore reports GRIPPER_STATE_OPEN (0x10) after sending the opening commands.
        if reply.get('state') != 0x10:
            raise ValueError(f'Unexpected gripper response: {reply}. No retry.')
        print('Controller acknowledged partial opening. Check the actual fingers visually.', flush=True)

    return open_partially


def test_empty_close_open(robot, confirm=input, watch_seconds=15, after_open_seconds=None,
                          partial_open_90=False, reclose_after_open=False):
    if partial_open_90 and reclose_after_open:
        raise ValueError('Test partial opening and immediate reclose separately.')
    if after_open_seconds is None:
        after_open_seconds = watch_seconds
    if not robot.get_current_tool_id().name.startswith('GRIPPER_'):
        raise ValueError('A gripper must be selected in Studio.')
    require_healthy(robot.get_hardware_status())
    if robot.get_learning_mode():
        raise ValueError('Disable Learning Mode and release manual controls first.')
    open_command = prepare_partial_open(robot) if partial_open_90 else robot.open_gripper
    print(f'Speed {DEFAULT_GRIPPER_SPEED}. No arm commands, reset or retries. Gripper must be EMPTY, free of contact.')
    if reclose_after_open:
        print('EMPTY RECLOSE TEST: close, observe, open, check hardware, then close again if healthy.')
        print(f'Checking for {watch_seconds}s after first close and {after_open_seconds}s after final close.')
        confirmation = 'TEST EMPTY RECLOSE'
    else:
        print('EMPTY CLOSE-OPEN TEST: closes ONCE, observes, then opens ONCE and observes.')
        print(f'Observing for {watch_seconds}s after closing and {after_open_seconds}s after opening.')
        confirmation = 'TEST EMPTY OPEN 90' if partial_open_90 else 'TEST EMPTY CLOSE OPEN'
    print('Keep hands away from fingers.')
    if confirm(f'Type {confirmation}, anything else cancels: ').strip() != confirmation:
        print('Cancelled. No actuator command sent.')
        return False
    stages = [
        ('close empty gripper', robot.close_gripper, watch_seconds),
        ('reopen empty gripper to 90%' if partial_open_90 else 'reopen empty gripper',
         open_command, 0 if reclose_after_open else after_open_seconds),
    ]
    if reclose_after_open:
        stages.append(('close again after opening', robot.close_gripper, after_open_seconds))
    for label, command, seconds in stages:
        require_healthy(robot.get_hardware_status())
        if robot.get_learning_mode():
            raise ValueError('Learning Mode changed. No further command sent.')
        print(f'Gripper test stage: {label}',flush=True)
        command(speed=DEFAULT_GRIPPER_SPEED,max_torque_percentage=30,hold_torque_percentage=10)
        observation = f'for {seconds}s after' if seconds else 'immediately after'
        print(f'Checking hardware {observation} {label}...', flush=True)
        deadline = time.monotonic() + seconds
        while True:
            require_healthy(robot.get_hardware_status())
            if robot.get_learning_mode():
                raise ValueError('Learning Mode changed during observation. Test stopped.')
            if time.monotonic() >= deadline:break
            time.sleep(.5)
        print(f'PASS: {label}',flush=True)
    result = 'EMPTY RECLOSE PASSED' if reclose_after_open else 'EMPTY CLOSE-OPEN PASSED'
    print(f'{result}. No errors during observation.')
    print('This does not yet verify release with a die or a transfer trajectory.')
    return True


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--close-open',action='store_true',help='Explicit empty closing and reopening test, with confirmation.')
    parser.add_argument('--partial-open-90', action='store_true',
                        help='Use 90%% of configured Gripper 1 travel for the empty close/open test.')
    parser.add_argument('--reclose-after-open', action='store_true',
                        help='After a full empty opening, close again immediately if the hardware is healthy.')
    args=parser.parse_args()
    if args.reclose_after_open and (not args.close_open or args.partial_open_90):
        parser.error('--reclose-after-open requires --close-open without --partial-open-90.')
    if args.partial_open_90 and not args.close_open:
        parser.error('--partial-open-90 requires --close-open.')
    robot=None
    try:
        robot=NiryoRobot(ROBOT_IP)
        if args.close_open:
            test_empty_close_open(robot, after_open_seconds=60, partial_open_90=args.partial_open_90,
                                  reclose_after_open=args.reclose_after_open)
        else:
            test_empty_open(robot)
    except Exception as error:
        print(f'Test stopped: {type(error).__name__}: {error}')
        print('No further actuator command, retry, recovery movement or reset.')
    finally:
        if robot is not None:robot.close_connection()


if __name__=='__main__':main()
