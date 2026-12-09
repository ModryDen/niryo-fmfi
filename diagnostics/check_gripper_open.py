"""Confirmed empty-gripper diagnostics without arm commands or resets."""
from pathlib import Path
import sys
import time

from pyniryo import NiryoRobot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'vision'))
import dice_gripper
from dice_gripper import require_healthy

ROBOT_IP='169.254.200.200'
DEFAULT_GRIPPER_SPEED = 300


def test_empty_open(robot, confirm=input, watch_seconds=15, *, speed=DEFAULT_GRIPPER_SPEED):
    if not robot.get_current_tool_id().name.startswith('GRIPPER_'):
        raise ValueError('A gripper must be selected in Studio.')
    require_healthy(robot.get_hardware_status())
    if robot.get_learning_mode():
        raise ValueError('Disable Learning Mode and release manual controls first.')
    print(f'ONE EMPTY OPEN TEST: opens once at speed {speed}, then reads status for {watch_seconds} seconds.')
    print('No arm commands, closing, calibration or reset. Gripper must be EMPTY, free of contact.')
    print('Keep hands away from fingers; stop manual controls before confirming.')
    if confirm('Type TEST EMPTY OPEN, anything else cancels: ').strip() != 'TEST EMPTY OPEN':
        print('Cancelled. No actuator command sent.')
        return False
    require_healthy(robot.get_hardware_status())
    if robot.get_learning_mode():
        raise ValueError('Learning Mode changed. No actuator command sent.')
    # Speed is the supported control for Ned1; torque percentages are Ned2-only.
    robot.open_gripper(speed=speed, max_torque_percentage=30, hold_torque_percentage=10)
    deadline=time.monotonic()+watch_seconds
    while True:
        status=robot.get_hardware_status()
        require_healthy(status)
        if time.monotonic() >= deadline:
            print('EMPTY OPEN PASSED: no hardware errors during the observation window.')
            print('This does not yet test gripping or release with an object.')
            return True
        time.sleep(.5)


def test_empty_close_open(robot, confirm=input, watch_seconds=15, after_open_seconds=None,
                          partial_open_percent=None, reclose_after_open=False, gripper_close_torque_percent=None,
                          *, speed=DEFAULT_GRIPPER_SPEED):
    if partial_open_percent is not None and reclose_after_open:
        raise ValueError('Test partial opening and immediate reclose separately.')
    if after_open_seconds is None:
        after_open_seconds = watch_seconds
    if not robot.get_current_tool_id().name.startswith('GRIPPER_'):
        raise ValueError('A gripper must be selected in Studio.')
    require_healthy(robot.get_hardware_status())
    if robot.get_learning_mode():
        raise ValueError('Disable Learning Mode and release manual controls first.')
    close_command = robot.close_gripper
    open_command = robot.open_gripper
    if gripper_close_torque_percent is not None:
        close_command = dice_gripper.prepare_reduced_close(
            robot, gripper_close_torque_percent, speed=speed, ip_address=ROBOT_IP,
        )
    if partial_open_percent is not None:
        open_command = dice_gripper.prepare_partial_open(
            robot, partial_open_percent, speed=speed, ip_address=ROBOT_IP,
        )
    print(f'Speed {speed}. No arm commands, reset or retries. Gripper must be EMPTY, free of contact.')
    if reclose_after_open:
        print('EMPTY RECLOSE TEST: close, observe, open, check hardware, then close again if healthy.')
        print(f'Checking for {watch_seconds}s after first close and {after_open_seconds}s after final close.')
        confirmation = 'TEST EMPTY RECLOSE'
    else:
        print('EMPTY CLOSE-OPEN TEST: closes ONCE, observes, then opens ONCE and observes.')
        print(f'Observing for {watch_seconds}s after closing and {after_open_seconds}s after opening.')
        confirmation = 'TEST EMPTY CLOSE OPEN' if partial_open_percent is None else f'TEST EMPTY OPEN {partial_open_percent}'
    print('Keep hands away from fingers.')
    if confirm(f'Type {confirmation}, anything else cancels: ').strip() != confirmation:
        print('Cancelled. No actuator command sent.')
        return False
    stages = [
        ('close empty gripper', close_command, watch_seconds),
        (f'reopen empty gripper to {partial_open_percent}%' if partial_open_percent is not None else 'reopen empty gripper',
         open_command, 0 if reclose_after_open else after_open_seconds),
    ]
    if reclose_after_open:
        stages.append(('close again after opening', close_command, after_open_seconds))
    for label, command, seconds in stages:
        require_healthy(robot.get_hardware_status())
        if robot.get_learning_mode():
            raise ValueError('Learning Mode changed. No further command sent.')
        print(f'Gripper test stage: {label}',flush=True)
        command(speed=speed, max_torque_percentage=30, hold_torque_percentage=10)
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
    parser.add_argument('--gripper-speed', type=int, default=DEFAULT_GRIPPER_SPEED,
                        help='Gripper speed from 1 to 1023 (default: %(default)s).')
    partial = parser.add_mutually_exclusive_group()
    partial.add_argument('--partial-open-90', dest='partial_open_percent', action='store_const', const=90,
                         help='Use 90%% of configured Gripper 1 travel.')
    partial.add_argument('--partial-open-percent', type=int,
                         help='Use the specified percentage (1 to 99) of configured Gripper 1 travel.')
    parser.add_argument('--reclose-after-open', action='store_true',
                        help='After a full empty opening, close again immediately if the hardware is healthy.')
    parser.add_argument('--gripper-close-torque-percent', type=int,
                        help='Use 1 to 99 percent of configured Gripper 1 closing and holding torque limits.')
    args=parser.parse_args()
    if not 1 <= args.gripper_speed <= 1023:
        parser.error('--gripper-speed must be between 1 and 1023.')
    if args.reclose_after_open and (not args.close_open or args.partial_open_percent is not None):
        parser.error('--reclose-after-open requires --close-open without partial opening.')
    if args.partial_open_percent is not None and (not args.close_open or not 1 <= args.partial_open_percent <= 99):
        parser.error('Partial opening requires --close-open and a value between 1 and 99.')
    if args.gripper_close_torque_percent is not None and (
        not args.close_open or not 1 <= args.gripper_close_torque_percent <= 99
    ):
        parser.error('--gripper-close-torque-percent requires --close-open and a value between 1 and 99.')
    robot=None
    try:
        robot=NiryoRobot(ROBOT_IP)
        if args.close_open:
            test_empty_close_open(robot, after_open_seconds=60, partial_open_percent=args.partial_open_percent,
                                  reclose_after_open=args.reclose_after_open,
                                  gripper_close_torque_percent=args.gripper_close_torque_percent, speed=args.gripper_speed)
        else:
            test_empty_open(robot, speed=args.gripper_speed)
    except Exception as error:
        print(f'Test stopped: {type(error).__name__}: {error}')
        print('No further actuator command, retry, recovery movement or reset.')
    finally:
        if robot is not None:robot.close_connection()


if __name__=='__main__':main()
