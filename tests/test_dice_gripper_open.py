import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from pyniryo import ToolID

path=Path(__file__).resolve().parents[1]/'diagnostics'/'check_gripper_open.py'
spec=importlib.util.spec_from_file_location('gripper_open_diagnostic',path)
diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)


class EmptyOpenTests(unittest.TestCase):
    def robot(self):
        robot=Mock();robot.get_current_tool_id.return_value=ToolID.GRIPPER_1
        robot.get_learning_mode.return_value=False
        robot.get_hardware_status.return_value=self.status()
        return robot

    def status(self,code=0):
        return SimpleNamespace(motor_names=['Tool'],hardware_errors=[code],connection_up=True,
                               calibration_needed=False,calibration_in_progress=False)

    def assert_no_recovery_or_arm(self,r):
        r.move_linear_pose.assert_not_called();r.move_pose.assert_not_called()
        r.close_gripper.assert_not_called();r.tool_reboot.assert_not_called()
        r.calibrate_auto.assert_not_called();r.set_arm_max_velocity.assert_not_called()

    def test_confirm_opens_once_only(self):
        r=self.robot()
        self.assertTrue(diag.test_empty_open(r,lambda _:'TEST EMPTY OPEN',watch_seconds=0))
        r.open_gripper.assert_called_once_with(speed=300,max_torque_percentage=30,hold_torque_percentage=10)
        self.assert_no_recovery_or_arm(r)

    def test_cancel_does_not_open(self):
        r=self.robot();self.assertFalse(diag.test_empty_open(r,lambda _:'cancel',watch_seconds=0))
        r.open_gripper.assert_not_called();self.assert_no_recovery_or_arm(r)

    def test_delayed_error_stops_without_another_command(self):
        r=self.robot();r.get_hardware_status.side_effect=[self.status(),self.status(),self.status(1)]
        with self.assertRaisesRegex(ValueError,'Hardware not ready'):
            diag.test_empty_open(r,lambda _:'TEST EMPTY OPEN',watch_seconds=0)
        self.assertEqual(r.open_gripper.call_count,1);self.assert_no_recovery_or_arm(r)

    def test_fault_before_open_blocks_actuator(self):
        r=self.robot();r.get_hardware_status.return_value=self.status(1)
        with self.assertRaises(ValueError):diag.test_empty_open(r,lambda _:'TEST EMPTY OPEN',watch_seconds=0)
        r.open_gripper.assert_not_called();self.assert_no_recovery_or_arm(r)


class EmptyCloseOpenTests(unittest.TestCase):
    robot=EmptyOpenTests.robot
    status=EmptyOpenTests.status

    def no_arm_or_reset(self,r):
        r.move_linear_pose.assert_not_called();r.move_pose.assert_not_called()
        r.tool_reboot.assert_not_called();r.calibrate_auto.assert_not_called()
        r.set_arm_max_velocity.assert_not_called()

    def test_only_one_close_then_one_open(self):
        r=self.robot();events=[]
        r.close_gripper.side_effect=lambda **kw:events.append('close')
        r.open_gripper.side_effect=lambda **kw:events.append('open')
        self.assertTrue(diag.test_empty_close_open(r,lambda _:'TEST EMPTY CLOSE OPEN',watch_seconds=0))
        self.assertEqual(events,['close','open'])
        r.close_gripper.assert_called_once_with(speed=300,max_torque_percentage=30,hold_torque_percentage=10)
        r.open_gripper.assert_called_once_with(speed=300,max_torque_percentage=30,hold_torque_percentage=10)
        self.no_arm_or_reset(r)

    def test_partial_open_diagnostic_uses_requested_speed_for_both_commands(self):
        robot = self.robot()
        open_partially = Mock()
        with patch.object(diag.dice_gripper, 'prepare_partial_open', return_value=open_partially) as prepare:
            self.assertTrue(diag.test_empty_close_open(
                robot, lambda _: 'TEST EMPTY OPEN 80', watch_seconds=0, partial_open_percent=80, speed=150,
            ))
        prepare.assert_called_once_with(robot, 80, speed=150, ip_address=diag.ROBOT_IP)
        options = dict(speed=150, max_torque_percentage=30, hold_torque_percentage=10)
        robot.close_gripper.assert_called_once_with(**options)
        open_partially.assert_called_once_with(**options)
        self.no_arm_or_reset(robot)

    def test_error_after_close_prevents_open(self):
        r=self.robot();r.get_hardware_status.side_effect=[self.status(),self.status(),self.status(1)]
        with self.assertRaises(ValueError):
            diag.test_empty_close_open(r,lambda _:'TEST EMPTY CLOSE OPEN',watch_seconds=0)
        r.close_gripper.assert_called_once();r.open_gripper.assert_not_called()
        self.no_arm_or_reset(r)

    def test_cancel_or_preexisting_fault_sends_no_command(self):
        r=self.robot()
        self.assertFalse(diag.test_empty_close_open(r,lambda _:'cancel',watch_seconds=0))
        r.get_hardware_status.return_value=self.status(1)
        with self.assertRaises(ValueError):
            diag.test_empty_close_open(r,lambda _:'TEST EMPTY CLOSE OPEN',watch_seconds=0)
        r.open_gripper.assert_not_called();r.close_gripper.assert_not_called()
        self.no_arm_or_reset(r)

    def test_command_error_is_never_retried(self):
        r=self.robot();r.close_gripper.side_effect=RuntimeError('motor error')
        with self.assertRaises(RuntimeError):
            diag.test_empty_close_open(r,lambda _:'TEST EMPTY CLOSE OPEN',watch_seconds=0)
        r.close_gripper.assert_called_once();r.open_gripper.assert_not_called()
        self.no_arm_or_reset(r)


    def test_detects_fault_more_than_fifteen_seconds_after_opening(self):
        robot = self.robot()
        elapsed = 0.0

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds

        robot.get_hardware_status.side_effect = lambda: self.status(
            int(robot.open_gripper.called and elapsed >= 16),
        )
        with patch.object(diag.time, 'monotonic', side_effect=lambda: elapsed), patch.object(diag.time, 'sleep', side_effect=sleep):
            with self.assertRaisesRegex(ValueError, 'Hardware not ready'):
                diag.test_empty_close_open(
                    robot, lambda _: 'TEST EMPTY CLOSE OPEN', watch_seconds=0, after_open_seconds=60,
                )
        self.assertEqual(elapsed, 16)
        robot.close_gripper.assert_called_once()
        robot.open_gripper.assert_called_once()
        self.no_arm_or_reset(robot)


    def partial_robot(self):
        robot = self.robot()
        status = robot.get_hardware_status.return_value
        status.hardware_version = 'ned'
        status.motor_types = ['xl320']
        config = [{'id': 11, 'type': 'gripper', 'specs': {
            'close_position': 220, 'open_position': 600,
            'open_hold_torque': 128, 'open_max_torque': 1023,
            'close_hold_torque': 128, 'close_max_torque': 1023,
            'limit_open_speed': {'min': 1, 'max': 1023},
            'limit_close_speed': {'min': 1, 'max': 1023},
        }}]
        return robot, {'value': json.dumps(config)}

    def test_reduced_close_scales_both_limits_and_verifies_hold_register(self):
        robot, config = self.partial_robot()
        responses = [config, {'state': 17}, {'status': 1, 'value': 64}]
        with patch.object(diag.dice_gripper, 'ros_service', side_effect=responses) as call:
            close = diag.dice_gripper.prepare_reduced_close(robot, 50, speed=300, ip_address=diag.ROBOT_IP)
            close(speed=300)
        self.assertEqual(call.call_count, 3)
        self.assertEqual(call.call_args_list[1].args, (diag.ROBOT_IP, '/niryo_robot/tools/close_gripper', {
            'id': 11, 'position': 220, 'speed': 300, 'hold_torque': 64, 'max_torque': 512,
        }))
        self.assertEqual(call.call_args_list[2].args, (diag.ROBOT_IP, '/niryo_robot/ttl_driver/read_custom_value', {
            'id': 11, 'reg_address': 35, 'byte_number': 2,
        }))
        robot.close_gripper.assert_not_called()
        self.no_arm_or_reset(robot)

    def test_reduced_close_rejects_an_unreadable_hold_limit_without_retry(self):
        robot, config = self.partial_robot()
        responses = [config, {'state': 17}, {'status': -119, 'value': 0}]
        with patch.object(diag.dice_gripper, 'ros_service', side_effect=responses) as call:
            close = diag.dice_gripper.prepare_reduced_close(robot, 50, speed=300, ip_address=diag.ROBOT_IP)
            with self.assertRaisesRegex(ValueError, 'Cannot verify actual Gripper 1 holding torque limit'):
                close(speed=300)
        self.assertEqual(call.call_count, 3)
        robot.close_gripper.assert_not_called()
        self.no_arm_or_reset(robot)

    def test_empty_cycle_combines_the_reduced_close_and_partial_open(self):
        robot, config = self.partial_robot()
        responses = [
            config, config,
            {'state': 17}, {'status': 1, 'value': 64},
            {'state': 16}, {'status': 1, 'value': 503},
        ]
        with patch.object(diag.dice_gripper, 'ros_service', side_effect=responses) as call:
            self.assertTrue(diag.test_empty_close_open(
                robot, lambda _: 'TEST EMPTY OPEN 75', watch_seconds=0,
                partial_open_percent=75, gripper_close_torque_percent=50,
            ))
        self.assertEqual(call.call_args_list[2].args, (diag.ROBOT_IP, '/niryo_robot/tools/close_gripper', {
            'id': 11, 'position': 220, 'speed': 300, 'hold_torque': 64, 'max_torque': 512,
        }))
        self.assertEqual(call.call_args_list[4].args[1], '/niryo_robot/tools/open_gripper')
        self.assertEqual(call.call_args_list[4].args[2]['position'], 505)
        robot.close_gripper.assert_not_called()
        robot.open_gripper.assert_not_called()
        self.no_arm_or_reset(robot)

    def test_partial_open_commands_one_configured_position_and_checks_feedback(self):
        for percent, position in ((90, 562), (75, 505)):
            with self.subTest(percent=percent):
                robot, config = self.partial_robot()
                with patch.object(diag.dice_gripper, 'ros_service', side_effect=[config, {'state': 16}, {'status': 1, 'value': position}]) as call:
                    self.assertTrue(diag.test_empty_close_open(
                        robot, lambda _: f'TEST EMPTY OPEN {percent}', watch_seconds=0,
                        partial_open_percent=percent,
                    ))
                self.assertEqual(call.call_count, 3)
                self.assertEqual(call.call_args_list[1].args, (diag.ROBOT_IP, '/niryo_robot/tools/open_gripper', {
                    'id': 11, 'position': position, 'speed': 300, 'hold_torque': 128, 'max_torque': 1023,
                }))
                self.assertEqual(call.call_args_list[2].args, (diag.ROBOT_IP, '/niryo_robot/ttl_driver/read_custom_value', {
                    'id': 11, 'reg_address': 37, 'byte_number': 2,
                }))
                robot.close_gripper.assert_called_once()
                robot.open_gripper.assert_not_called()
                self.no_arm_or_reset(robot)

    def test_partial_open_waits_for_position_without_opening_again(self):
        robot, config = self.partial_robot()
        responses = [config, {'state': 16}, {'status': 1, 'value': 473}, {'status': 1, 'value': 503}]
        with patch.object(diag.dice_gripper, 'ros_service', side_effect=responses) as call:
            self.assertTrue(diag.test_empty_close_open(
                robot, lambda _: 'TEST EMPTY OPEN 75', watch_seconds=0, partial_open_percent=75,
            ))
        self.assertEqual(call.call_count, 4)
        self.assertEqual(call.call_args_list[-1], call.call_args_list[-2])
        robot.open_gripper.assert_not_called()
        self.no_arm_or_reset(robot)

    def test_partial_open_rejects_missing_position_without_retry(self):
        robot, config = self.partial_robot()
        with patch.object(diag.dice_gripper, 'ros_service',
                          side_effect=[config, {'state': 16}, {'status': -119, 'value': 0}]) as call:
            with self.assertRaisesRegex(ValueError, 'Cannot verify actual Gripper 1 position'):
                diag.test_empty_close_open(
                    robot, lambda _: 'TEST EMPTY OPEN 75', watch_seconds=0, partial_open_percent=75,
                )
        self.assertEqual(call.call_count, 3)
        self.no_arm_or_reset(robot)

    def test_partial_open_times_out_at_473_without_opening_again(self):
        robot, config = self.partial_robot()
        elapsed = 0.0

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds

        def service(ip, name, arguments):
            if name == '/rosapi/get_param':
                return config
            if name == '/niryo_robot/tools/open_gripper':
                return {'state': 16}
            return {'status': 1, 'value': 473}

        with patch.object(diag.time, 'monotonic', side_effect=lambda: elapsed), \
             patch.object(diag.time, 'sleep', side_effect=sleep), \
             patch.object(diag.dice_gripper, 'ros_service', side_effect=service) as call:
            with self.assertRaisesRegex(ValueError, 'did not reach 505 counts.*Last position: 473'):
                diag.test_empty_close_open(
                    robot, lambda _: 'TEST EMPTY OPEN 75', watch_seconds=0, partial_open_percent=75,
                )
        openings = [request for request in call.call_args_list
                    if request.args[1] == '/niryo_robot/tools/open_gripper']
        self.assertEqual(len(openings), 1)
        self.assertEqual(elapsed, 2.0)
        robot.open_gripper.assert_not_called()
        self.no_arm_or_reset(robot)

    def test_partial_open_does_not_run_on_wrong_tool_or_after_close_fault(self):
        robot, config = self.partial_robot()
        robot.get_current_tool_id.return_value = ToolID.GRIPPER_2
        with patch.object(diag.dice_gripper, 'ros_service') as call:
            with self.assertRaisesRegex(ValueError, 'Gripper 1'):
                diag.test_empty_close_open(robot, partial_open_percent=90)
            call.assert_not_called()
        robot.close_gripper.assert_not_called()
        robot.get_current_tool_id.return_value = ToolID.GRIPPER_1
        robot.close_gripper.side_effect = lambda **_: setattr(
            robot.get_hardware_status.return_value, 'hardware_errors', [1],
        )
        with patch.object(diag.dice_gripper, 'ros_service', return_value=config) as call:
            with self.assertRaisesRegex(ValueError, 'Hardware not ready'):
                diag.test_empty_close_open(
                    robot, lambda _: 'TEST EMPTY OPEN 90', watch_seconds=0, partial_open_percent=90,
                )
            call.assert_called_once_with(diag.ROBOT_IP, '/rosapi/get_param', {'name': '/niryo_robot_tools_commander/tool_list'})
        robot.open_gripper.assert_not_called()
        self.no_arm_or_reset(robot)


    def test_reclose_runs_once_without_an_open_dwell(self):
        robot = self.robot()
        elapsed = 0.0
        commands = []
        robot.open_gripper.side_effect = lambda **_: commands.append(('open', elapsed))
        robot.close_gripper.side_effect = lambda **_: commands.append(('close', elapsed))

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds

        with patch.object(diag.time, 'monotonic', side_effect=lambda: elapsed), patch.object(diag.time, 'sleep', side_effect=sleep):
            self.assertTrue(diag.test_empty_close_open(
                robot, lambda _: 'TEST EMPTY RECLOSE', watch_seconds=15, after_open_seconds=60,
                reclose_after_open=True,
            ))
        self.assertEqual(commands, [('close', 0), ('open', 15), ('close', 15)])
        self.assertEqual(elapsed, 75)
        self.no_arm_or_reset(robot)

    def test_open_fault_blocks_reclose(self):
        robot = self.robot()
        robot.get_hardware_status.side_effect = lambda: self.status(int(robot.open_gripper.called))
        with self.assertRaisesRegex(ValueError, 'Hardware not ready'):
            diag.test_empty_close_open(
                robot, lambda _: 'TEST EMPTY RECLOSE', watch_seconds=0, reclose_after_open=True,
            )
        robot.open_gripper.assert_called_once()
        robot.close_gripper.assert_called_once()
        self.no_arm_or_reset(robot)
