import contextlib
import io
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import test_dice_area_pick as area
from test_dice_pick_place import pickup
with patch.object(sys, 'path', [str(area.detector.Path(__file__).resolve().parents[1] / 'experiments' / 'vision'), *sys.path]):
    import dice_grip_orientation as yaw


def box(angle):
    return cv2.boxPoints(((240,190),(24,24),float(angle)))


class OrientationTests(unittest.TestCase):
    def setUp(self):
        self.cal = pickup.PickCalibration(area.area_data())
        self.workspace = area.detector.detect_workspace(area.workspace_frame())
        self.cal.auto_yaw = True
        self.cal.yaw_reference = yaw.make_reference(self.cal,box(0),self.workspace,self.cal.pickup_reference)

    def test_world_rotation_preserves_xyz_and_tilt(self):
        pose = pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(30))
        np.testing.assert_allclose(pose[:3],[.22,-.105,.2],atol=1e-6)
        np.testing.assert_allclose(pose[3:5],self.cal.pickup_reference[3:5])
        self.assertAlmostEqual(pose[5],np.deg2rad(30),places=5)

    def test_square_symmetry_avoids_ninety_degree_wrist_jumps(self):
        for angle in [0,90,180,270]:
            pose = pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(angle))
            self.assertAlmostEqual(pose[5],0,places=5)
        pose = pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(80))
        self.assertAlmostEqual(pose[5],np.deg2rad(-10),places=5)

    def test_camera_angles_are_mapped_into_robot_axes(self):
        self.cal.matrix[:2,:2] = [[0,.0005],[-.0005,0]]
        self.cal.yaw_reference = yaw.make_reference(self.cal,box(0),self.workspace,self.cal.pickup_reference)
        pose = pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(20))
        self.assertAlmostEqual(pose[5],np.deg2rad(20),places=5)

    def test_reference_accounts_for_actual_reference_tool_rotation(self):
        actual = self.cal.pickup_reference.copy();actual[5]=.2
        self.cal.yaw_reference = yaw.make_reference(self.cal,box(0),self.workspace,actual)
        pose = pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(10))
        self.assertAlmostEqual(pose[5],np.deg2rad(10)+.2,places=5)

    def test_missing_or_incompatible_reference_blocks_rotation(self):
        self.cal.yaw_reference = None
        with self.assertRaises(ValueError):
            pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(0))
        self.cal.yaw_reference = yaw.make_reference(self.cal,box(0),self.workspace,self.cal.pickup_reference)
        self.cal.matrix[0,2]+=.01
        with self.assertRaises(ValueError):
            pickup.resolve_pick_target(self.cal,(240,190),(640,480),self.workspace,box=box(0))


class LowerPreviewTests(unittest.TestCase):
    def setUp(self):
        area.AreaMotionTests.setUp(self)

    def move(self,pose):
        self.pose=np.asarray(pose)

    def test_lowering_is_vertical_and_gripper_is_never_actuated(self):
        with (patch('builtins.input',side_effect=['PREVIEW','RETURN']),contextlib.redirect_stdout(io.StringIO())):
            self.assertTrue(pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                                workspace=self.workspace,clearance_mm=80))
        moves=[c.args[0]for c in self.robot.move_linear_pose.call_args_list]
        self.assertEqual(len(moves),4)
        np.testing.assert_allclose(moves[0][:2],moves[1][:2])
        self.assertAlmostEqual(moves[1][2],.28)
        self.assertAlmostEqual(moves[2][2],.4)
        np.testing.assert_allclose(moves[-1],self.mapping.overview)
        self.robot.open_gripper.assert_not_called()
        self.robot.close_gripper.assert_not_called()

    def test_thirty_mm_preview_clearance_is_above_grip_pose_without_gripper_actuation(self):
        with (patch('builtins.input',side_effect=['PREVIEW','RETURN']),contextlib.redirect_stdout(io.StringIO())):
            self.assertTrue(pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                                workspace=self.workspace,clearance_mm=30))
        moves=[c.args[0] for c in self.robot.move_linear_pose.call_args_list]
        self.assertAlmostEqual(moves[1][2],.23)
        self.robot.open_gripper.assert_not_called()
        self.robot.close_gripper.assert_not_called()

    def test_fifty_percent_upper_approach_uses_twenty_for_lower_rise_return(self):
        speed = [None]
        movement_speeds = []
        self.robot.set_arm_max_velocity.side_effect = lambda value: speed.__setitem__(0,value)
        def move(pose):
            movement_speeds.append(speed[0])
            self.move(pose)
        self.robot.move_linear_pose.side_effect = move
        with (patch('builtins.input',side_effect=['PREVIEW','RETURN']),contextlib.redirect_stdout(io.StringIO())):
            self.assertTrue(pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                                workspace=self.workspace,clearance_mm=30,speed_percent=50))
        self.assertEqual(movement_speeds,[50,20,20,20])
        self.assertEqual(speed[0],10)
        self.robot.close_gripper.assert_not_called()

    def test_invalid_preview_speed_never_actuates(self):
        for speed in (0,51,100,float('nan'),True):
            with self.assertRaises(ValueError):
                pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                    workspace=self.workspace,speed_percent=speed)
        self.robot.set_arm_max_velocity.assert_not_called()
        self.robot.move_linear_pose.assert_not_called()

    def test_cancel_at_low_pose_does_not_make_recovery_move(self):
        with (patch('builtins.input',side_effect=['PREVIEW','STOP']),contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError,'inspection height'):
                pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                     workspace=self.workspace,clearance_mm=80)
        self.assertEqual(self.robot.move_linear_pose.call_count,2)
        self.robot.close_gripper.assert_not_called()

    def test_too_low_or_above_overview_clearance_is_rejected_before_actuation(self):
        for clearance in [0,20,float('nan'),300]:
            with self.assertRaises(ValueError):
                pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                     workspace=self.workspace,clearance_mm=clearance)
        self.robot.move_linear_pose.assert_not_called()


class LiveAlignmentTests(unittest.TestCase):
    setUp = LowerPreviewTests.setUp
    move = LowerPreviewTests.move

    def test_selectable_steps_preserve_height_without_total_ten_mm_limit(self):
        origin = np.array([.2,.0,.16,-.15,1.5,.3])
        for step in (1,2,5):
            target = pickup.alignment_step(origin,origin,0,1,step_mm=step)
            self.assertAlmostEqual(target[0],.2+step/1000)
            np.testing.assert_array_equal(target[1:],origin[1:])
        target=origin.copy()
        for _ in range(4):
            target=pickup.alignment_step(origin,target,1,1)
        self.assertAlmostEqual(target[1],.020)
        for axis,step in ((2,5),(0,0),(0,10),(0,float('nan')),(0,True)):
            with self.assertRaises(ValueError):
                pickup.alignment_step(origin,origin,axis,1,step_mm=step)

    def test_corrected_inspection_rises_vertically_without_gripping(self):
        def inspect(pose):
            corrected=pose.copy();corrected[0]+=.015;corrected[1]-=.001
            self.move(corrected)
            self.robot.set_arm_max_velocity(10)
            return corrected
        with patch('builtins.input',return_value='PREVIEW'),contextlib.redirect_stdout(io.StringIO()):
            pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                workspace=self.workspace,clearance_mm=30,inspection_callback=inspect)
        moves=[c.args[0] for c in self.robot.move_linear_pose.call_args_list]
        np.testing.assert_allclose(moves[2][:2],np.asarray(moves[1][:2])+[.015,-.001])
        self.assertAlmostEqual(moves[2][2],.4)
        self.robot.open_gripper.assert_not_called()
        self.robot.close_gripper.assert_not_called()

    def test_inspection_stop_does_not_rise_or_return(self):
        def stop(pose):
            raise ValueError('operator stop')
        with patch('builtins.input',return_value='PREVIEW'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'operator stop'):
                pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                    workspace=self.workspace,clearance_mm=30,inspection_callback=stop)
        self.assertEqual(self.robot.move_linear_pose.call_count,2)

    def test_camera_failure_blocks_live_nudge(self):
        with patch.object(pickup,'require_live_camera',side_effect=ValueError('camera frozen')):
            with self.assertRaisesRegex(ValueError,'camera frozen'):
                pickup.live_inspection(self.robot,np.array([.2,0,.23,0,1.5,0]),None,'test')
        self.robot.move_linear_pose.assert_not_called()
        self.robot.set_arm_max_velocity.assert_not_called()


    def test_alignment_wait_retry_never_resends_movement(self):
        with (patch.object(pickup,'wait_for_pose',side_effect=[ValueError('orientation not settled'),None]) as wait,
              patch('builtins.input',return_value='WAIT'),contextlib.redirect_stdout(io.StringIO())):
            pickup.wait_for_preview_pose(self.robot,self.mapping.overview)
        self.assertEqual(wait.call_count,2)
        self.robot.move_linear_pose.assert_not_called()


    def test_corrected_yaw_is_preserved_during_vertical_rise(self):
        def inspect(pose):
            corrected=pose.copy();corrected[0]+=.003;corrected[5]+=.06
            self.move(corrected)
            return corrected
        with patch('builtins.input',return_value='PREVIEW'),contextlib.redirect_stdout(io.StringIO()):
            pickup.preview_pick(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                workspace=self.workspace,clearance_mm=30,inspection_callback=inspect)
        moves=[c.args[0] for c in self.robot.move_linear_pose.call_args_list]
        self.assertAlmostEqual(moves[2][0],moves[1][0]+.003)
        self.assertAlmostEqual(moves[2][5],moves[1][5]+.06)
        self.assertAlmostEqual(moves[2][2],.4)
        np.testing.assert_allclose(moves[-1],self.mapping.overview)
        self.robot.close_gripper.assert_not_called()


    def test_live_key_waits_for_drifting_feedback_without_resending_move(self):
        with (patch.object(pickup,'require_live_camera'),
              patch.object(pickup,'read_frame',return_value=np.zeros((140,640,3),np.uint8)),
              patch.object(pickup.cv2,'namedWindow'),patch.object(pickup.cv2,'imshow'),
              patch.object(pickup.cv2,'destroyWindow'),
              patch.object(pickup.cv2,'getWindowProperty',return_value=1),
              patch.object(pickup.cv2,'waitKey',side_effect=[ord('s'),ord('q')]),
              patch.object(pickup,'wait_for_pose',side_effect=[None,ValueError('yaw drift'),None,None]) as wait,
              patch('builtins.input',return_value='WAIT'),contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError,'stopped in place'):
                pickup.live_inspection(self.robot,self.pose.copy(),None,'robot')
        self.assertEqual(wait.call_count,4)
        self.assertEqual(self.robot.move_linear_pose.call_count,1)
        self.robot.open_gripper.assert_not_called()
        self.robot.close_gripper.assert_not_called()

    def test_cancelling_wait_before_live_key_sends_no_movement(self):
        with (patch.object(pickup,'require_live_camera'),
              patch.object(pickup,'read_frame',return_value=np.zeros((140,640,3),np.uint8)),
              patch.object(pickup.cv2,'namedWindow'),patch.object(pickup.cv2,'imshow'),
              patch.object(pickup.cv2,'destroyWindow'),
              patch.object(pickup.cv2,'getWindowProperty',return_value=1),
              patch.object(pickup.cv2,'waitKey',return_value=ord('s')),
              patch.object(pickup,'wait_for_pose',side_effect=[None,ValueError('yaw drift')]),
              patch('builtins.input',return_value='STOP'),contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError,'yaw drift'):
                pickup.live_inspection(self.robot,self.pose.copy(),None,'robot')
        self.robot.move_linear_pose.assert_not_called()


    def test_plain_live_preview_allows_yaw_without_training_callback(self):
        origin=self.pose.copy()
        with (patch.object(pickup,'require_live_camera'),
              patch.object(pickup,'read_frame',return_value=np.zeros((140,640,3),np.uint8)),
              patch.object(pickup.cv2,'namedWindow'),patch.object(pickup.cv2,'imshow'),
              patch.object(pickup.cv2,'destroyWindow'),
              patch.object(pickup.cv2,'getWindowProperty',return_value=1),
              patch.object(pickup.cv2,'waitKey',side_effect=[ord('j'),ord('q')]),
              patch.object(pickup,'wait_for_pose'),contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError,'stopped in place'):
                pickup.live_inspection(self.robot,origin,None,'robot')
        self.assertEqual(self.robot.move_linear_pose.call_count,1)
        target=self.robot.move_linear_pose.call_args.args[0]
        np.testing.assert_array_equal(target[:5],origin[:5])
        self.assertAlmostEqual(target[5],origin[5]-np.deg2rad(2))
        self.robot.close_gripper.assert_not_called()

    def test_half_degree_yaw_step_and_invalid_steps(self):
        origin=self.pose.copy()
        target=pickup.alignment_turn(origin,origin,1,step_deg=.5)
        self.assertAlmostEqual(target[5]-origin[5],np.deg2rad(.5))
        np.testing.assert_array_equal(target[:5],origin[:5])
        for step in (0,3,float('nan'),True):
            with self.assertRaises(ValueError):pickup.alignment_turn(origin,origin,1,step_deg=step)


    def test_measurement_history_preserves_existing_latest_and_all_new_records(self):
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            path=Path(temp)/'dice_alignment_measurement.json'
            previous=dict(delta_xy_mm=[0,0],delta_yaw_deg=-4.5)
            path.write_text(json.dumps(previous),encoding='utf-8')
            for correction in (1,2):
                pickup.save_alignment_measurement(dict(delta_xy_mm=[correction,0]),path=path)
            history=json.loads(path.with_name('dice_alignment_history.json').read_text())
            self.assertEqual(len(history['measurements']),3)
            self.assertEqual(history['measurements'][0]['report'],previous)
            self.assertEqual(json.loads(path.read_text())['delta_xy_mm'],[2,0])

    def test_bad_history_is_not_overwritten(self):
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'dice_alignment_measurement.json'
            path.write_text('{"keep": true}',encoding='utf-8')
            history=path.with_name('dice_alignment_history.json')
            history.write_text('{"version": 99}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Invalid alignment history'):
                pickup.save_alignment_measurement({},path=path)
            self.assertTrue(json.loads(path.read_text())['keep'])
            self.assertEqual(json.loads(history.read_text())['version'],99)


class AutoYawPickCycleTests(unittest.TestCase):
    setUp=LowerPreviewTests.setUp
    move=LowerPreviewTests.move

    def enable_yaw(self):
        self.mapping.auto_yaw=True
        self.mapping.yaw_reference=yaw.make_reference(self.mapping,box(0),self.workspace,self.mapping.pickup_reference)

    def cycle(self,speed=10,clearance_mm=None,**options):
        with (patch('builtins.input', return_value='PICK'),
              patch.object(pickup, 'GRIPPER_STATUS_WATCH_SECONDS', 0),
              contextlib.redirect_stdout(io.StringIO())):
            return pickup.pick_and_place(self.robot,self.mapping,(242,190),(640,480),self.revalidate,
                                         workspace=self.workspace,box=box(30),speed_percent=speed,
                                         clearance_mm=clearance_mm,**options)

    def test_partial_open_is_used_before_approach_and_at_drop(self):
        opening_poses = []

        def open_partially(**options):
            self.assertEqual(options['speed'], 150)
            opening_poses.append(self.robot.get_pose().to_list())

        with patch.object(pickup, 'prepare_partial_open', return_value=open_partially) as prepare:
            self.assertTrue(self.cycle(gripper_open_percent=75, robot_ip='robot'))
        prepare.assert_called_once_with(self.robot, 75, speed=150, ip_address='robot')
        np.testing.assert_allclose(opening_poses, [self.mapping.overview, self.mapping.drop])
        self.robot.open_gripper.assert_not_called()
        self.robot.close_gripper.assert_called_once()
        np.testing.assert_allclose(self.robot.get_pose().to_list(), self.mapping.overview)

    def test_unverified_reduced_close_stops_before_lift_without_default_close(self):
        close = Mock(side_effect=ValueError('bad hold feedback'))
        partial_open = Mock()
        with patch.object(pickup, 'prepare_reduced_close', return_value=close) as prepare_close, \
             patch.object(pickup, 'prepare_partial_open', return_value=partial_open):
            with self.assertRaisesRegex(ValueError, 'bad hold feedback'):
                self.cycle(gripper_open_percent=75, gripper_close_torque_percent=50, robot_ip='robot')
        prepare_close.assert_called_once_with(self.robot, 50, speed=150, ip_address='robot')
        close.assert_called_once()
        partial_open.assert_called_once()
        self.assertEqual(self.robot.move_linear_pose.call_count, 2)
        self.robot.close_gripper.assert_not_called()

    def test_unverified_partial_open_stops_without_full_open_or_further_arm_moves(self):
        for opening_results, expected_moves in (([ValueError('bad feedback')], 0),
                                                ([None, ValueError('bad feedback')], 5)):
            with self.subTest(expected_moves=expected_moves):
                self.setUp()
                open_partially = Mock(side_effect=opening_results)
                with patch.object(pickup, 'prepare_partial_open', return_value=open_partially):
                    with self.assertRaisesRegex(ValueError, 'bad feedback'):
                        self.cycle(gripper_open_percent=75, robot_ip='robot')
                self.assertEqual(open_partially.call_count, len(opening_results))
                self.assertEqual(self.robot.move_linear_pose.call_count, expected_moves)
                self.robot.open_gripper.assert_not_called()

    def test_one_cycle_rotates_before_descent_retains_yaw_until_lift_and_releases_at_drop(self):
        self.enable_yaw();events=[]
        def move(pose):
            events.append(('move',np.asarray(pose).copy()));self.move(pose)
        self.robot.move_linear_pose.side_effect=move
        self.robot.open_gripper.side_effect=lambda **kw:events.append(('open',None))
        self.robot.close_gripper.side_effect=lambda **kw:events.append(('close',None))
        self.assertTrue(self.cycle())
        self.assertEqual([e[0] for e in events],['open','move','move','close','move','move','move','open','move','move'])
        moves=[e[1] for e in events if e[0]=='move']
        self.assertEqual(len(moves),7)
        for pose in moves[:3]:self.assertAlmostEqual(pose[5],np.deg2rad(30),places=5)
        np.testing.assert_array_equal(moves[0][:2],moves[1][:2])
        np.testing.assert_array_equal(moves[1][:2],moves[2][:2])
        self.assertEqual([p[2] for p in moves[:4]],[.4,.2,.4,.4])
        np.testing.assert_allclose(moves[4],self.mapping.drop)
        np.testing.assert_allclose(moves[-1],self.mapping.overview)
        self.robot.set_arm_max_velocity.assert_called_once_with(10)
        self.revalidate.assert_called_once()

    def test_missing_yaw_reference_blocks_every_actuator(self):
        self.enable_yaw();self.mapping.yaw_reference=None
        with self.assertRaises(ValueError):self.cycle()
        self.robot.set_arm_max_velocity.assert_not_called()
        self.robot.open_gripper.assert_not_called();self.robot.move_linear_pose.assert_not_called()

    def test_failed_rotated_descent_never_closes_gripper_or_recovers(self):
        self.enable_yaw()
        def move(pose):
            if self.robot.move_linear_pose.call_count==2:raise RuntimeError('trajectory aborted')
            self.move(pose)
        self.robot.move_linear_pose.side_effect=move
        with self.assertRaisesRegex(RuntimeError,'trajectory aborted'):self.cycle()
        self.assertEqual(self.robot.move_linear_pose.call_count,2)
        self.robot.open_gripper.assert_called_once();self.robot.close_gripper.assert_not_called()

    def test_changed_scene_after_confirmation_blocks_every_actuator(self):
        self.enable_yaw();self.revalidate.side_effect=ValueError('die moved')
        with self.assertRaises(pickup.PickupPreflightError):self.cycle()
        self.robot.open_gripper.assert_not_called();self.robot.close_gripper.assert_not_called()
        self.robot.move_linear_pose.assert_not_called()

    def test_fast_pick_uses_fifty_above_and_twenty_for_descent_lift_return(self):
        self.enable_yaw();speed=[None];speeds=[]
        self.robot.set_arm_max_velocity.side_effect=lambda n:speed.__setitem__(0,n)
        def move(pose):speeds.append(speed[0]);self.move(pose)
        self.robot.move_linear_pose.side_effect=move
        self.cycle(50)
        self.assertEqual(speeds,[50,20,20,50,20,20,20]);self.assertEqual(speed[0],10)

    def test_invalid_full_pick_speed_never_actuates(self):
        for speed in (0,51,True,float('nan')):
            with self.assertRaises(ValueError):self.cycle(speed)
        self.robot.open_gripper.assert_not_called();self.robot.close_gripper.assert_not_called()
        self.robot.move_linear_pose.assert_not_called();self.robot.set_arm_max_velocity.assert_not_called()

    def test_tool_error_still_blocks_fast_pick(self):
        self.enable_yaw();self.robot.get_hardware_status.return_value.hardware_errors=[1]
        self.robot.get_hardware_status.return_value.motor_names=['Tool']
        with self.assertRaises(pickup.PickupPreflightError):self.cycle(50)
        self.robot.open_gripper.assert_not_called();self.robot.close_gripper.assert_not_called()
        self.robot.move_linear_pose.assert_not_called();self.robot.set_arm_max_velocity.assert_not_called()

    def test_fast_arm_cycle_uses_reduced_gripper_speed(self):
        self.enable_yaw();self.cycle(50)
        self.assertEqual(self.robot.open_gripper.call_count,2)
        self.assertEqual(self.robot.close_gripper.call_count,1)
        for call in self.robot.open_gripper.call_args_list+self.robot.close_gripper.call_args_list:
            self.assertEqual(call.kwargs['speed'], 150)


    def test_motor_fault_during_lift_stops_before_transfer_or_return(self):
        self.enable_yaw()
        original=self.robot.move_linear_pose.side_effect
        def move(pose):
            original(pose)
            if self.robot.move_linear_pose.call_count==3:
                self.robot.get_hardware_status.return_value.motor_names=['Tool']
                self.robot.get_hardware_status.return_value.hardware_errors=[1]
        self.robot.move_linear_pose.side_effect=move
        with self.assertRaisesRegex(ValueError,'hardware errors'):
            self.cycle(50)
        self.assertEqual(self.robot.move_linear_pose.call_count,3)
        self.assertEqual(self.robot.close_gripper.call_count,1)
        self.assertEqual(self.robot.open_gripper.call_count,1)


    def test_pick_uses_preview_waypoints_and_speeds_then_places_and_returns(self):
        self.enable_yaw()
        speeds = []
        current_speed = None

        def set_speed(speed):
            nonlocal current_speed
            current_speed = speed

        def move(pose):
            speeds.append(current_speed)
            self.move(pose)

        self.robot.set_arm_max_velocity.side_effect = set_speed
        self.robot.move_linear_pose.side_effect = move
        with patch('builtins.input', side_effect=['PREVIEW', 'RETURN']), contextlib.redirect_stdout(io.StringIO()):
            pickup.preview_pick(
                self.robot, self.mapping, (242, 190), (640, 480), self.revalidate,
                workspace=self.workspace, box=box(30), speed_percent=50, clearance_mm=30,
            )
        preview = [call.args[0] for call in self.robot.move_linear_pose.call_args_list]
        preview_speeds = speeds.copy()
        self.robot.move_linear_pose.reset_mock()
        speeds.clear()
        self.assertTrue(self.cycle(50, clearance_mm=30))
        picked = [call.args[0] for call in self.robot.move_linear_pose.call_args_list]
        self.assertEqual(len(picked), 9)
        for preview_index, pick_index in enumerate((0, 1, 4, 8)):
            np.testing.assert_array_equal(preview[preview_index], picked[pick_index])
            self.assertEqual(preview_speeds[preview_index], speeds[pick_index])
        np.testing.assert_array_equal(picked[1], picked[3])
        self.assertAlmostEqual(picked[2][2], .2)
        np.testing.assert_allclose(picked[6], self.mapping.drop)
        self.robot.close_gripper.assert_called_once()
        self.assertEqual(self.robot.open_gripper.call_count, 2)


    def test_log_separates_drop_descent_fault_from_release_fault(self):
        for fault_stage in ('descent', 'release'):
            with self.subTest(fault_stage=fault_stage):
                self.setUp()
                self.enable_yaw()
                status = self.robot.get_hardware_status.return_value

                def flag_tool_fault():
                    status.motor_names = ['Tool']
                    status.hardware_errors = [1]

                def move(pose):
                    self.move(pose)
                    if fault_stage == 'descent' and np.allclose(pose, self.mapping.drop):
                        flag_tool_fault()

                def open_gripper(**options):
                    if fault_stage == 'release' and self.robot.open_gripper.call_count == 2:
                        flag_tool_fault()

                self.robot.move_linear_pose.side_effect = move
                self.robot.open_gripper.side_effect = open_gripper
                output = io.StringIO()
                with patch('builtins.input', return_value='PICK'), contextlib.redirect_stdout(output):
                    with self.assertRaisesRegex(ValueError, 'hardware errors'):
                        pickup.pick_and_place(
                            self.robot, self.mapping, (242, 190), (640, 480), self.revalidate,
                            workspace=self.workspace, box=box(30), clearance_mm=30,
                        )
                log = output.getvalue()
                self.assertIn('Pick/place stage: descend to drop', log)
                self.assertNotIn('Pick/place stage: lift after release', log)
                release_logged = 'Pick/place stage: open to release cube' in log
                self.assertEqual(release_logged, fault_stage == 'release')
                self.assertEqual(self.robot.open_gripper.call_count, 2 if release_logged else 1)
