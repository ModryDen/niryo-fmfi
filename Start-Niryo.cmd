@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Project Python was not found at .venv\Scripts\python.exe.
    popd
    pause
    exit /b 1
)

".venv\Scripts\python.exe" ".\experiments\vision\dice_object_detection-rectified.py" ^
    --enable-motion --refresh-area-view --click-to-pick --board-area --auto-yaw ^
    --pick-speed 50 --gripper-open-percent 80 --gripper-close-torque-percent 50 ^
    --drop-raise-mm 35 --recover-tool-overload
set "niryo_launch_exit_code=%errorlevel%"

popd
pause
exit /b %niryo_launch_exit_code%
