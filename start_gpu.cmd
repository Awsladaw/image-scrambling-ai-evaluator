@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-gpu\Scripts\python.exe" (
  echo GPU environment is missing. Run: powershell -ExecutionPolicy Bypass -File setup_gpu.ps1
  pause
  exit /b 1
)
".venv-gpu\Scripts\python.exe" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable; run setup_gpu.ps1 and check NVIDIA driver'; print('GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 (
  pause
  exit /b 1
)
set SCRAMBLE_DEVICE=auto
set "MPLCONFIGDIR=%~dp0tmp\matplotlib"
".venv-gpu\Scripts\python.exe" run_web.py
if errorlevel 1 pause
