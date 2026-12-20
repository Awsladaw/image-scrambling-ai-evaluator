# 为本项目建立独立 CUDA 环境，不替换原有 .venv 或系统 PyTorch。
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    $taskBasePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $taskBasePython) {
        & $taskBasePython -m venv .venv-gpu
    } else {
        py -3.12 -m venv .venv-gpu
    }
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python environment.' }
}
& $taskPython -m pip install 'torch==2.11.0' 'torchvision==0.26.0' --index-url https://download.pytorch.org/whl/cu128 --timeout 120
if ($LASTEXITCODE -ne 0) { throw 'Failed to install CUDA PyTorch.' }
& $taskPython -m pip install -r requirements.txt --timeout 120
if ($LASTEXITCODE -ne 0) { throw 'Failed to install project dependencies.' }
& $taskPython -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__); print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA verification failed. Check the NVIDIA driver.' }
Write-Host 'Ready. Start the project with start_gpu.cmd'
