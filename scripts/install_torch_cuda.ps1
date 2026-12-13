# PyTorch + CUDA 12.4 для rust_train_studio (RTX 3050 и новее)
# Запуск: правый клик → «Выполнить с PowerShell» или из терминала:
#   cd C:\Users\Андрей\PycharmProjects\kursach
#   .\scripts\install_torch_cuda.ps1
#
# Перед установкой закройте rust_train_studio.py и PyCharm Run — иначе файлы torch заняты.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$pip = Join-Path $root ".venv\Scripts\pip.exe"
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $pip)) {
    Write-Host "Нет .venv — создайте: py -3.10 -m venv .venv"
    exit 1
}

Write-Host "Удаляю хвосты битых установок (~orch)..."
Get-ChildItem (Join-Path $root ".venv\Lib\site-packages") -Directory |
    Where-Object { $_.Name -match '^~orch' } |
    ForEach-Object { Remove-Item -Recurse -Force $_.FullName -ErrorAction SilentlyContinue }

Write-Host "Удаляю torch/torchvision..."
& $pip uninstall -y torch torchvision 2>$null
Remove-Item -Recurse -Force (Join-Path $root ".venv\Lib\site-packages\torch*") -ErrorAction SilentlyContinue

Write-Host "Скачивание torch+cu124 (~2.5 GB), подождите..."
$env:PIP_DEFAULT_TIMEOUT = "1200"
& $pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 `
    --index-url https://download.pytorch.org/whl/cu124 `
    --no-cache-dir

Write-Host "Проверка:"
& $python -c "import torch; print(torch.__version__, 'cuda=', torch.cuda.is_available());
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"