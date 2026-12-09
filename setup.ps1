# Eagle Eye AI v2 - one-command setup and launch (Windows PowerShell).
#
#   .\setup.ps1            install everything, then open the app
#   .\setup.ps1 -NoLaunch  install only
#   .\setup.ps1 -Cpu       skip the CUDA build of PyTorch
#
# Needs Python 3.11+ on PATH. Ollama (https://ollama.com) is optional: without
# it the app runs detectors, rules and search, with no scene descriptions.

param(
    [switch]$NoLaunch,
    [switch]$Cpu,
    [string]$VisionModel = "qwen3.5:4b"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv ..."
    python -m venv .venv
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip --quiet

$hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasNvidia -and -not $Cpu) {
    Write-Host "NVIDIA GPU found: installing CUDA PyTorch ..."
    & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --quiet
} else {
    Write-Host "No NVIDIA GPU (or -Cpu): using CPU PyTorch. Analysis will be slow; search still works."
}

Write-Host "Installing requirements ..."
& $py -m pip install -r requirements.txt --quiet

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "Pulling local vision model $VisionModel (one time, ~3 GB) ..."
    ollama pull $VisionModel
} else {
    Write-Host "Ollama not found: scene descriptions off until you install it and run: ollama pull $VisionModel"
}

Write-Host "Running unit tests ..."
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed; see the output above." }

if (-not $NoLaunch) {
    Write-Host "Opening Eagle Eye at http://localhost:8501 (model weights download on first analysis) ..."
    & (Join-Path $PSScriptRoot ".venv\Scripts\streamlit.exe") run app.py
}
