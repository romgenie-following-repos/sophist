# Sophist installer (Windows only).
#
# Run from PowerShell at the repo root:
#   .\scripts\install.ps1
#
# If PowerShell complains about scripts, run this once:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Write-Bold($msg) { Write-Host $msg -ForegroundColor White }
function Write-Green($msg) { Write-Host $msg -ForegroundColor Green }
function Write-Yellow($msg) { Write-Host $msg -ForegroundColor Yellow }
function Write-Red($msg) { Write-Host $msg -ForegroundColor Red }

Write-Bold "Sophist installer"
Write-Host ""

# Windows only. Bail loudly otherwise.
if (-not $IsWindows -and $PSVersionTable.PSEdition -ne "Desktop") {
    Write-Red "Sophist is Windows-only. This script does not support other platforms."
    exit 1
}

# NVIDIA required. Bail if no GPU.
try {
    $null = Get-Command nvidia-smi -ErrorAction Stop
    Write-Green "NVIDIA GPU detected"
} catch {
    Write-Red "No NVIDIA GPU detected. Sophist requires CUDA for transcription and diarization."
    Write-Red "Install the NVIDIA driver from https://www.nvidia.com/Download/index.aspx"
    exit 1
}

# uv
try {
    $null = Get-Command uv -ErrorAction Stop
    Write-Green "uv: $(uv --version)"
} catch {
    Write-Bold "Installing uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

# Python deps (CUDA torch is selected by the pyproject index config)
Write-Bold "Installing Python dependencies..."
uv sync --extra dev

# Ollama
try {
    $null = Get-Command ollama -ErrorAction Stop
    Write-Green "Ollama installed"
    Write-Bold "Pulling default LLM (llama3.1:8b, ~5GB)..."
    ollama pull llama3.1:8b-instruct-q4_K_M
} catch {
    Write-Yellow "Ollama is not installed. Get it from https://ollama.com/download"
    Write-Yellow "Then run: ollama pull llama3.1:8b-instruct-q4_K_M"
}

# Config scaffold
if (-not (Test-Path "config\config.yaml")) {
    Copy-Item "config\config.example.yaml" "config\config.yaml"
    Write-Yellow "Created config\config.yaml — edit it and add your Hugging Face token."
}

Write-Bold "Running doctor..."
uv run sophist doctor

Write-Host ""
Write-Green "Install complete."
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Edit config\config.yaml and set diarization.hf_token"
Write-Host "     Get a free token: https://huggingface.co/settings/tokens"
Write-Host "  2. Accept the pyannote terms:"
Write-Host "     https://huggingface.co/pyannote/speaker-diarization-3.1"
Write-Host "  3. uv run sophist start"
