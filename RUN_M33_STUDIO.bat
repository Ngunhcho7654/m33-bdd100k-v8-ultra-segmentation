@echo off
setlocal
cd /d "%~dp0"

echo ============================================================================
echo   M33 v8 Ultra - SegVision Studio (Zero-Setup Cross-Platform Launcher)
echo   Supports: NVIDIA CUDA ^| AMD ROCm ^| CPU (auto-detected on first launch)
echo ============================================================================

if not exist ".venv\Scripts\python.exe" (
  echo [SETUP] First-time setup: creating isolated Python .venv...
  where py >nul 2>&1 && (py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul || python -m venv .venv) || python -m venv .venv
  if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python 3.10-3.12 not found. Please install Python 3.11 or 3.12 from python.org.
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  where nvidia-smi >nul 2>&1
  if not errorlevel 1 (
    echo [SETUP] NVIDIA GPU detected -^> Installing PyTorch CUDA 12.4...
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ) else (
    echo [SETUP] No NVIDIA GPU detected -^> Installing universal PyTorch CPU...
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  )
  echo [SETUP] Installing M33 requirements (transformers^>=5.0.0)...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

".venv\Scripts\python.exe" -X utf8 -B scripts\launch_demo.py %*
if errorlevel 1 pause
