@echo off
rem Double-click to launch Neuron Lab. It opens http://127.0.0.1:7860 when the model is loaded.
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_OFFLINE=1
uv run app.py %*
pause
