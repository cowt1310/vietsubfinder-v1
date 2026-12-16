@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" app.py
    exit /b 0
)

echo [VideoSubFinder Modern] Chua tim thay moi truong .venv, dang tu dong cai dat lan dau...
python -m pip install --user uv
python -m uv venv --python 3.12 .venv
python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt

if exist ".venv\Scripts\pythonw.exe" (
    echo [VideoSubFinder Modern] Cai dat hoan tat! Dang mo ung dung...
    start "" ".venv\Scripts\pythonw.exe" app.py
) else (
    echo [ERROR] Khong the khoi tao moi truong Python. Vui long kiem tra da cai Python chua.
    pause
)

