# Script đóng gói VideoSubFinder Modern thành thư mục chạy độc lập (.exe) bằng PyInstaller
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$PythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Error "Chưa tìm thấy .venv\Scripts\python.exe. Hãy chạy run_app.bat hoặc cài môi trường trước."
    exit 1
}

Write-Host "[1/2] Đang đóng gói VideoSubFinderModern.exe (loại bỏ các module Qt thừa cho gọn nhẹ)..." -ForegroundColor Cyan

& $PythonExe -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --onedir `
    --name "VideoSubFinderModern" `
    --icon "assets/videosubfinder.ico" `
    --add-data "assets;assets" `
    --add-data "vsf_core/vi_bigrams.npz;vsf_core" `
    --collect-all "rapidocr" `
    --collect-all "onnxruntime" `
    --exclude-module "PySide6.QtWebEngineCore" `
    --exclude-module "PySide6.QtWebEngineWidgets" `
    --exclude-module "PySide6.QtQml" `
    --exclude-module "PySide6.QtQuick" `
    --exclude-module "PySide6.Qt3DCore" `
    --exclude-module "PySide6.QtPdf" `
    --exclude-module "pytest" `
    app.py

Write-Host "[2/2] Hoàn tất! Thư mục bản build nằm tại: dist\VideoSubFinderModern\" -ForegroundColor Green
Write-Host "Bạn có thể nén thư mục dist\VideoSubFinderModern thành file .zip gửi cho bạn bè chạy ngay không cần cài Python!" -ForegroundColor Green

