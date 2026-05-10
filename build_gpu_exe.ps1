$ErrorActionPreference = "Stop"

python -m pip show paddlepaddle-gpu | Out-Null
python -m PyInstaller --clean --noconfirm .\new_ocrServer_gpu.spec

Write-Host ""
Write-Host "GPU exe built at: $PWD\dist\ocr-gpu\ocr-gpu.exe"
Write-Host "Run example:"
Write-Host "  .\dist\ocr-gpu\ocr-gpu.exe --host_port 127.0.0.1:5001 --use_gpu true"
