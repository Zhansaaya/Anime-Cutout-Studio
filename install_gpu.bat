@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYV=.venv\Scripts\python.exe"
if not exist "%PYV%" (
    echo Сначала запустите install.bat
    pause & exit /b 1
)

echo === Ускорение обработки на видеокарте (DirectML) ===
echo Работает с видеокартами NVIDIA, AMD и Intel на Windows 10 версии 1903 и новее.
echo Устанавливать CUDA и cuDNN не нужно.
echo.

"%PYV%" -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
"%PYV%" -m pip install onnxruntime-directml
if errorlevel 1 goto fallback

"%PYV%" -c "import onnxruntime as o, sys; p=o.get_available_providers(); print('Провайдеры:', ', '.join(p)); sys.exit(0 if 'DmlExecutionProvider' in p else 1)"
if errorlevel 1 goto fallback

echo.
echo Готово: обработка будет идти на видеокарте. Запускайте run.bat
pause
exit /b 0

:fallback
echo.
echo [ВНИМАНИЕ] DirectML не заработал. Возвращаю обычную CPU-версию ONNX Runtime.
"%PYV%" -m pip uninstall -y onnxruntime-directml
"%PYV%" -m pip install "onnxruntime>=1.17"
echo Программа будет работать на процессоре. Пришлите текст ошибки выше для диагностики.
pause
exit /b 1
