@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo === Anime Cutout Studio: установка ===

set "PY="
where py >nul 2>nul && (
    py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12"
    if not defined PY py -3.11 -c "import sys" >nul 2>nul && set "PY=py -3.11"
)
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [ОШИБКА] Python не найден. Установите Python 3.11 или 3.12 с python.org
    echo          и отметьте "Add python.exe to PATH".
    pause & exit /b 1
)
echo Используется: %PY%
%PY% --version

if not exist ".venv\Scripts\python.exe" (
    echo Создаю виртуальное окружение .venv ...
    %PY% -m venv .venv || (echo [ОШИБКА] Не удалось создать .venv & pause & exit /b 1)
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (
    echo [ОШИБКА] Установка зависимостей не удалась. См. сообщения выше.
    pause & exit /b 1
)

rem ONNX Runtime: не трогаем, если уже стоит GPU-вариант (install_gpu.bat)
".venv\Scripts\python.exe" -m pip show onnxruntime-directml >nul 2>nul && goto ort_ok
".venv\Scripts\python.exe" -m pip show onnxruntime-gpu >nul 2>nul && goto ort_ok
".venv\Scripts\python.exe" -m pip install "onnxruntime>=1.17" || (
    echo [ОШИБКА] Не удалось установить ONNX Runtime.
    pause & exit /b 1
)
:ort_ok

where ffmpeg >nul 2>nul
if errorlevel 1 if not exist "bin\ffmpeg.exe" (
    echo.
    echo [ВНИМАНИЕ] FFmpeg не найден. Установите его командой:
    echo     winget install Gyan.FFmpeg
    echo или положите ffmpeg.exe и ffprobe.exe в папку bin\
)

echo.
echo Готово. Запуск: run.bat
echo Для ускорения на видеокарте один раз запустите install_gpu.bat
pause
