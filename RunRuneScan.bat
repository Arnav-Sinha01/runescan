@echo off
setlocal EnableDelayedExpansion

cd /d "%~dp0"

REM Machine-specific paths (not committed) can live in runescan.local.cmd next to this file.
if exist "%~dp0runescan.local.cmd" call "%~dp0runescan.local.cmd"

echo.
echo ============================================
echo   RuneScan launcher
echo ============================================
echo.

REM ---------- 1) Start LM Studio if it isn't already running ----------
REM Override any of these paths with environment variables of the same name.
if not defined LMSTUDIO_EXE set "LMSTUDIO_EXE=%LOCALAPPDATA%\Programs\LM Studio\LM Studio.exe"

tasklist /FI "IMAGENAME eq LM Studio.exe" 2>NUL | find /I "LM Studio.exe" >NUL
if errorlevel 1 (
    if exist "%LMSTUDIO_EXE%" (
        echo [1/3] Starting LM Studio...
        start "" "%LMSTUDIO_EXE%"
        echo       waiting 10s for it to initialise
        timeout /t 10 /nobreak >NUL
    ) else (
        echo [1/3] LM Studio was NOT found at "%LMSTUDIO_EXE%".
        echo       Skipping GUI launch. If the server is already up, RuneScan
        echo       will still work. Otherwise start LM Studio yourself.
    )
) else (
    echo [1/3] LM Studio is already running.
)

REM ---------- 2) Make sure the local HTTP server is running ----------
if not defined LMS_CLI set "LMS_CLI=%USERPROFILE%\.lmstudio\bin\lms.exe"
if exist "%LMS_CLI%" (
    echo [2/3] Ensuring LM Studio server is up on 127.0.0.1:1234...
    "%LMS_CLI%" server start >NUL 2>&1
) else (
    echo [2/3] 'lms' CLI not found at "%LMS_CLI%".
    echo       Assuming the server was started manually from the LM Studio GUI.
)

REM ---------- 3) Launch RuneScan ----------
set "VENV_PY=%~dp0vlm_env\Scripts\python.exe"
if not defined SYSTEM_PY set "SYSTEM_PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"

echo [3/3] Launching RuneScan...
echo.

if exist "%VENV_PY%" (
    "%VENV_PY%" main.py
    set "RUNESCAN_EXIT=%errorlevel%"
    goto :cleanup
)

if exist "%SYSTEM_PY%" (
    "%SYSTEM_PY%" main.py
    set "RUNESCAN_EXIT=%errorlevel%"
    goto :cleanup
)

echo.
echo ERROR: RuneScan could not find a Python runtime with the project dependencies.
echo Tried:
echo   %VENV_PY%
echo   %SYSTEM_PY%
echo.
echo Either recreate the vlm_env virtualenv:
echo   py -m venv vlm_env
echo   vlm_env\Scripts\activate
echo   pip install -r requirements.txt
echo.
echo Or run main.py manually with a Python that has the project dependencies.
pause
exit /b 1

:cleanup
endlocal & exit /b %RUNESCAN_EXIT%
