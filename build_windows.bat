
@echo off
setlocal

echo ==========================================
echo   TrackVision Offline Windows Build
echo ==========================================

cd /d "%~dp0"

set "PYTHON=%~dp0venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo ERROR: Project virtual environment Python not found.
    exit /b 1
)

echo.
echo [1/3] Checking project Python and PyInstaller...

"%PYTHON%" --version
if errorlevel 1 exit /b 1

"%PYTHON%" -m PyInstaller --version
if errorlevel 1 (
    echo ERROR: PyInstaller is not installed in the project venv.
    exit /b 1
)

echo.
echo [2/3] Bundling offline models...

"%PYTHON%" scripts\bundle_models.py
if errorlevel 1 (
    echo ERROR: Model bundling failed.
    exit /b 1
)

echo.
echo [3/3] Building TrackVision executable...

"%PYTHON%" -m PyInstaller --noconfirm --clean TrackVision.spec
if errorlevel 1 (
    echo ERROR: PyInstaller build failed.
    exit /b 1
)

if not exist "dist\TrackVision\TrackVision.exe" (
    echo ERROR: Executable was not generated.
    exit /b 1
)

echo.
echo ==========================================
echo   BUILD COMPLETED SUCCESSFULLY
echo ==========================================
echo Executable: dist\TrackVision\TrackVision.exe

endlocal
