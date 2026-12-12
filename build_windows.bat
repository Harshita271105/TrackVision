@echo off
setlocal
echo === TrackVision Offline Windows Build ===
call venv\Scripts\activate.bat
python scripts\bundle_models.py
if errorlevel 1 exit /b 1
pyinstaller --noconfirm --clean TrackVision.spec
if errorlevel 1 exit /b 1
echo Build complete: dist\TrackVision\TrackVision.exe
endlocal
