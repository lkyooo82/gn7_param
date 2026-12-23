@echo off
setlocal
cd /d "%~dp0"

python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --onefile ^
  --windowed ^
  --name GN7_Intrinsic_Reader ^
  --hidden-import hid ^
  --collect-all ft4222 ^
  --exclude-module PyQt5 ^
  --exclude-module matplotlib ^
  --exclude-module pandas ^
  --exclude-module numpy ^
  --exclude-module PIL ^
  --exclude-module tkinter ^
  main.py

if errorlevel 1 (
  echo.
  echo [ERROR] PyInstaller build failed.
  exit /b 1
)

echo.
echo [OK] Build complete: dist\GN7_Intrinsic_Reader.exe
endlocal
