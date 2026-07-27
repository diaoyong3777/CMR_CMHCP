@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0drawio_build\start_live_drawio.ps1"
if errorlevel 1 (
    echo.
    echo Failed to start the Draw.io editor. Check the error log in drawio_build.
    pause
)
endlocal
