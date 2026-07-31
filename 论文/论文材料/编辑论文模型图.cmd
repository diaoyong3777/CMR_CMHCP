@echo off
setlocal
set "launcher=%~dp0drawio_build\start_live_drawio.ps1"
if not exist "%launcher%" (
    echo.
    echo Draw.io launcher not found: "%launcher%"
    pause
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%launcher%"
set "exitCode=%ERRORLEVEL%"
if not "%exitCode%"=="0" (
    echo.
    echo Failed to start the Draw.io editor. Check the error log in drawio_build.
    pause
    exit /b %exitCode%
)
endlocal
