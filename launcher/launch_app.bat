@echo off
setlocal
set "LAUNCHER_DIR=%~dp0"
for %%I in ("%LAUNCHER_DIR%..") do set "PROJECT_ROOT=%%~fI"
cd /d "%PROJECT_ROOT%"
title Retail Store AI Assistant

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "%LAUNCHER_DIR%launcher.py" %*
) else (
    where uv >nul 2>&1
    if %errorlevel%==0 (
        uv run python "%LAUNCHER_DIR%launcher.py" %*
    ) else if exist "%USERPROFILE%\.local\bin\uv.exe" (
        "%USERPROFILE%\.local\bin\uv.exe" run python "%LAUNCHER_DIR%launcher.py" %*
    ) else (
        echo [ERROR] Could not find .venv or uv. Run launcher\create_desktop_shortcut.ps1 first.
        pause
        exit /b 1
    )
)

if errorlevel 1 (
    echo.
    echo Retail Store AI Assistant stopped with an error.
    pause
    exit /b 1
)
