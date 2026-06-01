@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║          OpenRouter-Louie  重启脚本                         ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

cd /d "%~dp0"

echo [1/3]  查找并停止现有服务...

set "found=0"
for /f "tokens=2" %%a in ('tasklist /fi "imagename eq python.exe" /fo table /nh 2^>nul ^| findstr /i "python"') do (
    set "found=1"
    echo        停止进程 PID: %%a
    taskkill /f /pid %%a >nul 2>&1
)

if "!found!"=="1" (
    timeout /t 2 /nobreak >nul
    echo        已停止现有服务
) else (
    echo        未发现运行中的服务
)

echo.
echo [2/3]  检查依赖...

set "python=python"
if exist ".venv\Scripts\python.exe" (
    echo        使用虚拟环境: .venv
    set "python=.venv\Scripts\python.exe"
) else (
    echo        使用系统 Python
)

!python! -c "import rich" 2>nul
if errorlevel 1 (
    echo        安装 rich 依赖...
    !python! -m pip install rich -q
    echo        rich 安装完成
) else (
    echo        依赖已就绪
)

echo.
echo [3/3]  启动服务...
echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║  服务启动中... 日志输出如下                                ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

set PYTHONUNBUFFERED=1

!python! -m uvicorn src.main:create_app --factory --host 0.0.0.0 --port 8000

echo.
echo 服务已停止。
pause
