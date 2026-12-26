@echo off
rem ChatBI 一键启动：首次自动建环境装依赖；已在运行则直接开浏览器；否则启动服务并自动打开页面
setlocal
cd /d %~dp0

if not exist .venv\Scripts\python.exe (
  echo [ChatBI] 首次运行：创建虚拟环境并安装依赖…
  python -m venv .venv || goto :error
  .venv\Scripts\python.exe -m pip install -r backend\requirements.txt || goto :error
)

if "%CHATBI_DATABASE_URL%"=="" (
  where docker >nul 2>&1
  if not errorlevel 1 (
    echo [ChatBI] 检查并启动 PostgreSQL 容器…
    docker compose up -d postgres --wait || (
      echo [ChatBI] PostgreSQL 容器启动失败，请确认 Docker Desktop 已启动或手动设置 CHATBI_DATABASE_URL。
      pause
      goto :eof
    )
  )
)

rem 健康检查：8000 端口已有 ChatBI 服务时不再重复启动
curl -s -m 2 http://127.0.0.1:8000/api/health | %SystemRoot%\System32\findstr.exe /m "ok" >nul 2>&1
if not errorlevel 1 (
  echo [ChatBI] 服务已在运行，直接打开浏览器…
  start "" http://127.0.0.1:8000/
  goto :eof
)

echo [ChatBI] 启动服务：http://127.0.0.1:8000 （关闭本窗口即停止）
start "" /min cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8000/"
.venv\Scripts\python.exe -X utf8 -m uvicorn backend.main:app --port 8000
echo.
echo [ChatBI] 服务已退出。若上方提示端口 8000 被占用，请关闭占用程序后重试。
pause
goto :eof

:error
echo [ChatBI] 启动失败：请确认已安装 Python 3.10+ 并加入 PATH。
pause
