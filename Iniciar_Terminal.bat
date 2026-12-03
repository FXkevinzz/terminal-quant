@echo off
setlocal
cd /d "%~dp0"
set "ROOT=%CD%"

if not exist ".venv\Scripts\activate.bat" (
  echo No se encontro el entorno virtual .venv.
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo No se pudo activar el entorno virtual.
  pause
  exit /b 1
)

pushd "web\frontend"
call npm run build
if errorlevel 1 (
  popd
  echo Fallo el build del frontend.
  pause
  exit /b 1
)
popd

start "Terminal API" /D "%ROOT%" cmd /k "call .venv\Scripts\activate.bat && uvicorn app.api.main:app --reload --port 8000"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$deadline=(Get-Date).AddSeconds(30); do { try { $null=Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; exit 0 } catch { Start-Sleep -Seconds 1 } } while ((Get-Date) -lt $deadline); exit 1"
if errorlevel 1 (
  echo El servidor no respondio en 30 segundos. Revisa la ventana Terminal API.
  pause
  exit /b 1
)

start "" "http://127.0.0.1:8000"
