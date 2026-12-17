@echo off
title Navjyot Terminal - Live Chart (Port 8505)
cd /d "d:\Navjyot\alfa terminal"

echo Checking if Live Chart server is already running on port 8505...
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8505/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1"
if %ERRORLEVEL%==0 (
    echo Live Chart server is already running. Opening browser...
    start "" "http://localhost:8505"
    exit /b 0
)

echo Starting Navjyot Terminal Live Chart (FastAPI + TradingView Lightweight Charts)...
start "" cmd /c "timeout /t 3 /nobreak >nul & start "" http://localhost:8505"
"C:\Users\Navjyot\AppData\Local\Programs\Python\Python313\python.exe" -m uvicorn live_chart_tv.app:app --host 0.0.0.0 --port 8505
pause
