@echo off
cd /d "%~dp0"
echo Starting Navjyot Terminal Background SMC Telegram Scanner (every 60s)...
python background_scanner.py --interval 60
pause
