@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
 python -m http.server 8000 --bind 127.0.0.1 --directory local-web
) else (
 py -3 -m http.server 8000 --bind 127.0.0.1 --directory local-web
)
pause
