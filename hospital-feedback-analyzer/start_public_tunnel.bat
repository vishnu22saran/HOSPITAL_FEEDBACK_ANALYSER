@echo off
cd /d "%~dp0"
echo Checking if Hospital Feedback Analyser is already running on 127.0.0.1:8501 ...
powershell -NoProfile -Command "if (-not (Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue)) { exit 1 }"
if errorlevel 1 (
    echo Starting Streamlit server in a new window...
    start "Hospital Feedback Analyser" cmd /c "\"%~dp0.venv\Scripts\python.exe\" -m streamlit run test.py --server.port 8501 --server.address 127.0.0.1 --server.headless true"
    timeout /t 5 /nobreak >nul
)
echo.
echo Opening temporary public HTTPS tunnel via localhost.run ...
echo Copy the https://... URL shown below. Keep this window open while sharing!
echo.
ssh -o StrictHostKeyChecking=accept-new -R 80:127.0.0.1:8501 nokey@localhost.run
pause
