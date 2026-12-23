@echo off
cd /d "%~dp0"
echo Starting Hospital Feedback Analyser on http://127.0.0.1:8501 ...
echo Keep this window open to keep the website link active.
".venv\Scripts\python.exe" -m streamlit run test.py --server.port 8501 --server.address 127.0.0.1
pause
