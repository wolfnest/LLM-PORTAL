@echo off
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Starting LLM API server...
python main.py
pause
