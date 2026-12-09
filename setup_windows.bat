@echo off
cd /d "%~dp0"
echo === Creating virtual environment ===
python -m venv .venv || (echo Python not found. Install Python 3.10-3.12 from python.org and tick "Add to PATH". & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo === Installing packages (a few minutes, ~1-2 GB) ===
pip install -r requirements.txt
echo.
echo Done! Now double-click start_app.bat
pause
