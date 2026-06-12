@echo off
REM ================================================================
REM  setup_venv.bat
REM  One-click virtual environment setup for the AI Dino Game project
REM  Run this script ONCE before starting training.
REM ================================================================

echo.
echo  [1/4] Creating Python virtual environment...
python -m venv venv
if errorlevel 1 (
    echo  ERROR: Could not create venv. Make sure Python 3.9+ is installed.
    pause
    exit /b 1
)

echo  [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo  [3/4] Upgrading pip...
python -m pip install --upgrade pip --quiet

echo  [4/4] Installing project dependencies...
pip install -r requirements.txt

echo.
echo  ================================================================
echo   Setup complete!
echo.
echo   To activate the venv in future sessions:
echo     venv\Scripts\activate
echo.
echo   To start training:
echo     python main.py train
echo.
echo   To watch the AI play (after training):
echo     python main.py watch
echo  ================================================================
echo.
pause
