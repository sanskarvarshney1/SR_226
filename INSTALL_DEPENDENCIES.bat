@echo off
echo ============================================================
echo  SR-226 Voice Over Pipeline - Installing Dependencies
echo ============================================================
echo.

python --version 2>NUL
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found. Download from https://www.python.org
    pause
    exit /b 1
)

echo Installing required Python packages...
pip install librosa==0.10.2 soundfile==0.12.1 noisereduce==3.0.2 numpy==1.26.4 scipy==1.13.0 openpyxl==3.1.2

echo.
echo ============================================================
echo  Installation complete! Now run the pipeline with:
echo  python vo_pipeline_v2.py
echo ============================================================
pause
