@echo off
echo ============================================================
echo  SR-226 Voice Over QA Pipeline v2.0
echo  Processing files in D:\sr226 v2
echo ============================================================
echo.

cd /d "D:\sr226 v2"

python vo_pipeline_v2.py

echo.
echo ============================================================
echo  Done! Check the processed_audio folder and QA Excel report.
echo ============================================================
pause
