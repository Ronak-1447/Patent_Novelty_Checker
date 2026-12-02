@echo off
title Patent Novelty Checker (India)
echo ===================================================
echo Starting Patent Novelty Checker...
echo India-Specific ML-Based Prior-Art & Novelty Analysis
echo ===================================================
cd /d "%~dp0"
if exist "C:\Python314\python.exe" (
    "C:\Python314\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause
