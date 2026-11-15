@echo off
cd /d "%~dp0"
"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe" "%~dp0run.py" serve --open-browser
if errorlevel 1 pause
