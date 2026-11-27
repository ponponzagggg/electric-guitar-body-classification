@echo off
cd /d "%~dp0.."
set "PY311=%LocalAppData%\Programs\Python\Python311\python.exe"
if exist "%PY311%" (
    "%PY311%" src\label_tomlee.py
    goto :eof
)
py -3.11 src\label_tomlee.py
if errorlevel 1 python src\label_tomlee.py
