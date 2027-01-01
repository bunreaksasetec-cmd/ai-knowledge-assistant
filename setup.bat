@echo off
rem One-time installation. Use "setup.bat /auto" to run without questions.
setlocal
cd /d "%~dp0"
set "LOG=setup_log.txt"
set "AUTO="
if /i "%~1"=="/auto" set "AUTO=1"
echo Setup started %DATE% %TIME% > "%LOG%"

echo [1/5] Checking Python, Git and Ollama...
set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 goto no_python
%PY% --version >> "%LOG%" 2>&1

git --version >> "%LOG%" 2>&1
if errorlevel 1 call :say "Git not found. Install it from https://git-scm.com/download/win"

set "OLLAMA="
for /f "delims=" %%i in ('where ollama 2^>nul') do if not defined OLLAMA set "OLLAMA=%%i"
if not defined OLLAMA if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if defined OLLAMA (call :say "Ollama found.") else (call :say "Ollama NOT installed. Get it from https://ollama.com/download/windows")

echo [2/5] Creating the virtual environment...
if not exist "venv\Scripts\python.exe" %PY% -m venv venv >> "%LOG%" 2>&1
if not exist "venv\Scripts\python.exe" goto failed
call "venv\Scripts\activate.bat"

echo [3/5] Installing packages. This can take several minutes...
python -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 goto failed
call :say "Packages installed."

echo [4/5] Checking the embedding model (about 90 MB on first run) and Ollama...
python scripts\check_setup.py >> "%LOG%" 2>&1
if errorlevel 1 goto failed

echo [5/5] Running tests...
python -m pytest -q -rs >> "%LOG%" 2>&1
if errorlevel 1 call :say "Some tests FAILED. See setup_log.txt."

if defined AUTO goto done
if not defined OLLAMA goto done
"%OLLAMA%" list 2>nul | findstr /b /c:"llama3.2:latest" >nul
if not errorlevel 1 goto done
choice /c YN /m "Download the llama3.2 model now (about 2 GB)"
if errorlevel 2 goto done
"%OLLAMA%" pull llama3.2

:done
call :say "SETUP COMPLETE. Run start.bat to open the application."
echo Details are in %LOG%
if not defined AUTO pause
exit /b 0

:no_python
call :say "Python 3.11 or newer is required: https://www.python.org/downloads/windows/"
goto stop

:failed
call :say "SETUP FAILED. Open setup_log.txt to see the error."

:stop
if not defined AUTO pause
exit /b 1

:say
echo %~1
echo %~1 >> "%LOG%"
exit /b 0
