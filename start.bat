@echo off
setlocal
rem 1. Go to the project folder (the folder containing this file).
cd /d "%~dp0"

rem 2. Activate the virtual environment.
if not exist "venv\Scripts\activate.bat" (
    echo The virtual environment is missing. Please run setup.bat first.
    goto fail
)
call "venv\Scripts\activate.bat"

rem 3. Check the Ollama service, and start it if it is installed but not running.
curl -s -m 3 http://localhost:11434/api/tags >nul 2>&1
if not errorlevel 1 goto ollama_ready
set "OLLAMA="
for /f "delims=" %%i in ('where ollama 2^>nul') do if not defined OLLAMA set "OLLAMA=%%i"
if not defined OLLAMA if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not defined OLLAMA (
    echo WARNING: Ollama is not installed. Get it from https://ollama.com/download/windows
    echo The app will open, but it cannot answer questions until Ollama is installed.
    goto launch
)
echo Starting Ollama...
start "Ollama" /min "%OLLAMA%" serve
timeout /t 5 /nobreak >nul
curl -s -m 3 http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 echo WARNING: Ollama did not respond. Open the Ollama app, then refresh the page.
goto launch

:ollama_ready
echo Ollama is running.

:launch
rem 4. Launch the application.
echo Starting AI Knowledge Assistant. Press Ctrl+C in this window to stop it.
streamlit run app.py
if errorlevel 1 goto fail
exit /b 0

:fail
rem 5. Keep the window open so the error can be read.
echo.
echo Something went wrong. Read the message above, or run setup.bat again.
pause
exit /b 1
