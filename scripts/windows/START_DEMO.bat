@echo off
rem ======================================================================
rem  CSE437 Project 5 - Shelf audit demo (Recognize - Remember - Review)
rem  Double-click this file. The browser opens by itself when the models
rem  are loaded (about 1 minute). Close this window to stop the demo.
rem  The demo works on a COPY of the gallery (work\demo_index); the
rem  evaluated gallery and the reported results are never changed.
rem ======================================================================
setlocal
set "CV=%~dp0"
if not exist "%CV%cse437-p5-shelf-audit\shelfaudit" set "CV=%~dp0..\..\..\"
set "REPO=%CV%cse437-p5-shelf-audit"
set "PY=%CV%venv\Scripts\python.exe"
set "EVALUATED=%CV%work\artifacts\index\fusion"
set "DEMOINDEX=%CV%work\demo_index"

if not exist "%PY%" (
    echo [error] Python environment not found: %PY%
    echo         Run scripts\windows\setup.ps1 first ^(see docs\LOCAL_WINDOWS.md^).
    goto :end
)
if not exist "%EVALUATED%\meta.json" (
    echo [error] Gallery index not found: %EVALUATED%
    goto :end
)
if not exist "%DEMOINDEX%\fusion\meta.json" (
    echo Copying the gallery to %DEMOINDEX% ^(the evaluated gallery stays untouched^) ...
    if not exist "%DEMOINDEX%" mkdir "%DEMOINDEX%"
    xcopy /E /I /Y /Q "%EVALUATED%" "%DEMOINDEX%\fusion" >nul
)
set "DEMOINDEX_FWD=%DEMOINDEX:\=/%"
cd /d "%REPO%"
set PYTHONUTF8=1
echo.
echo Starting the demo ... the browser opens at http://127.0.0.1:7860 when it is ready.
echo To stop the demo, close this window.
echo.
"%PY%" -m shelfaudit --set "paths.index_dir=%DEMOINDEX_FWD%" --set demo.inbrowser=true demo

:end
echo.
echo The demo is not running. Press any key to close this window.
pause >nul
endlocal
