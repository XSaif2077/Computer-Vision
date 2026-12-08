@echo off
rem ======================================================================
rem  CSE437 Project 5 - PUBLIC online demo from this PC (free link)
rem  Double-click this file. After about 1 minute this window shows a box
rem  "PUBLIC LINK  https://....trycloudflare.com" that works on any phone
rem  or PC while this window stays open; the link changes at every start.
rem  Close this window to stop the demo and the link.
rem  The link is a free Cloudflare quick tunnel (no account) made by
rem  tools\cloudflared\cloudflared.exe. Gradio's own share link is not
rem  used: Windows Defender blocks its helper program (PUA:Win32/FRProxy).
rem  Public mode: the dataset photos are never offered, every visitor
rem  gets a private copy of the gallery and an own history (deleted when
rem  the browser tab is closed), nothing is written back. Port 7861, so
rem  the normal demo (START_DEMO.bat, port 7860) can run at the same time.
rem ======================================================================
setlocal
set "CV=%~dp0"
if not exist "%CV%cse437-p5-shelf-audit\shelfaudit" set "CV=%~dp0..\..\..\"
set "REPO=%CV%cse437-p5-shelf-audit"
set "PY=%CV%venv\Scripts\python.exe"
set "TUNNEL=%CV%tools\cloudflared\cloudflared.exe"
set "EVALUATED=%CV%work\artifacts\index\fusion"
set "ONLINEINDEX=%CV%work\online_index"
set "HISTORY=%TEMP%\shelfaudit_online_history"

if not exist "%PY%" (
    echo [error] Python environment not found: %PY%
    echo         Run scripts\windows\setup.ps1 first ^(see docs\LOCAL_WINDOWS.md^).
    goto :end
)
if not exist "%TUNNEL%" (
    echo [error] Tunnel program not found: %TUNNEL%
    echo         Download cloudflared-windows-amd64.exe from
    echo         https://github.com/cloudflare/cloudflared/releases and save it there as cloudflared.exe
    goto :end
)
if not exist "%EVALUATED%\meta.json" (
    echo [error] Gallery index not found: %EVALUATED%
    goto :end
)
if not exist "%ONLINEINDEX%\fusion\meta.json" (
    echo Copying the gallery to %ONLINEINDEX% ^(the evaluated gallery stays untouched^) ...
    if not exist "%ONLINEINDEX%" mkdir "%ONLINEINDEX%"
    xcopy /E /I /Y /Q "%EVALUATED%" "%ONLINEINDEX%\fusion" >nul
)
set "ONLINEINDEX_FWD=%ONLINEINDEX:\=/%"
set "HISTORY_FWD=%HISTORY:\=/%"
set "TUNNEL_FWD=%TUNNEL:\=/%"
cd /d "%REPO%"
set PYTHONUTF8=1
echo.
echo Starting the PUBLIC demo ... after about 1 minute a box with the line
echo     PUBLIC LINK  https://....trycloudflare.com
echo appears below. Anyone with that link can use the demo while this window is open.
echo To stop the demo and the link, close this window.
echo.
"%PY%" -m shelfaudit --set "paths.index_dir=%ONLINEINDEX_FWD%" --set "paths.history_dir=%HISTORY_FWD%" --set demo.public_mode=true --set "demo.tunnel=%TUNNEL_FWD%" --set demo.server_port=7861 demo

:end
echo.
echo The public demo is not running. Press any key to close this window.
pause >nul
endlocal
