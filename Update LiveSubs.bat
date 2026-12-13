@echo off
setlocal
title LiveSubs update
rem Double-click to get the newest LiveSubs from GitHub. Only the program's own files are replaced:
rem the AI models, your settings and your chat logs are left exactly as they are.
rem
rem It runs from a copy of itself in the temp folder, so that this file can be replaced as well.
if /i "%~1"=="--from-copy" goto :run
copy /y "%~f0" "%TEMP%\livesubs-update.bat" >nul
if errorlevel 1 goto :fail
"%TEMP%\livesubs-update.bat" --from-copy "%~dp0."

:run
set "APP=%~f2"
set "URL=https://github.com/ssw236/LiveSubs/releases/latest/download/LiveSubs.zip"
set "ZIP=%TEMP%\livesubs-update.zip"
set "NEW=%TEMP%\livesubs-update-files"
set "SRC=%NEW%\LiveSubs"
echo.
echo  ===== LiveSubs update =====
echo.
if not exist "%APP%\livesubs.pyw" goto :notlivesubs
if exist "%APP%\.git" goto :usesgit

echo  [1/3] Downloading the newest version...
del /q "%ZIP%" >nul 2>&1
if exist "%NEW%" rmdir /s /q "%NEW%"
"%SystemRoot%\System32\curl.exe" -L --fail --retry 3 -sS -o "%ZIP%" "%URL%"
if errorlevel 1 call :psdownload
if not exist "%ZIP%" goto :nodownload

echo  [2/3] Unpacking it...
powershell -NoProfile -Command "$ProgressPreference = 'SilentlyContinue'; Expand-Archive -LiteralPath $env:ZIP -DestinationPath $env:NEW -Force"
if not exist "%SRC%\livesubs.pyw" goto :badzip

rem How many of the program's files are different from the newest ones (0 = nothing to do)
powershell -NoProfile -Command "$n = 0; foreach ($f in Get-ChildItem -LiteralPath $env:SRC -Recurse -File) { $old = Join-Path $env:APP $f.FullName.Substring($env:SRC.Length + 1); if (-not (Test-Path -LiteralPath $old)) { $n++ } elseif ((Get-FileHash -LiteralPath $old).Hash -ne (Get-FileHash -LiteralPath $f.FullName).Hash) { $n++ } }; exit $n"
set "CHANGED=%errorlevel%"
if "%CHANGED%"=="0" goto :uptodate

rem A different list of packages means setup has to run again afterwards
set "SETUP="
fc /b "%SRC%\requirements.txt" "%APP%\requirements.txt" >nul 2>&1 || set "SETUP=1"

echo  [3/3] Replacing the files that changed: %CHANGED%
robocopy "%SRC%" "%APP%" /E /IS /IT /R:2 /W:1 /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :locked
rem setup used to be a separate file; LiveSubs.exe does it now
del /q "%APP%\Install LiveSubs.bat" >nul 2>&1
call :cleanup
echo.
if defined SETUP goto :setup
echo  ===== Updated! =====
echo  Close LiveSubs and open it again to use the new version.
echo.
pause
exit /b 0

:setup
echo  This version needs some new parts, so setup will run now.
echo.
"%APP%\LiveSubs.exe" --setup-only
exit /b

:uptodate
call :cleanup
echo.
echo  You already have the newest version. Nothing was changed.
echo.
pause
exit /b 0

:psdownload
rem no curl, or it failed: try again with PowerShell
del /q "%ZIP%" >nul 2>&1
powershell -NoProfile -Command "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; $ProgressPreference = 'SilentlyContinue'; try { Invoke-WebRequest -UseBasicParsing -Uri $env:URL -OutFile $env:ZIP } catch { Remove-Item -ErrorAction SilentlyContinue -LiteralPath $env:ZIP }"
exit /b 0

:cleanup
del /q "%ZIP%" >nul 2>&1
if exist "%NEW%" rmdir /s /q "%NEW%"
exit /b 0

:notlivesubs
echo  This file has to be in the LiveSubs folder, next to livesubs.pyw.
goto :fail

:usesgit
echo  This folder is kept up to date with git, so nothing was changed.
echo  Use "git pull" here instead.
goto :fail

:nodownload
echo  The download didn't work - check your internet connection and try again.
goto :fail

:badzip
call :cleanup
echo  The download couldn't be unpacked - try again in a minute.
goto :fail

:locked
call :cleanup
echo.
echo  Some files couldn't be replaced, so the update isn't finished.
echo  Close LiveSubs and run this update again.
echo.
pause
exit /b 1

:fail
echo.
echo  LiveSubs was not updated.
echo.
pause
exit /b 1
