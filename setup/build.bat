@echo off
rem Builds LiveSubs.exe from LiveSubsSetup.cs, using the C# compiler that comes with Windows.
rem Run this after changing LiveSubsSetup.cs; the .exe it makes goes in the main LiveSubs folder.
setlocal
cd /d "%~dp0"
set "CSC=%SystemRoot%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%SystemRoot%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
if not exist "%CSC%" goto :nocompiler
"%CSC%" /nologo /optimize+ /target:exe /platform:anycpu /win32icon:..\livesubs.ico /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll /out:..\LiveSubs.exe LiveSubsSetup.cs
if errorlevel 1 goto :failed
echo Built LiveSubs.exe
exit /b 0

:nocompiler
echo The C# compiler wasn't found in %SystemRoot%\Microsoft.NET.
exit /b 1

:failed
echo The build failed - see the messages above.
exit /b 1
