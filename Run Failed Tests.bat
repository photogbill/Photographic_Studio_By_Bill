@echo off
setlocal
title Photographic Studio By Bill - Run Failed Tests
rem ---------------------------------------------------------------------------
rem  Run Failed Tests.bat - for developers: runs again only the self-tests that
rem  failed in the last Run Tests.bat (logs\tests.log). Takes minutes, not hours.
rem  Full output: logs\tests_failed.log
rem ---------------------------------------------------------------------------
cd /d "%~dp0"
call "%~dp0tools\ensure_env.bat"
if errorlevel 1 goto :fail_env
echo.
echo  Running again the tests that failed last time (a few minutes)...
echo.
"%PY%" "%~dp0tools\rerun_failed.py"
set "RC=%errorlevel%"
echo.
if "%RC%"=="0" (
  powershell -NoProfile -Command "Write-Host '  THEY PASS NOW' -ForegroundColor Black -BackgroundColor Green"
) else (
  powershell -NoProfile -Command "Write-Host '  SOME STILL FAIL - see logs\tests_failed.log' -ForegroundColor White -BackgroundColor Red"
)
echo.
pause
endlocal
exit /b %RC%

:fail_env
echo.
echo  The Python environment could not be prepared. Details: logs\setup.log
pause
endlocal
exit /b 1
