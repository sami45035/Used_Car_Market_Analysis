@echo off
rem Daily Cars24 snapshot for CarScope. Run by Windows Task Scheduler
rem (task "CarScope daily scrape"); safe to run by hand too.
rem Extra arguments are passed to the scraper, e.g. --out-dir for a test run.
rem Exit codes: 0 ok, 2 saved but some brands incomplete, 1 nothing saved.
cd /d "%~dp0.."
if not exist logs mkdir logs
echo ===== %DATE% %TIME% ===== >> logs\scrape.log
".venv\Scripts\python.exe" -m carscope.scrape --cities hyderabad %* >> logs\scrape.log 2>&1
set RC=%ERRORLEVEL%
echo exit code %RC% >> logs\scrape.log
exit /b %RC%
