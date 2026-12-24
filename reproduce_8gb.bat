@echo off
rem Reproduce the experiments of the paper on an 8 GB GPU. Takes several days; see --estimate.
rem First:  python scripts/setup_competitors.py      (once: the code of the two trained competitors)
rem         reproduce_8gb --check                 (is everything there?)
rem         reproduce_8gb --smoke                 (a short rehearsal of every kind of job)
rem After any stop (power failure, restart, Ctrl+C) give the same command again: it goes on where it stopped.
rem Messages: runs/repro_8gb/run.log, summary.txt and logs/. Other options: --list, --stages gnrx eval, --only.
rem Left out on this profile (GPU memory): GN-RX on KolektorSDD and its evaluations, and DRAEM unless --force-draem.
rem GN-RX only, without the other methods: --practical
rem The Python: that of the active environment, or set PYTHON=<path>. BOZIC_PY and SSN_PY: other environments of the competitors.
setlocal
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=python"
set "EXTRA="
if defined BOZIC_PY set EXTRA=%EXTRA% --bozic-python "%BOZIC_PY%"
if defined SSN_PY set EXTRA=%EXTRA% --ssn-python "%SSN_PY%"
"%PYTHON%" scripts\reproduce.py --profile 8gb %EXTRA% %*
set "RC=%errorlevel%"
rem started by a double click: keep the window open, so the messages can be read
if "%~1"=="" pause
exit /b %RC%
