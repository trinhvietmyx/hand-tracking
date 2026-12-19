@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 (
    echo [ERROR] Khong mo duoc thu muc du an: "%~dp0"
    exit /b 1
)

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
set "STREAM_CONFIG=configs/ipn_hands_stream7.json"

set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "UV_CACHE_DIR=%~dp0.cache\uv"
set "HF_HUB_CACHE=%~dp0.cache\huggingface\hub"
set "HF_DATASETS_CACHE=%~dp0.cache\huggingface\datasets"
set "MPLCONFIGDIR=%~dp0.cache\matplotlib"
set "TORCHINDUCTOR_CACHE_DIR=%~dp0.cache\torchinductor"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%\" (
    mkdir "%TEMP%" || (popd & exit /b 1)
)

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Khong tim thay Python tai: "%PYTHON_EXE%"
    echo Chay cac lenh sau trong thu muc du an:
    echo   py -3.11 -m venv .venv
    echo   .\.venv\Scripts\python.exe -m pip install -e ".[app,research]"
    if "%~1"=="" pause
    set "EXIT_CODE=1"
    goto FINISH
)

if not "%~1"=="" goto CLI_MODE

:MENU
echo.
echo   HAND TRACKING - IPN HANDS
echo   [1] Nhan dien cu chi (Throw va am luong)
echo   [2] Xem truoc camera
echo   [3] Chay kiem thu tu dong
echo   [0] Thoat
choice /c 1230 /n /m "Chon: "
set "CHOICE=%ERRORLEVEL%"
if "%CHOICE%"=="1" goto DO_RUN
if "%CHOICE%"=="2" goto DO_PREVIEW
if "%CHOICE%"=="3" goto DO_TEST
set "EXIT_CODE=0"
if "%CHOICE%"=="255" set "EXIT_CODE=1"
goto FINISH

:DO_RUN
set "EVALUATION_LOG=experiments\ipn_hands\realtime\ipn_stream7_%RANDOM%_%RANDOM%.jsonl"
if exist "%EVALUATION_LOG%" goto DO_RUN
echo.
echo Log phien thu: "%CD%\%EVALUATION_LOG%"
echo Dung ten file bo duoi .jsonl lam session_id trong mau CSV.
echo Control OFF khi khoi dong. F8 bat/tat dieu khien. F9 thoat.
"%PYTHON_EXE%" -m hand_tracking --config "%STREAM_CONFIG%" run --evaluation-log "%EVALUATION_LOG%"
goto MENU_RESULT

:DO_PREVIEW
"%PYTHON_EXE%" -m hand_tracking --config "%STREAM_CONFIG%" preview
goto MENU_RESULT

:DO_TEST
"%PYTHON_EXE%" -m unittest discover -s tests -v
goto MENU_RESULT

:MENU_RESULT
if errorlevel 1 echo [ERROR] Lenh ket thuc voi ma %ERRORLEVEL%.
echo.
pause
goto MENU

:CLI_MODE
if /i "%~1"=="test" goto CLI_TEST
"%PYTHON_EXE%" -m hand_tracking %*
set "EXIT_CODE=%ERRORLEVEL%"
goto FINISH

:CLI_TEST
shift
"%PYTHON_EXE%" -m unittest discover -s tests -v %1 %2 %3 %4 %5 %6 %7 %8 %9
set "EXIT_CODE=%ERRORLEVEL%"
goto FINISH

:FINISH
popd
exit /b %EXIT_CODE%
