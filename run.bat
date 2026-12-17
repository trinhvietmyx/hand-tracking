@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 (
    echo [ERROR] Khong mo duoc thu muc du an: "%~dp0"
    exit /b 1
)

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
set "IPN_CONFIG=configs/ipn_hands_candidate.json"
set "ZOOM_CONFIG=configs/ipn_hands_zoom7.json"
set "STREAM_CONFIG=configs/ipn_hands_stream7.json"
set "CONTINUOUS_CONFIG=configs/ipn_hands_continuous7.json"
set "LEGACY_CONFIG=configs/legacy.json"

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
set "RETURN_MENU=MENU"
echo.
echo   HAND TRACKING - IPN HANDS
echo   [1] Chay nhan dien IPN (Throw va am luong)
echo   [2] Xem truoc camera
echo   [3] Tuy chon nang cao
echo   [0] Thoat
choice /c 1230 /n /m "Chon: "
set "CHOICE=%ERRORLEVEL%"
if "%CHOICE%"=="1" goto DO_STREAM_EVALUATION
if "%CHOICE%"=="2" goto DO_PREVIEW
if "%CHOICE%"=="3" goto ADVANCED
set "EXIT_CODE=0"
if "%CHOICE%"=="255" set "EXIT_CODE=1"
goto FINISH

:ADVANCED
set "RETURN_MENU=ADVANCED"
echo.
echo   TUY CHON NANG CAO
echo   [1] IPN 7 lop - mo hinh luong lien tuc
echo   [2] IPN 5 lop - nghiem thu webcam
echo   [3] IPN 7 lop - mo hinh doi chung
echo   [4] Demo legacy
echo   [5] Chay kiem thu tu dong
echo   [0] Quay lai
choice /c 123450 /n /m "Chon: "
set "CHOICE=%ERRORLEVEL%"
if "%CHOICE%"=="1" goto DO_CONTINUOUS_EVALUATION
if "%CHOICE%"=="2" goto DO_IPN_EVALUATION
if "%CHOICE%"=="3" goto DO_ZOOM_EVALUATION
if "%CHOICE%"=="4" goto DO_LEGACY
if "%CHOICE%"=="5" goto DO_TEST
if "%CHOICE%"=="6" goto MENU
set "EXIT_CODE=0"
if "%CHOICE%"=="255" set "EXIT_CODE=1"
goto FINISH

:DO_IPN_EVALUATION
set "EVAL_CONFIG=%IPN_CONFIG%"
set "LOG_PREFIX=ipn"
goto LOGGED_IPN

:DO_ZOOM_EVALUATION
set "EVAL_CONFIG=%ZOOM_CONFIG%"
set "LOG_PREFIX=ipn_zoom7"
goto LOGGED_IPN

:DO_STREAM_EVALUATION
set "EVAL_CONFIG=%STREAM_CONFIG%"
set "LOG_PREFIX=ipn_stream7"
goto LOGGED_IPN

:DO_CONTINUOUS_EVALUATION
set "EVAL_CONFIG=%CONTINUOUS_CONFIG%"
set "LOG_PREFIX=ipn_continuous7"

:LOGGED_IPN
set "EVALUATION_LOG=experiments\ipn_hands\realtime\%LOG_PREFIX%_%RANDOM%_%RANDOM%.jsonl"
if exist "%EVALUATION_LOG%" goto LOGGED_IPN
echo.
echo Log phien thu: "%CD%\%EVALUATION_LOG%"
echo Dung ten file bo duoi .jsonl lam session_id trong mau CSV.
echo Control OFF khi khoi dong. F8 bat/tat dieu khien. F9 thoat.
"%PYTHON_EXE%" -m hand_tracking --config "%EVAL_CONFIG%" run --evaluation-log "%EVALUATION_LOG%"
goto MENU_RESULT

:DO_PREVIEW
"%PYTHON_EXE%" -m hand_tracking --config "%STREAM_CONFIG%" preview
goto MENU_RESULT

:DO_TEST
"%PYTHON_EXE%" -m unittest discover -s tests -v
goto MENU_RESULT

:DO_LEGACY
"%PYTHON_EXE%" -m hand_tracking --config "%LEGACY_CONFIG%" run
goto MENU_RESULT

:MENU_RESULT
if errorlevel 1 echo [ERROR] Lenh ket thuc voi ma %ERRORLEVEL%.
echo.
pause
goto %RETURN_MENU%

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
