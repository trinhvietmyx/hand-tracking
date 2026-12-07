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
echo.
echo ============================================================
echo   HAND-TRACKING - IPN HANDS
echo ============================================================
echo   [1] Chay ung vien IPN (Control OFF)
echo   [2] Nghiem thu webcam IPN (ghi log JSONL)
echo   [3] Xem truoc camera va landmark
echo   [4] Kiem tra cau hinh ung vien IPN
echo   [5] Kiem tra du lieu train/validation cua ung vien IPN
echo   [6] Chay kiem thu tu dong
echo   [7] Demo legacy (Control OFF)
echo   [0] Thoat
echo ============================================================
choice /c 12345670 /n /m "Chon chuc nang (0-7): "
set "CHOICE=%ERRORLEVEL%"
if "%CHOICE%"=="1" goto DO_IPN
if "%CHOICE%"=="2" goto DO_IPN_EVALUATION
if "%CHOICE%"=="3" goto DO_PREVIEW
if "%CHOICE%"=="4" goto DO_CHECK
if "%CHOICE%"=="5" goto DO_DATASET_CHECK
if "%CHOICE%"=="6" goto DO_TEST
if "%CHOICE%"=="7" goto DO_LEGACY
set "EXIT_CODE=0"
if "%CHOICE%"=="255" set "EXIT_CODE=1"
goto FINISH

:DO_IPN
"%PYTHON_EXE%" -m hand_tracking --config "%IPN_CONFIG%" run
goto MENU_RESULT

:DO_IPN_EVALUATION
set "EVALUATION_LOG=experiments\ipn_hands\realtime\ipn_%RANDOM%_%RANDOM%.jsonl"
if exist "%EVALUATION_LOG%" goto DO_IPN_EVALUATION
echo.
echo Log phien thu: "%CD%\%EVALUATION_LOG%"
echo Dung ten file bo duoi .jsonl lam session_id trong mau CSV.
echo Control OFF khi khoi dong. F8 bat/tat dieu khien. F9 thoat.
"%PYTHON_EXE%" -m hand_tracking --config "%IPN_CONFIG%" run --evaluation-log "%EVALUATION_LOG%"
goto MENU_RESULT

:DO_PREVIEW
"%PYTHON_EXE%" -m hand_tracking --config "%IPN_CONFIG%" preview
goto MENU_RESULT

:DO_CHECK
"%PYTHON_EXE%" -m hand_tracking --config "%IPN_CONFIG%" check
goto MENU_RESULT

:DO_DATASET_CHECK
echo.
echo   [1] Train
echo   [2] Validation
echo   [0] Quay lai
choice /c 120 /n /m "Chon tap du lieu: "
set "CHOICE=%ERRORLEVEL%"
if "%CHOICE%"=="1" goto CHECK_TRAIN
if "%CHOICE%"=="2" goto CHECK_VALIDATION
if "%CHOICE%"=="255" goto MENU_RESULT
goto MENU

:CHECK_TRAIN
"%PYTHON_EXE%" -m hand_tracking --config "%IPN_CONFIG%" dataset-check --split train
goto MENU_RESULT

:CHECK_VALIDATION
"%PYTHON_EXE%" -m hand_tracking --config "%IPN_CONFIG%" dataset-check --split validation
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
