@echo off
setlocal
call "D:\aigc\toolchain\vs\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
    echo [FATAL] vcvars64.bat failed
    exit /b 1
)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "SCRIPT_DIR=%~dp0"
if not exist "%SCRIPT_DIR%build" mkdir "%SCRIPT_DIR%build"
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/O2 /MD /wd4819" --shared "%SCRIPT_DIR%wan_fused_ops.cu" -o "%SCRIPT_DIR%build\wan_fused_ops.dll"
if errorlevel 1 (
    echo [FATAL] nvcc build failed
    exit /b 1
)
echo [OK] Built %SCRIPT_DIR%build\wan_fused_ops.dll
exit /b 0
