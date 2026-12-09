@echo off
setlocal
call "D:\aigc\toolchain\vs\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (echo [FATAL] vcvars64 failed & exit /b 1)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
set "PATH=%CUDA_PATH%\bin;%PATH%"
cd /d "%~dp0"
if not exist build mkdir build
nvcc -arch=sm_89 -O3 -std=c++17 --shared -Xcompiler "/O2 /MD /wd4819" -o build\wan_vae_ops.dll wan_vae_ops.cu
if errorlevel 1 (echo [FATAL] nvcc build failed & exit /b 1)
echo [OK] Built %~dp0build\wan_vae_ops.dll
exit /b 0
