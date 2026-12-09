@echo off
setlocal
cd /d "%~dp0"
if not exist "build" mkdir "build"
call "D:\aigc\toolchain\vs\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
nvcc -arch=sm_89 -O3 -std=c++17 -diag-suppress 2464 --shared -cudart static -Xcompiler "/Zc:preprocessor,/wd4819" -Xptxas -v wan_sparse_attn.cu -o build\wan_sparse_attn.dll
if errorlevel 1 exit /b 1
echo Built build\wan_sparse_attn.dll successfully.
