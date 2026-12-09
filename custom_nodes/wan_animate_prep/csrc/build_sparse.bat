@echo off
setlocal
set "REPO_DIR=%~dp0..\..\.."
set "PYTHONPATH=%REPO_DIR%;%PYTHONPATH%"
if defined COMFY_PYTHON (
    "%COMFY_PYTHON%" -m comfy.wan_kernel_build --only wan_sparse_attn --force %*
) else (
    python -m comfy.wan_kernel_build --only wan_sparse_attn --force %*
)
exit /b %ERRORLEVEL%
