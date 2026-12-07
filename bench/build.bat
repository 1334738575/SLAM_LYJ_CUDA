@echo off
rem Build script for the projector benchmarks.
rem   build.bat bench -> bench\build\api_bench.exe  (public API: init / project / vis-only)
rem   build.bat bw    -> bench\build\bw_probe.exe   (host<->device bandwidth probe)
setlocal
call "E:\VisualStudio\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 >nul 2>&1
if errorlevel 1 (
  echo failed to init vcvars64
  exit /b 1
)
cd /d "%~dp0.."
set NVCC=E:\CUDAToolkit128\bin\nvcc.exe
set COMMON=-O3 -std=c++17 -arch=sm_89 -rdc=true -Xcompiler "/O2 /EHsc /wd4819 /wd4244" -diag-suppress 20012,177,550
if not exist "%~dp0build" mkdir "%~dp0build"

if /i "%~1"=="bench" (
  "%NVCC%" %COMMON% -I. bench\api_bench.cu CUDAProjector.cu CUDADefines.cpp CUDACommon.cu -o bench\build\api_bench.exe
  exit /b %errorlevel%
)

if /i "%~1"=="bw" (
  "%NVCC%" %COMMON% bench\bw_probe.cu -o bench\build\bw_probe.exe
  exit /b %errorlevel%
)

echo usage: build.bat bench^|bw
exit /b 1
