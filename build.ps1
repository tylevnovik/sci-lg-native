param(
    [string]$MsvcVer = "14.44",
    [string]$RocmPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } else { 'C:\Program Files\AMD\ROCm\7.1' })
)

$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $proj 'build'
New-Item -ItemType Directory -Force -Path $build | Out-Null

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsInstall = $null
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
}
if (-not $vsInstall) {
    throw "Visual Studio C++ Build Tools not found via vswhere.exe"
}
$vcvars = Join-Path $vsInstall 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at: $vcvars"
}
$vcvarsArgs = ""
if ($MsvcVer -and (Test-Path (Join-Path $vsInstall "VC\Tools\MSVC\$MsvcVer*"))) {
    $vcvarsArgs = "-vcvars_ver=$MsvcVer"
}

$rocmBin = Join-Path $RocmPath 'bin'
$rocmInc = Join-Path $RocmPath 'include'
$rocmLib = Join-Path $RocmPath 'lib'

Write-Host "=== Building sci_lg_cpu.dll, sci_lg_bench.exe, and sci_lg_gpu.dll ==="
Write-Host "VS: $vsInstall $vcvarsArgs | ROCm: $RocmPath"

$cmdScript = @"
@echo off
call "$vcvars" $vcvarsArgs >nul 2>&1
if errorlevel 1 exit /b 1
set "PATH=$rocmBin;%PATH%"

echo [1/3] Compiling build\sci_lg_cpu.dll (Zen 4 AVX-512 + VNNI)...
"$rocmBin\clang++.exe" -std=c++20 -O3 -DNDEBUG -march=znver4 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mfma -shared ^
  -I"$proj\include" ^
  "$proj\src\sci_lg_model.cpp" ^
  "$proj\src\sci_lg_kernels.cpp" ^
  "$proj\src\sci_lg_transitions.cpp" ^
  "$proj\src\sci_lg_engine.cpp" ^
  -o "$build\sci_lg_cpu.dll" ^
  -Wl,/IMPLIB:"$build\sci_lg_cpu.lib"
if errorlevel 1 exit /b 1

echo [2/3] Compiling build\sci_lg_bench.exe...
"$rocmBin\clang++.exe" -std=c++20 -O3 -DNDEBUG -march=znver4 ^
  -I"$proj\include" ^
  "$proj\src\sci_lg_bench.cpp" ^
  "$build\sci_lg_cpu.lib" ^
  -o "$build\sci_lg_bench.exe"
if errorlevel 1 exit /b 1

echo [3/3] Compiling build\sci_lg_gpu.dll (AMD RX 7900 XTX gfx1100 ROCm)...
"$rocmBin\clang++.exe" -x hip -std=c++17 -O3 -DNDEBUG --offload-arch=gfx1100 --rocm-path="$RocmPath" -shared ^
  -D__HIP_PLATFORM_AMD__ -I"$proj\include" -I"$rocmInc" ^
  "$proj\src\sci_lg_gpu.hip" ^
  -L"$rocmLib" -lamdhip64 -lrocblas ^
  -o "$build\sci_lg_gpu.dll"
if errorlevel 1 exit /b 1

echo BUILD OK
"@

$batPath = Join-Path $build 'do_build.bat'
$cmdScript | Set-Content -Path $batPath -Encoding ASCII
cmd.exe /c "`"$batPath`""
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}
Get-Item "$build\sci_lg_cpu.dll","$build\sci_lg_gpu.dll","$build\sci_lg_bench.exe" | Select-Object Name, Length, LastWriteTime
