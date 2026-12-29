param(
    [string]$MsvcVer = "14.44",
    [string]$RocmPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } else { 'C:\Program Files\AMD\ROCm\7.1' }),
    [ValidateSet("Auto", "ROCm", "CUDA", "CPU")]
    [string]$Backend = "Auto",
    [ValidatePattern('^(native|sm_[0-9]+)$')]
    [string]$CudaArch = "native"
)

$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $proj 'build'
$tp = Join-Path $proj 'third_party'
$pcreSrc = Join-Path $tp 'pcre2-10.44\src'
$pcreBuild = Join-Path $build 'pcre2'
New-Item -ItemType Directory -Force -Path $build, $tp, $pcreBuild | Out-Null

# Ensure PCRE2 10.44 source is available (Route A exact regex tokenizer)
if (-not (Test-Path "$pcreSrc\pcre2.h.generic")) {
    Write-Host "[0/4] Downloading PCRE2 10.44..."
    $tar = Join-Path $tp 'pcre2-10.44.tar.gz'
    curl.exe -fsSL --connect-timeout 15 --max-time 120 -o $tar "https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.44/pcre2-10.44.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw "PCRE2 download failed. You can also unpack pcre2-10.44 under third_party." }
    tar.exe -xzf $tar -C $tp
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract the PCRE2 archive" }
    Remove-Item -LiteralPath $tar -Force
}
if (-not (Test-Path "$pcreBuild\pcre2.h")) {
    Copy-Item "$pcreSrc\pcre2.h.generic" "$pcreBuild\pcre2.h" -Force
}
if (-not (Test-Path "$pcreBuild\pcre2_chartables.c")) {
    Copy-Item "$pcreSrc\pcre2_chartables.c.dist" "$pcreBuild\pcre2_chartables.c" -Force
}
if (-not (Test-Path "$pcreBuild\config.h")) {
    @"
#define HAVE_STDINT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_MEMMOVE 1
#define HAVE_STRERROR 1
#define HAVE_WINDOWS_H 1
#define PCRE2_EXPORT
#define SUPPORT_PCRE2_8 1
#define SUPPORT_UNICODE 1
#define SUPPORT_JIT 1
#define LINK_SIZE 2
#define HEAP_LIMIT 20000000
#define MATCH_LIMIT 10000000
#define MATCH_LIMIT_DEPTH 10000000
#define MAX_NAME_COUNT 10000
#define MAX_NAME_SIZE 128
#define MAX_VARLOOKBEHIND 255
#define NEWLINE_DEFAULT 2
#define PARENS_NEST_LIMIT 250
#define PCRE2GREP_BUFSIZE 20480
#define PCRE2GREP_MAX_BUFSIZE 1048576
"@ | Set-Content -Path "$pcreBuild\config.h" -Encoding ASCII
}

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
$nvcc = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH 'bin\nvcc.exe' }
if (-not $nvcc -or -not (Test-Path -LiteralPath $nvcc)) {
    $nvcc = (Get-Command nvcc.exe -ErrorAction SilentlyContinue).Source
}
if ($Backend -eq 'Auto') {
    if (Test-Path -LiteralPath "$rocmBin\clang++.exe") { $Backend = 'ROCm' }
    elseif ($nvcc) { $Backend = 'CUDA' }
    else { $Backend = 'CPU' }
}
if ($Backend -eq 'CUDA' -and -not $nvcc) {
    throw "CUDA build requested. Install the CUDA Toolkit or set CUDA_PATH to its root."
}

$pcreFiles = @(
    "pcre2_auto_possess.c", "pcre2_chkdint.c", "pcre2_compile.c", "pcre2_config.c",
    "pcre2_context.c", "pcre2_convert.c", "pcre2_dfa_match.c", "pcre2_error.c",
    "pcre2_extuni.c", "pcre2_find_bracket.c", "pcre2_jit_compile.c", "pcre2_maketables.c",
    "pcre2_match.c", "pcre2_match_data.c", "pcre2_newline.c", "pcre2_ord2utf.c",
    "pcre2_pattern_info.c", "pcre2_script_run.c", "pcre2_serialize.c", "pcre2_string_utils.c",
    "pcre2_study.c", "pcre2_substitute.c", "pcre2_substring.c", "pcre2_tables.c",
    "pcre2_ucd.c", "pcre2_valid_utf.c", "pcre2_xclass.c"
)

if ($Backend -ne 'ROCm') {
    # The native CPU library and both clients are shared by CPU and CUDA builds.
    # Use MSVC directly so these builds do not need clang or the ROCm SDK.
    function Invoke-SciLgBuildTool([string]$Tool, [string[]]$Options) {
        & $Tool @Options
        if ($LASTEXITCODE -ne 0) { throw "$Tool failed with exit code $LASTEXITCODE" }
    }
    $originalEnv = @{}
    Push-Location -LiteralPath $build
    try {
        $vars = & $env:ComSpec /d /s /c "call `"$vcvars`" $vcvarsArgs >nul && set"
        if ($LASTEXITCODE -ne 0) { throw "vcvars64 failed to initialize the compiler" }
        foreach ($line in $vars) {
            if ($line -match '^([^=]+)=(.*)$') {
                $key = $Matches[1]
                $originalEnv[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
                [Environment]::SetEnvironmentVariable($key, $Matches[2], 'Process')
            }
        }
        Write-Host "MSVC $MsvcVer | $Backend | $build"
        $pcreLib = "$pcreBuild\pcre2_msvc.lib"
        $base = @('/nologo','/MD','/O2','/DNDEBUG','/D_CRT_SECURE_NO_WARNINGS','/MP8','/c',"/I$pcreBuild")
        if (-not (Test-Path -LiteralPath $pcreLib)) {
            $sources = @($pcreFiles | ForEach-Object { Join-Path $pcreSrc $_ }) + "$pcreBuild\pcre2_chartables.c"
            $objects = @($sources | ForEach-Object { Join-Path $pcreBuild ([IO.Path]::GetFileNameWithoutExtension($_) + '.obj') })
            Invoke-SciLgBuildTool cl.exe ($base + @('/DHAVE_CONFIG_H','/DPCRE2_STATIC','/DPCRE2_CODE_UNIT_WIDTH=8',"/I$pcreSrc","/Fo$pcreBuild/") + $sources)
            Invoke-SciLgBuildTool lib.exe (@('/nologo',"/out:$pcreLib") + $objects)
        }
        $parts = @('model','kernels','transitions','tok_common','tok_pcre2','tok_fast','engine')
        $sources = @(($parts + 'cli' + 'bench') | ForEach-Object { "$proj\src\sci_lg_$_.cpp" })
        $objects = @($parts | ForEach-Object { "sci_lg_$_.obj" })
        Invoke-SciLgBuildTool cl.exe ($base + @('/utf-8','/std:c++20','/EHsc','/arch:AVX512',"/I$proj\include") + $sources)
        Invoke-SciLgBuildTool link.exe (@('/nologo','/dll','/out:sci_lg_cpu.dll',$pcreLib) + $objects)
        Invoke-SciLgBuildTool link.exe @('/nologo','/out:sci_lg.exe','sci_lg_cli.obj','sci_lg_cpu.lib','shell32.lib')
        Invoke-SciLgBuildTool link.exe @('/nologo','/out:sci_lg_bench.exe','sci_lg_bench.obj','sci_lg_cpu.lib')
        if ($Backend -eq 'CUDA') {
            Invoke-SciLgBuildTool $nvcc @('-std=c++17','-O3',"-arch=$CudaArch",'--cudart=static','--shared',
                '--fmad=false','--ftz=false','--prec-div=true','--prec-sqrt=true','-Xcompiler=/utf-8',
                "-I$proj\include","$proj\src\sci_lg_cuda.cu",'-o','sci_lg_cuda.dll')
        }
    } finally {
        Pop-Location
        foreach ($key in $originalEnv.Keys) {
            [Environment]::SetEnvironmentVariable($key, $originalEnv[$key], 'Process')
        }
    }
    Write-Host 'BUILD OK'
    return
}

$pcreCompileCmds = ""
if (-not (Test-Path "$build\pcre2_8.lib")) {
    $objs = @()
    foreach ($f in $pcreFiles) {
        $obj = "$pcreBuild\$($f -replace '\.c$','.obj')"
        $objs += "`"$obj`""
        $pcreCompileCmds += "`"$rocmBin\clang.exe`" -O3 -DNDEBUG -march=znver4 -DHAVE_CONFIG_H -DPCRE2_STATIC -DPCRE2_CODE_UNIT_WIDTH=8 -D_CRT_SECURE_NO_WARNINGS -I`"$pcreBuild`" -I`"$pcreSrc`" -c `"$pcreSrc\$f`" -o `"$obj`"`r`nif errorlevel 1 exit /b 1`r`n"
    }
    $ctObj = "$pcreBuild\pcre2_chartables.obj"
    $objs += "`"$ctObj`""
    $pcreCompileCmds += "`"$rocmBin\clang.exe`" -O3 -DNDEBUG -march=znver4 -DHAVE_CONFIG_H -DPCRE2_STATIC -DPCRE2_CODE_UNIT_WIDTH=8 -D_CRT_SECURE_NO_WARNINGS -I`"$pcreBuild`" -I`"$pcreSrc`" -c `"$pcreBuild\pcre2_chartables.c`" -o `"$ctObj`"`r`nif errorlevel 1 exit /b 1`r`n"
    $pcreCompileCmds += "`"$rocmBin\llvm-ar.exe`" rcs `"$build\pcre2_8.lib`" $($objs -join ' ')`r`nif errorlevel 1 exit /b 1`r`n"
}

Write-Host "=== Building PCRE2-JIT + sci_lg_cpu.dll + sci_lg_bench.exe + sci_lg.exe + sci_lg_gpu.dll ==="
Write-Host "VS: $vsInstall $vcvarsArgs | ROCm: $RocmPath"

$cmdScript = @"
@echo off
call "$vcvars" $vcvarsArgs >nul 2>&1
if errorlevel 1 exit /b 1
set "PATH=$rocmBin;%PATH%"

echo [0/4] Building static PCRE2 10.44 (JIT + Unicode)...
$pcreCompileCmds

echo [1/4] Compiling build\sci_lg_cpu.dll (Zen 4 AVX-512 + VNNI + PCRE2-JIT + Fast FSM)...
"$rocmBin\clang++.exe" -std=c++20 -O3 -DNDEBUG -march=znver4 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vnni -mfma -shared ^
  -I"$proj\include" -I"$pcreBuild" ^
  "$proj\src\sci_lg_model.cpp" ^
  "$proj\src\sci_lg_kernels.cpp" ^
  "$proj\src\sci_lg_transitions.cpp" ^
  "$proj\src\sci_lg_tok_common.cpp" ^
  "$proj\src\sci_lg_tok_pcre2.cpp" ^
  "$proj\src\sci_lg_tok_fast.cpp" ^
  "$proj\src\sci_lg_engine.cpp" ^
  "$build\pcre2_8.lib" ^
  -o "$build\sci_lg_cpu.dll" ^
  -Wl,/IMPLIB:"$build\sci_lg_cpu.lib"
if errorlevel 1 exit /b 1

echo [2/4] Compiling build\sci_lg_bench.exe...
"$rocmBin\clang++.exe" -std=c++20 -O3 -DNDEBUG -march=znver4 ^
  -I"$proj\include" ^
  "$proj\src\sci_lg_bench.cpp" ^
  "$build\sci_lg_cpu.lib" ^
  -o "$build\sci_lg_bench.exe"
if errorlevel 1 exit /b 1

echo [3/4] Compiling build\sci_lg.exe (Zero-Python standalone CLI)...
"$rocmBin\clang++.exe" -std=c++20 -O3 -DNDEBUG -march=znver4 ^
  -I"$proj\include" ^
  "$proj\src\sci_lg_cli.cpp" ^
  "$build\sci_lg_cpu.lib" ^
  -lshell32 ^
  -o "$build\sci_lg.exe"
if errorlevel 1 exit /b 1

echo [4/4] Compiling build\sci_lg_gpu.dll (AMD RDNA2/RDNA3/RDNA4 ROCm)...
"$rocmBin\clang++.exe" -x hip -std=c++17 -O3 -DNDEBUG ^
  --offload-arch=gfx1030 --offload-arch=gfx1100 --offload-arch=gfx1101 --offload-arch=gfx1102 ^
  --offload-arch=gfx1200 --offload-arch=gfx1201 ^
  --rocm-path="$RocmPath" -shared ^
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
Get-Item "$build\sci_lg.exe","$build\sci_lg_cpu.dll","$build\sci_lg_gpu.dll","$build\sci_lg_bench.exe" | Select-Object Name, Length, LastWriteTime
