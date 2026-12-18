# Builds the Nova engine (nova_serve, long_context) and Nova Desktop from the vendored sources (offline).
#   tools\build-engine.ps1            CUDA build into target\engine (needs MSVC, CUDA Toolkit, Rust)
#   tools\build-engine.ps1 -Cpu       CPU-only build of the library, long_context and Nova Desktop (no chat engine)
#   tools\build-engine.ps1 -Check     cargo check only (compiles nothing to run)
# Settings come from nova.config.json (Install-Nova.cmd): cuda_path, cuda_arch, vcvars, vcvars_ver.
# This script never starts the engine or loads a model.
param([switch]$Cpu, [switch]$Check, [switch]$NoDesktop, [string]$TargetDir)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\nova-config.ps1"
$cfg = if (Test-Path -LiteralPath $NovaConfigFile) { Get-Content -LiteralPath $NovaConfigFile -Raw -Encoding UTF8 | ConvertFrom-Json } else { $null }
function Cfg($k) { if ($cfg -and $cfg.PSObject.Properties[$k]) { [string]$cfg.$k } else { '' } }
if (-not $TargetDir) { $TargetDir = $NovaConfig.engine_dir }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw 'cargo not found. Install Rust from https://rustup.rs (x86_64-pc-windows-msvc), then open a new window.' }

$vcvars = Cfg 'vcvars'
$vcver = Cfg 'vcvars_ver'
$cudaPath = if ($env:CUDA_PATH -and -not (Cfg 'cuda_path')) { $env:CUDA_PATH } else { Cfg 'cuda_path' }
$arch = if ($env:NOVA_CUDA_ARCH) { $env:NOVA_CUDA_ARCH } else { Cfg 'cuda_arch' }
$nvccFlags = Cfg 'nvcc_flags'
if (-not $Cpu) {
    if (-not $cudaPath -or -not (Test-Path (Join-Path $cudaPath 'bin\nvcc.exe'))) { throw "CUDA Toolkit not found (cuda_path='$cudaPath'). Install CUDA 12.x or run with -Cpu." }
    if (-not $arch) { $arch = 'sm_89' }
}
if (-not $vcvars -or -not (Test-Path -LiteralPath $vcvars)) { throw "vcvars64.bat not found ('$vcvars'). Install Visual Studio Build Tools with 'Desktop development with C++', then run Install-Nova.cmd again." }

$features = if ($Cpu) { '' } else { '--features cuda' }
$verb = if ($Check) { 'check' } else { 'build' }
$lines = @('@echo off')
$vcArg = if ($vcver) { " -vcvars_ver=$vcver" } else { '' }
$lines += "call `"$vcvars`"$vcArg >nul || exit /b 1"
if (-not $Cpu) {
    $lines += "set `"CUDA_PATH=$cudaPath`""
    $lines += "set `"PATH=$cudaPath\bin;%PATH%`""
    $lines += "set `"NOVA_CUDA_ARCH=$arch`""
    if ($nvccFlags) { $lines += "set `"NOVA_NVCC_FLAGS=$nvccFlags`"" }
}
$lines += "set `"CARGO_TARGET_DIR=$TargetDir`""
$lines += "cd /d `"$NovaRoot`""
# nova_serve (the chat engine) needs the CUDA backend; a CPU-only build has the library and long_context.
$examples = if ($Cpu) { '--example long_context' } else { '--example nova_serve --example long_context' }
$lines += "cargo $verb --release --offline --locked $examples $features || exit /b 1"
if (-not $NoDesktop) { $lines += "cargo $verb --release --offline --locked --bin nova-desktop || exit /b 1" }
$tmp = Join-Path $env:TEMP ("nova-build-" + [guid]::NewGuid().ToString('N').Substring(0, 8) + '.cmd')
[IO.File]::WriteAllLines($tmp, $lines, (New-Object Text.UTF8Encoding($false)))
Write-Host "Building Nova ($(if ($Cpu) { 'CPU only' } else { "CUDA $arch" })) into $TargetDir ..."
& cmd.exe /d /c "`"$tmp`""
$code = $LASTEXITCODE
Remove-Item $tmp -ErrorAction SilentlyContinue
if ($code -ne 0) { throw "cargo $verb failed with code $code (see the output above)." }
if (-not $Check -and -not $Cpu) {
    # nova_serve needs cudart64_12.dll at run time; copy it next to the exe so PATH does not matter.
    $dll = Get-ChildItem (Join-Path $cudaPath 'bin') -Filter 'cudart64_*.dll' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($dll) { Copy-Item $dll.FullName (Join-Path $TargetDir 'release\examples') -Force }
}
if ($Check) { Write-Host "cargo check passed." -ForegroundColor Green }
else { Write-Host "Done: $(Join-Path $TargetDir 'release\examples\nova_serve.exe')" -ForegroundColor Green }
