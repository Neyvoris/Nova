# Nova installer: checks this PC, asks where your models are, writes nova.config.json and builds the engine.
#
#   Install-Nova.cmd                              interactive (asks for the models folder)
#   Install-Nova.cmd -ModelsDir D:\Models         no question about the folder
#   Install-Nova.cmd -ModelsDir D:\Models -Yes    no questions at all (build included)
#   Install-Nova.cmd -DryRun                      checks + config only: no pip, no build
#   Install-Nova.cmd -CheckOnly                   checks only, writes nothing
#
# It never downloads or loads a model and never starts Nova.
param(
    [string]$ModelsDir,
    [switch]$Yes,
    [switch]$DryRun,
    [switch]$CheckOnly,
    [switch]$SkipBuild,
    [switch]$Cpu,
    [string]$ConfigPath
)
# Continue: native tools write to stderr on normal failures (PowerShell 5.1 would stop on them).
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$Root = Split-Path -Parent $PSScriptRoot
if (-not $ConfigPath) { $ConfigPath = Join-Path $Root 'nova.config.json' }
$Interactive = -not $Yes -and [Environment]::UserInteractive -and -not $env:NOVA_INSTALL_NONINTERACTIVE

# Minimum and recommended hardware (see README "Requirements").
$MinRamGB = 32; $MinVramGB = 8; $MinComputeCap = [version]'8.0'; $MinDriverCuda = [version]'12.1'

$results = New-Object System.Collections.Generic.List[object]
function Add-Result([string]$area, [string]$state, [string]$detail) {
    $results.Add([pscustomobject]@{ Area = $area; State = $state; Detail = $detail })
    $color = switch ($state) { 'OK' { 'Green' } 'WARN' { 'Yellow' } 'MISSING' { 'Yellow' } 'FAIL' { 'Red' } default { 'Gray' } }
    Write-Host ('  [{0,-7}] {1,-28} {2}' -f $state, $area, $detail) -ForegroundColor $color
}
function Ask([string]$question, [bool]$default = $true) {
    if (-not $Interactive) { return $default }
    $hint = if ($default) { '[Y/n]' } else { '[y/N]' }
    $a = Read-Host "$question $hint"
    if (-not $a) { return $default }
    return $a -match '^(y|yes|д|да)$'
}
function Get-ToolVersion([string]$exe, [string[]]$arguments) {
    try { (& $exe @arguments 2>&1 | Out-String).Trim() } catch { '' }
}

Write-Host ''
Write-Host 'Nova installer' -ForegroundColor Cyan
Write-Host "Folder: $Root"
if ($DryRun) { Write-Host 'DRY RUN: nothing is installed or built.' -ForegroundColor Yellow }
Write-Host ''

# ---------------------------------------------------------------- system
Write-Host 'System' -ForegroundColor Cyan
$os = Get-CimInstance Win32_OperatingSystem
$build = [int]$os.BuildNumber
if (-not [Environment]::Is64BitOperatingSystem) { Add-Result 'Windows' 'FAIL' "$($os.Caption) is 32-bit; Nova needs Windows 10/11 x64" }
elseif ($build -lt 19041) { Add-Result 'Windows' 'FAIL' "$($os.Caption) build $build; Nova needs Windows 10 2004 (19041) or newer" }
else { Add-Result 'Windows' 'OK' "$($os.Caption) build $build" }

$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
if ($ramGB -ge $MinRamGB - 1) { Add-Result 'RAM' 'OK' "$ramGB GB" }
elseif ($ramGB -ge 16) { Add-Result 'RAM' 'WARN' "$ramGB GB: below the $MinRamGB GB minimum; the text model will run, but most experts come from the SSD (slow), and video will not fit" }
else { Add-Result 'RAM' 'FAIL' "$ramGB GB: Nova needs at least $MinRamGB GB" }

$proc = Get-CimInstance Win32_Processor | Select-Object -First 1
$hasAvx2 = $true
try {
    Add-Type -Namespace NovaInst -Name Cpu -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint f);' -ErrorAction SilentlyContinue
    $hasAvx2 = [NovaInst.Cpu]::IsProcessorFeaturePresent(40)  # PF_AVX2_INSTRUCTIONS_AVAILABLE
} catch {}
Add-Result 'CPU' $(if ($hasAvx2) { 'OK' } else { 'WARN' }) "$($proc.Name.Trim()), $($proc.NumberOfLogicalProcessors) threads$(if (-not $hasAvx2) { ', no AVX2 (CPU paths will be slow)' })"

# ---------------------------------------------------------------- GPU
Write-Host ''
Write-Host 'GPU' -ForegroundColor Cyan
$gpu = $null; $cc = $null; $driverCuda = $null
$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if (-not $smi -and (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe")) { $smi = Get-Item "$env:SystemRoot\System32\nvidia-smi.exe" }
if ($smi) {
    $line = & $smi.Source --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($line) {
        $p = $line -split ',\s*'
        $gpu = [pscustomobject]@{ Name = $p[0]; VramGB = [math]::Round([double]$p[1] / 1024, 1); Cap = $p[2]; Driver = $p[3] }
        try { $cc = [version]$gpu.Cap } catch {}
        $hdr = (& $smi.Source 2>$null | Select-String 'CUDA (?:UMD )?Version:\s*([\d.]+)' | Select-Object -First 1)
        if ($hdr) { $driverCuda = [version]$hdr.Matches[0].Groups[1].Value }
    }
}
if (-not $gpu) {
    Add-Result 'NVIDIA GPU' 'FAIL' 'not found (nvidia-smi). Nova needs an NVIDIA GPU with an up-to-date driver; a CPU-only build works for tests only.'
} else {
    if ($cc -and $cc -lt $MinComputeCap) { Add-Result 'NVIDIA GPU' 'FAIL' "$($gpu.Name), compute capability $($gpu.Cap): Nova needs $MinComputeCap+ (RTX 30 series or newer)" }
    else { Add-Result 'NVIDIA GPU' 'OK' "$($gpu.Name), compute capability $($gpu.Cap)" }
    if ($gpu.VramGB -lt $MinVramGB - 0.5) { Add-Result 'VRAM' 'FAIL' "$($gpu.VramGB) GB: Nova needs at least $MinVramGB GB" }
    else { Add-Result 'VRAM' 'OK' "$($gpu.VramGB) GB" }
    if ($driverCuda -and $driverCuda -lt $MinDriverCuda) { Add-Result 'GPU driver' 'FAIL' "$($gpu.Driver) supports CUDA $driverCuda; update the NVIDIA driver (needs CUDA $MinDriverCuda+)" }
    else { Add-Result 'GPU driver' 'OK' "$($gpu.Driver)$(if ($driverCuda) { ", CUDA $driverCuda" })" }
}

# ---------------------------------------------------------------- tools
Write-Host ''
Write-Host 'Build tools and runtimes' -ForegroundColor Cyan
# Rust
$cargo = Get-Command cargo.exe -ErrorAction SilentlyContinue
if (-not $cargo -and (Test-Path "$env:USERPROFILE\.cargo\bin\cargo.exe")) { $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"; $cargo = Get-Command cargo.exe -ErrorAction SilentlyContinue }
if ($cargo) {
    $rv = Get-ToolVersion 'rustc.exe' @('-vV')
    $host_ = if ($rv -match 'host:\s*(\S+)') { $Matches[1] } else { '?' }
    if ($host_ -ne 'x86_64-pc-windows-msvc') { Add-Result 'Rust' 'FAIL' "host $host_; install the x86_64-pc-windows-msvc toolchain (rustup default stable-x86_64-pc-windows-msvc)" }
    else { Add-Result 'Rust' 'OK' ((Get-ToolVersion 'cargo.exe' @('--version'))) }
} else { Add-Result 'Rust' 'MISSING' 'install from https://rustup.rs (default options), then run this installer again' }

# CUDA Toolkit
$cudaPath = $null; $cudaVer = $null
$cands = @()
if ($env:CUDA_PATH) { $cands += $env:CUDA_PATH }
$cands += Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -ErrorAction SilentlyContinue | Sort-Object { try { [version]($_.Name.TrimStart('v')) } catch { [version]'0.0' } } -Descending | ForEach-Object FullName
foreach ($c in $cands) {
    if ($c -and (Test-Path (Join-Path $c 'bin\nvcc.exe'))) {
        $v = Get-ToolVersion (Join-Path $c 'bin\nvcc.exe') @('--version')
        if ($v -match 'release (\d+\.\d+)') { $ver = [version]$Matches[1]; if ($ver.Major -ge 12) { $cudaPath = $c; $cudaVer = $ver; break } }
    }
}
$cudaArch = $null; $nvccFlags = ''
if ($Cpu) { Add-Result 'CUDA Toolkit' 'INFO' 'skipped (-Cpu build)' }
elseif ($cudaPath) {
    Add-Result 'CUDA Toolkit' 'OK' "$cudaVer at $cudaPath"
    if ($driverCuda -and $cudaVer -gt $driverCuda) { Add-Result 'CUDA vs driver' 'WARN' "toolkit $cudaVer is newer than the driver's CUDA $driverCuda; update the driver or the engine will not start" }
    if ($cc) {
        $want = "sm_$($cc.Major)$($cc.Minor)"
        $codes = (Get-ToolVersion (Join-Path $cudaPath 'bin\nvcc.exe') @('--list-gpu-code')) -split '\s+'
        $archs = (Get-ToolVersion (Join-Path $cudaPath 'bin\nvcc.exe') @('--list-gpu-arch')) -split '\s+'
        if ($codes -contains $want) { $cudaArch = $want }
        else {
            # Newer GPU than the toolkit knows: embed PTX for the highest arch <= the GPU; the driver JIT-compiles it.
            $best = $archs | Where-Object { $_ -match '^compute_(\d+)$' -and [int]$Matches[1] -le ($cc.Major * 10 + $cc.Minor) -and [int]$Matches[1] -ge 80 } |
                Sort-Object { [int]($_ -replace 'compute_', '') } | Select-Object -Last 1
            $cudaArch = if ($best) { $best } else { 'compute_80' }
            Add-Result 'CUDA arch' 'WARN' "CUDA $cudaVer has no $want; building PTX $cudaArch (first start JIT-compiles, a newer toolkit is better)"
        }
        if ($cudaArch -eq $want) { Add-Result 'CUDA arch' 'OK' $cudaArch }
    } else { $cudaArch = 'sm_89' }
} else { Add-Result 'CUDA Toolkit' 'MISSING' 'install CUDA Toolkit 12.x from https://developer.nvidia.com/cuda-downloads (tested 12.1)' }

# MSVC (Visual Studio or Build Tools)
$vcvars = $null; $vcver = ''
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPaths = @()
if (Test-Path $vswhere) { $vsPaths = & $vswhere -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null }
foreach ($vs in $vsPaths) {
    $bat = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $bat)) { continue }
    $toolsets = Get-ChildItem (Join-Path $vs 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue | ForEach-Object { try { [version]$_.Name } catch {} } | Where-Object { $_ } | Sort-Object
    if (-not $toolsets) { continue }
    $vcvars = $bat
    if ($cudaVer -and -not $Cpu) {
        # nvcc accepts only MSVC versions it knows: CUDA < 12.4 -> 14.3x (VS 2022 before 17.10), CUDA < 13 -> up to 14.4x.
        $limit = if ($cudaVer -lt [version]'12.4') { [version]'14.40' } elseif ($cudaVer.Major -lt 13) { [version]'14.50' } else { [version]'99.0' }
        $fit = $toolsets | Where-Object { $_ -lt $limit } | Select-Object -Last 1
        if ($fit) { if ($fit -ne ($toolsets | Select-Object -Last 1)) { $vcver = "$($fit.Major).$($fit.Minor)" }; break }
    } else { break }
}
if (-not $vcvars) { Add-Result 'MSVC C++ tools' 'MISSING' "install Visual Studio Build Tools with 'Desktop development with C++' (https://visualstudio.microsoft.com/downloads/)" }
else {
    $note = if ($vcver) { "toolset $vcver (picked for CUDA $cudaVer)" } else { 'default toolset' }
    if ($cudaVer -and -not $Cpu -and -not $fit) {
        $nvccFlags = '-allow-unsupported-compiler'
        Add-Result 'MSVC C++ tools' 'WARN' "no MSVC toolset that CUDA $cudaVer officially supports; building with -allow-unsupported-compiler (install the MSVC v14.3x toolset if the build fails)"
    } else { Add-Result 'MSVC C++ tools' 'OK' "$note, $vcvars" }
}

# Python
$python = $null
$pyCands = @()
if (Get-Command py.exe -ErrorAction SilentlyContinue) { foreach ($v in '3.12', '3.13', '3.14') { $x = (& py.exe "-$v" -c 'import sys; print(sys.executable)' 2>$null); if ($LASTEXITCODE -eq 0 -and $x) { $pyCands += $x.Trim() } } }
$pyCands += Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe", "$env:ProgramFiles\Python3*\python.exe" -ErrorAction SilentlyContinue | Sort-Object FullName | ForEach-Object FullName
# PATH last; skip the Store alias and MSYS2/Cygwin/MinGW Pythons (they cannot run the Windows-only bridge).
$pyCands += Get-Command python.exe -All -ErrorAction SilentlyContinue | Where-Object { $_.Source -notmatch 'WindowsApps|msys|cygwin|mingw|ucrt64' } | ForEach-Object Source
foreach ($c in $pyCands) {
    $v = Get-ToolVersion $c @('-c', 'import sys; print(sys.version_info[0], sys.version_info[1], sep=chr(46))')
    try { if ([version]$v -ge [version]'3.12') { $python = $c; break } } catch {}
}
if ($python) { Add-Result 'Python 3.12+' 'OK' $python }
else { Add-Result 'Python 3.12+' 'MISSING' 'install Python 3.12 from https://www.python.org/downloads/ (or: winget install Python.Python.3.12)' }

$pipNeeded = @()
if ($python) {
    foreach ($m in 'tokenizers', 'gguf', 'numpy') {
        & $python -c "import $m" 2>$null
        if ($LASTEXITCODE -ne 0) { $pipNeeded += $m }
    }
    if ($pipNeeded) { Add-Result 'Python packages' 'MISSING' "chat bridge needs: $($pipNeeded -join ', ')" }
    else { Add-Result 'Python packages' 'OK' 'tokenizers, gguf, numpy' }
}

# uv (image and video workers build their own environments with it)
$uv = (Get-Command uv.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $uv) { $uv = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_*\uv.exe", "$env:USERPROFILE\.local\bin\uv.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName }
if ($uv) { Add-Result 'uv (image/video)' 'OK' $uv }
else { Add-Result 'uv (image/video)' 'MISSING' 'optional, needed for image and video: winget install astral-sh.uv' }

$git = (Get-Command git.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if ($git) { Add-Result 'git (image/video)' 'OK' $git }
else { Add-Result 'git (image/video)' 'MISSING' 'optional, uv fetches the pinned diffusers from GitHub on the first image/video run: winget install Git.Git' }

$hermes = Test-Path "$env:LOCALAPPDATA\hermes"
Add-Result 'Hermes (optional)' $(if ($hermes) { 'OK' } else { 'INFO' }) $(if ($hermes) { 'found; run multimodal\Install-Nova-Hermes.cmd with Hermes closed to add the Nova plugins' } else { 'not installed (only needed for the Hermes agent integration)' })

# ---------------------------------------------------------------- models folder
Write-Host ''
Write-Host 'Models' -ForegroundColor Cyan
$old = $null
if (Test-Path -LiteralPath $ConfigPath) { try { $old = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json } catch {} }
if (-not $ModelsDir) {
    $suggest = if ($old -and $old.models_dir) { $old.models_dir } else { '' }
    if ($Interactive) {
        Write-Host 'Where are your models? Give the folder that contains, for example,'
        Write-Host '  Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf'
        while (-not $ModelsDir) {
            $prompt = if ($suggest) { "Models folder [$suggest]" } else { 'Models folder (e.g. D:\Models)' }
            $a = (Read-Host $prompt).Trim().Trim('"')
            if (-not $a) { $a = $suggest }
            if ($a -and (Test-Path -LiteralPath $a -PathType Container)) { $ModelsDir = (Resolve-Path -LiteralPath $a).Path }
            elseif ($a) { Write-Host "  Folder not found: $a" -ForegroundColor Red }
        }
    } elseif ($suggest) { $ModelsDir = $suggest }
}
if (-not $ModelsDir) { Add-Result 'Models folder' 'FAIL' 'not given: run Install-Nova.cmd -ModelsDir <folder>' }
elseif (-not (Test-Path -LiteralPath $ModelsDir -PathType Container)) { Add-Result 'Models folder' 'FAIL' "not found: $ModelsDir" }
else {
    $ModelsDir = (Resolve-Path -LiteralPath $ModelsDir).Path
    Add-Result 'Models folder' 'OK' $ModelsDir
}

function Find-First([string]$expected, [string]$pattern, [int]$depth = 2) {
    if ($expected -and (Test-Path -LiteralPath $expected)) { return $expected }
    if (-not $ModelsDir -or -not (Test-Path -LiteralPath $ModelsDir)) { return $null }
    Get-ChildItem -LiteralPath $ModelsDir -Recurse -Depth $depth -Filter $pattern -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}
$md = if ($ModelsDir) { $ModelsDir } else { '' }
$textModel = Find-First (Join-Path $md 'Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf') '*Qwen4*35B*A3B*Q8_0*.gguf'
$dflash = Find-First (Join-Path $md 'Qwen4-35B-A3B-Dflash2\model.safetensors') 'model.safetensors' 0
if ($dflash -and $dflash -notlike '*Dflash*') { $dflash = $null }
$imageDir = Join-Path $md 'Qwen-Image-2.1-Uncensored-Omni-BF16'
$videoDir = Join-Path $md 'Wan2.2-I2V-A14B-Uncensored'
if ($textModel) {
    $gb = [math]::Round((Get-Item -LiteralPath $textModel).Length / 1GB, 1)
    Add-Result 'Text: Qwen4-35B-A3B Q8_0' 'OK' "$textModel ($gb GB)"
} else { Add-Result 'Text: Qwen4-35B-A3B Q8_0' 'MISSING' "expected $(Join-Path $md 'Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf')" }
Add-Result 'Draft: DFlash 2 (optional)' $(if ($dflash) { 'OK' } else { 'INFO' }) $(if ($dflash) { $dflash } else { 'not found; modes dflash/auto need Qwen4-35B-A3B-Dflash2\model.safetensors' })
Add-Result 'Image: Qwen Image 2.1' $(if (Test-Path (Join-Path $imageDir 'model_index.json')) { 'OK' } else { 'INFO' }) $(if (Test-Path (Join-Path $imageDir 'model_index.json')) { $imageDir } else { "optional; expected $imageDir" })
$wanOk = (Test-Path (Join-Path $videoDir 'Wan2.2_I2V_High_R1.safetensors')) -and (Test-Path (Join-Path $videoDir 'Wan2.2_I2V_Low_R1.safetensors'))
Add-Result 'Video: Wan 2.2 I2V A14B' $(if ($wanOk) { 'OK' } else { 'INFO' }) $(if ($wanOk) { $videoDir } else { "optional; expected $videoDir" })
if ($textModel) {
    $drive = (Get-Item -LiteralPath $textModel).PSDrive
    if ($drive -and $drive.Free) { Add-Result 'Model drive free space' 'INFO' ('{0:N0} GB free on {1}:' -f ($drive.Free / 1GB), $drive.Name) }
    try {
        $disk = Get-Partition -DriveLetter $drive.Name -ErrorAction Stop | Get-Disk -ErrorAction Stop | Select-Object -First 1
        if ($disk) {
            $bus = [string]$disk.BusType
            if ($bus -eq 'NVMe') { Add-Result 'Model drive' 'OK' "$($disk.FriendlyName), NVMe" }
            elseif ($bus -in 'SATA', 'SAS', 'ATA', 'USB', 'SD', 'MMC', '1394') { Add-Result 'Model drive' 'WARN' "$($disk.FriendlyName), $($bus): an NVMe SSD is strongly recommended, experts are streamed from it" }
            else { Add-Result 'Model drive' 'INFO' "bus type '$bus' (Storage Spaces/RAID): make sure the model is on an NVMe SSD" }
        }
    } catch {}
}

# ---------------------------------------------------------------- write config
$config = [ordered]@{
    '$comment'   = 'Written by Install-Nova.cmd. Paths for this PC only; this file is not committed (.gitignore).'
    models_dir   = $ModelsDir
    text_model   = if ($textModel) { $textModel } else { Join-Path $md 'Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf' }
    dflash_model = if ($dflash) { $dflash } else { Join-Path $md 'Qwen4-35B-A3B-Dflash2\model.safetensors' }
    image_model  = $imageDir
    video_model  = $videoDir
    python       = $python
    uv           = $uv
    engine_dir   = Join-Path $Root 'target\engine'
    cuda_path    = $cudaPath
    cuda_arch    = $cudaArch
    nvcc_flags   = $nvccFlags
    vcvars       = $vcvars
    vcvars_ver   = $vcver
    gpu          = if ($gpu) { "$($gpu.Name), $($gpu.VramGB) GB, cc $($gpu.Cap)" } else { $null }
    written      = (Get-Date).ToString('s')
}
Write-Host ''
$fails = @($results | Where-Object State -eq 'FAIL')
if ($CheckOnly) { Write-Host 'Check only: nothing written.' -ForegroundColor Yellow }
elseif (-not $ModelsDir) { Write-Host 'No models folder: nova.config.json was not written.' -ForegroundColor Red }
else {
    $json = $config | ConvertTo-Json -Depth 3
    [IO.File]::WriteAllText($ConfigPath, $json, (New-Object Text.UTF8Encoding($false)))
    Write-Host "Saved $ConfigPath" -ForegroundColor Green
}

# ---------------------------------------------------------------- python packages, build
if (-not $CheckOnly -and -not $DryRun -and $python -and $pipNeeded) {
    if (Ask "Install the Python packages ($($pipNeeded -join ', ')) with pip now?") {
        & $python -m pip install --user @pipNeeded
        if ($LASTEXITCODE -ne 0) { Write-Host 'pip failed; install them yourself later.' -ForegroundColor Red }
    }
}
$canBuild = $cargo -and $vcvars -and ($Cpu -or $cudaPath)
if ($CheckOnly -or $DryRun -or $SkipBuild) { Write-Host 'Build skipped.' -ForegroundColor Yellow }
elseif (-not $canBuild) { Write-Host 'Build skipped: install the missing build tools above, then run Install-Nova.cmd again.' -ForegroundColor Yellow }
elseif (Ask 'Build the engine now? (10-20 minutes, needs no model)') {
    $buildArgs = @{}
    if ($Cpu) { $buildArgs.Cpu = $true }
    & "$PSScriptRoot\build-engine.ps1" @buildArgs
}

# ---------------------------------------------------------------- summary
Write-Host ''
$missing = @($results | Where-Object State -eq 'MISSING')
if ($fails) {
    Write-Host "Not ready. Fix: $(($fails | ForEach-Object Area) -join ', ')." -ForegroundColor Red
} elseif ($missing) {
    Write-Host "Almost ready. Still missing: $(($missing | ForEach-Object Area) -join ', ')." -ForegroundColor Yellow
} else {
    Write-Host 'All checks passed.' -ForegroundColor Green
}
Write-Host 'Next: Start-Nova.cmd (text chat), Start-Nova-Multimodal.cmd (text + image + video), Nova-Diagnostics.cmd.'
Write-Host 'Change the models folder any time: run Install-Nova.cmd again or edit nova.config.json.'
if ($fails) { exit 2 }
exit 0
