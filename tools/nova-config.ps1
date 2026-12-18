# Loads nova.config.json (written by Install-Nova.cmd) into $NovaConfig and the
# process environment. Dot-source it: . "$PSScriptRoot\nova-config.ps1"
# Every value can be overridden by the matching environment variable.
$NovaRoot = Split-Path -Parent $PSScriptRoot
$NovaConfigFile = if ($env:NOVA_CONFIG) { $env:NOVA_CONFIG } else { Join-Path $NovaRoot 'nova.config.json' }
$raw = $null
if (Test-Path -LiteralPath $NovaConfigFile) {
    try { $raw = Get-Content -LiteralPath $NovaConfigFile -Raw -Encoding UTF8 | ConvertFrom-Json } catch {
        Write-Host "nova.config.json is not valid JSON: $($_.Exception.Message)" -ForegroundColor Red
    }
}
function Get-NovaSetting([string]$envName, [string]$key, [string]$default) {
    $v = [Environment]::GetEnvironmentVariable($envName)
    if ($v) { return $v }
    if ($raw -and $raw.PSObject.Properties[$key] -and $raw.$key) { return [string]$raw.$key }
    return $default
}
$modelsDir = Get-NovaSetting 'NOVA_MODELS_DIR' 'models_dir' (Join-Path $NovaRoot 'models')
$pyDefault = (Get-Command python.exe -All -ErrorAction SilentlyContinue | Where-Object { $_.Source -notmatch 'WindowsApps|msys|cygwin|mingw|ucrt64' } | Select-Object -First 1).Source
if (-not $pyDefault) { $pyDefault = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" }
$NovaConfig = [pscustomobject]@{
    configured   = [bool]$raw
    models_dir   = $modelsDir
    python       = Get-NovaSetting 'NOVA_PYTHON' 'python' $pyDefault
    uv           = Get-NovaSetting 'NOVA_UV' 'uv' ((Get-Command uv.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source)
    text_model   = Get-NovaSetting 'NOVA_MODEL' 'text_model' (Join-Path $modelsDir 'Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf')
    dflash_model = Get-NovaSetting 'NOVA_DFLASH_MODEL' 'dflash_model' (Join-Path $modelsDir 'Qwen4-35B-A3B-Dflash2\model.safetensors')
    image_model  = Get-NovaSetting 'QWEN_IMAGE_ROOT' 'image_model' (Join-Path $modelsDir 'Qwen-Image-2.1-Uncensored-Omni-BF16')
    video_model  = Get-NovaSetting 'WAN_ROOT' 'video_model' (Join-Path $modelsDir 'Wan2.2-I2V-A14B-Uncensored')
    engine_dir   = Get-NovaSetting 'NOVA_ENGINE_DIR' 'engine_dir' (Join-Path $NovaRoot 'target\engine')
}
$env:NOVA_HOME = $NovaRoot
$env:NOVA_MODELS_DIR = $NovaConfig.models_dir
$env:NOVA_PYTHON = $NovaConfig.python
$env:QWEN_IMAGE_ROOT = $NovaConfig.image_model
$env:WAN_ROOT = $NovaConfig.video_model
if ($NovaConfig.uv) {
    $env:NOVA_UV = $NovaConfig.uv
    $uvDir = Split-Path -Parent $NovaConfig.uv
    if (($env:PATH -split ';') -notcontains $uvDir) { $env:PATH = "$uvDir;$env:PATH" }
}
