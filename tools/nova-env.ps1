# Writes "set" lines for nova.config.json to the file given as the first argument (used by nova-env.cmd).
param([Parameter(Mandatory)][string]$OutFile)
. "$PSScriptRoot\nova-config.ps1"
$lines = @('@echo off')
foreach ($k in 'NOVA_HOME', 'NOVA_MODELS_DIR', 'NOVA_PYTHON', 'QWEN_IMAGE_ROOT', 'WAN_ROOT', 'NOVA_UV') {
    $v = [Environment]::GetEnvironmentVariable($k)
    if ($v) { $lines += "set `"$k=$v`"" }
}
$lines += "set `"NOVA_MODEL=$($NovaConfig.text_model)`""
$lines += "set `"NOVA_DFLASH_MODEL=$($NovaConfig.dflash_model)`""
$lines += "set `"NOVA_CONFIGURED=$(if ($NovaConfig.configured) { '1' } else { '0' })`""
if ($NovaConfig.uv) { $lines += "set `"PATH=$(Split-Path -Parent $NovaConfig.uv);%PATH%`"" }
# OEM code page would mangle non-ASCII paths; launchers run chcp 65001, so write UTF-8 without BOM.
[IO.File]::WriteAllLines($OutFile, $lines, (New-Object Text.UTF8Encoding($false)))
