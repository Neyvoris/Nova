# Shared by Start-Nova, Stop-Nova and Nova-Diagnostics.
$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$Root = Split-Path -Parent $PSScriptRoot
$Port = if ($env:NOVA_CHAT_PORT) { [int]$env:NOVA_CHAT_PORT } else { 18790 }
$Url = "http://127.0.0.1:$Port"
. "$PSScriptRoot\nova-config.ps1"
$Python = $NovaConfig.python
$Model = $NovaConfig.text_model
$DFlash = $NovaConfig.dflash_model
$ChatLog = "$Root\chat\nova_chat.log"
$LifeLog = if ($env:NOVA_LIFECYCLE_LOG) { $env:NOVA_LIFECYCLE_LOG } else { "$Root\chat\logs\lifecycle.log" }
function Get-NovaJson($path) {
    try { Invoke-RestMethod "$Url$path" -TimeoutSec 5 } catch { $null }
}
function Get-NovaEngines { @(Get-CimInstance Win32_Process -Filter "Name='nova_serve.exe'" | Where-Object { $_.ExecutablePath -like "$Root\*" }) }
function Get-NovaBridges { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*nova_chat.py*' }) }
function Test-NovaPort { [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) }
