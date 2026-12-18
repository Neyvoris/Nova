# Nova multimodal orchestration: start | stop | diag
#   start [off|dflash|auto|...]  Qwen4 (Round 10.3, same modes as Start-Nova), Nova Monitor, multimodal controller
#   stop                          controller (cancels jobs, ends workers), then Qwen4 (saves the chat); monitor stays
#   diag [-Tests]                 status of every piece, model files, Hermes plugins; -Tests runs the model-free tests
param([ValidateSet('start', 'stop', 'diag')][string]$Action = 'start', [string]$Mode = 'off', [switch]$Tests)
. "$PSScriptRoot\nova-common.ps1"
$ErrorActionPreference = 'Continue'
$MM = "$Root\multimodal"
$Data = "$Root\outputs\multimodal"
$CtlUrl = 'http://127.0.0.1:18800'
$StopFlag = "$Data\STOP"
$HermesHome = "$env:LOCALAPPDATA\hermes"

function Get-Ctl($path) { try { Invoke-RestMethod "$CtlUrl$path" -TimeoutSec 4 } catch { $null } }
function Test-Listen($p) { [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
function Get-CtlProcs { @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*multimodal\controller.py*' -or $_.CommandLine -like '*run-controller.cmd*' }) }
function Get-HermesPython {
    $facts = "$HermesHome\installs"
    Get-ChildItem $facts -Recurse -Filter facts.json -ErrorAction SilentlyContinue | ForEach-Object {
        $env = (Get-Content $_.FullName -Raw | ConvertFrom-Json).packages.venv.environment
        if ($env -and (Test-Path "$env\Scripts\python.exe")) { "$env\Scripts\python.exe" }
    } | Select-Object -First 1
}
function Say($text, $color = 'Gray') { Write-Host $text -ForegroundColor $color }

if ($Action -eq 'start') {
    New-Item -ItemType Directory -Force $Data | Out-Null
    Remove-Item $StopFlag -ErrorAction SilentlyContinue

    if (-not (Test-Listen 8765)) {
        Say 'Starting Nova Monitor (http://127.0.0.1:8765)'
        Start-Process cmd.exe -ArgumentList '/c', "`"$Root\monitor\run-server.cmd`"" -WindowStyle Minimized
    }

    $health = Get-NovaJson '/health'
    if ($health) {
        Say "Qwen4 is already running ($($health.status))." Green
    } elseif (Test-Path "$Root\chat\NOVA_OFF") {
        Say 'chat\NOVA_OFF exists, so Qwen4 is not started. Image and video still work; delete NOVA_OFF to enable text.' Yellow
    } else {
        Say "Starting Qwen4 (mode $Mode) ..."
        $env:NOVA_NO_PAUSE = '1'
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\nova-start.ps1" $Mode
        if ($LASTEXITCODE -ne 0) { Say "Qwen4 did not start (code $LASTEXITCODE). The controller starts anyway." Yellow }
    }

    if (Get-Ctl '/v1/health') {
        Say 'Multimodal controller is already running.' Green
    } else {
        Say 'Starting the multimodal controller (http://127.0.0.1:18800)'
        Start-Process cmd.exe -ArgumentList '/c', "`"$MM\run-controller.cmd`"" -WindowStyle Minimized
        $deadline = (Get-Date).AddSeconds(30)
        while ((Get-Date) -lt $deadline -and -not (Get-Ctl '/v1/health')) { Start-Sleep -Milliseconds 500 }
        if (-not (Get-Ctl '/v1/health')) { Say "The controller did not answer. See $Data\logs\controller.log" Red; exit 1 }
    }
    $hp = Get-HermesPython
    if ($hp) {
        $check = & $hp "$MM\hermes\install_hermes.py" --check 2>&1 | Out-String
        if ($check -notmatch 'enabled True[\s\S]*enabled True') {
            Say 'Hermes plugins are not installed; installing them (config backup is kept).' Yellow
            & $hp "$MM\hermes\install_hermes.py"
        }
    }
    Say 'Nova multimodal is ready. Talk to Hermes as usual; media appears at http://127.0.0.1:18800/' Green
    Start-Process 'http://127.0.0.1:18800/'
    exit 0
}

if ($Action -eq 'stop') {
    New-Item -ItemType Directory -Force $Data | Out-Null
    Set-Content $StopFlag 'stop'
    if (Get-Ctl '/v1/health') {
        Say 'Stopping the controller (running jobs are cancelled, workers end) ...'
        try {
            Invoke-RestMethod "$CtlUrl/v1/shutdown" -Method Post -ContentType 'application/json' -Body '{"restore_text": false}' -TimeoutSec 10 | Out-Null
        } catch {}
        $deadline = (Get-Date).AddSeconds(40)
        while ((Get-Date) -lt $deadline -and (Get-Ctl '/v1/health')) { Start-Sleep -Milliseconds 500 }
    }
    foreach ($p in Get-CtlProcs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    $workers = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*multimodal\workers\*_worker.py*' })
    foreach ($w in $workers) { Say "Ending leftover worker PID $($w.ProcessId)"; & taskkill.exe /PID $w.ProcessId /T /F | Out-Null }
    Say 'Stopping Qwen4 (the open chat is saved) ...'
    $env:NOVA_NO_PAUSE = '1'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\nova-stop.ps1"
    Say 'Nova multimodal stopped. The monitor stays on.' Green
    exit 0
}

# ------------------------------------------------------------------ diag
$ok = $true
function Check($name, $good, $detail) {
    if ($good) { Say ("  [ok]   {0,-34} {1}" -f $name, $detail) Green } else { Say ("  [!!]   {0,-34} {1}" -f $name, $detail) Yellow; $script:ok = $false }
}
Say "`nNova multimodal diagnostics  $(Get-Date -Format 'yyyy-MM-dd HH:mm')" Cyan
Say "`nProcesses"
$h = Get-NovaJson '/health'
Check 'Qwen4 bridge :18790' ([bool]$h) $(if ($h) { "$($h.status) $($h.phase)" } elseif (Test-Path "$Root\chat\NOVA_OFF") { 'off (chat\NOVA_OFF)' } else { 'not running' })
$s = Get-Ctl '/v1/status'
Check 'Multimodal controller :18800' ([bool]$s) $(if ($s) { "GPU owner: $($s.owner); queue $($s.queue.Count); worker $(if ($s.worker) { $s.worker.kind } else { 'none' })" } else { 'not running' })
Check 'Nova Monitor :8765' (Test-Listen 8765) ''
if ($s -and $s.current) { Say "         current: $($s.current.kind) $($s.current.stage) step $($s.current.step)/$($s.current.steps) ETA $($s.current.eta) s" }

Say "`nGPU"
$g = & nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>$null
Check 'nvidia-smi' ([bool]$g) "$g"
& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null | Where-Object { $_ -notmatch 'N/A' } | ForEach-Object { Say "         $_" }

Say "`nTools"
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_*\uv.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName }
Check 'uv (worker environments)' ([bool]$uv) "$uv"
Check 'Python 3.12 (controller)' (Test-Path $Python) $Python

Say "`nModels (original files, sizes only; Wan-Check.cmd verifies SHA-256)"
$wan = $NovaConfig.video_model
foreach ($f in @(
        @("$wan\Wan2.2_I2V_High_R1.safetensors", 14548610448), @("$wan\Wan2.2_I2V_Low_R1.safetensors", 14548610448),
        @("$wan\_lightx2v\Wan2.2_LightX2V_high_n54vv.safetensors", 1245752600), @("$wan\_lightx2v\Wan2.2_LightX2V_low_n54vv.safetensors", 1245752600),
        @("$wan\diffusers\text_encoder\model-00001-of-00003.safetensors", 4935812536), @("$wan\diffusers\text_encoder\model-00002-of-00003.safetensors", 4983103192),
        @("$wan\diffusers\text_encoder\model-00003-of-00003.safetensors", 1442935480), @("$wan\diffusers\vae\diffusion_pytorch_model.safetensors", 507591892))) {
    $len = (Get-Item $f[0] -ErrorAction SilentlyContinue).Length
    Check (Split-Path $f[0] -Leaf) ($len -eq $f[1]) $(if ($len) { '{0:N2} of {1:N2} GB' -f ($len / 1GB), ($f[1] / 1GB) } else { 'missing' })
}
$qi = $NovaConfig.image_model
Check 'Qwen Image 2.1 Uncensored Omni' (Test-Path "$qi\model_index.json") $qi
Check 'Qwen Image Turbo LoRA' (Test-Path "$qi\_chatrlabs\chatrlabs-omni-turbo-4step-fp32.safetensors") ''
Check 'Qwen4 Q8 GGUF' (Test-Path $Model) $Model

Say "`nHermes"
$hp = Get-HermesPython
if ($hp) { & $hp "$MM\hermes\install_hermes.py" --check | ForEach-Object { Say "         $_" } } else { Check 'Hermes Python' $false 'not found' }

Say "`nRecent controller log"
Get-Content "$Data\logs\controller.log" -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Say "         $_" DarkGray }

if ($Tests) {
    Say "`nModel-free tests (no model, no GPU)"
    & $Python -m unittest discover -s "$MM\tests" 2>&1 | Select-String -Pattern '^(Ran|OK|FAILED|ERROR|FAIL)' | ForEach-Object { Say "         $_" }
}
Say ''
if ($ok) { Say 'Everything checked is in place.' Green } else { Say 'Some items need attention (marked [!!]).' Yellow }
exit 0
