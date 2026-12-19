param([string]$Mode = 'off')
. "$PSScriptRoot\nova-common.ps1"
function Stop-WithError($text) { Write-Host "`nОШИБКА: $text" -ForegroundColor Red; exit 1 }
$modes = @{
    # One public build (tools\build-engine.ps1 -> target\engine) = current source (Round 11-15:
    # prompt-end checkpoints, multi-point snapshots, per-piece prefill, VRAM fallback of 10.5,
    # in-memory checkpoints and adaptive short-prompt threshold of 10.4).
    off    = @{ name = 'Nova, без speculation';            build = 'engine'; env = @{ NOVA_SPECULATIVE = '0'; NOVA_SPEC_MODE = 'off'; NOVA_INCREMENTAL_PREFILL = 'auto' } }
    dflash = @{ name = 'Nova, DFlash 2 (адаптивно)';       build = 'engine'; env = @{ NOVA_SPECULATIVE = '1'; NOVA_SPEC_MODE = 'dflash'; NOVA_SPEC_LENGTH = '7'; NOVA_SPEC_ADAPTIVE = '1'; NOVA_DFLASH_Q8 = '1'; NOVA_INCREMENTAL_PREFILL = 'auto' } }
    auto   = @{ name = 'Nova, Auto (lookup + DFlash 2)';   build = 'engine'; env = @{ NOVA_SPECULATIVE = '1'; NOVA_SPEC_MODE = 'auto'; NOVA_SPEC_LENGTH = '7'; NOVA_SPEC_ADAPTIVE = '1'; NOVA_PROMPT_LOOKUP = '1'; NOVA_DFLASH_Q8 = '1'; NOVA_INCREMENTAL_PREFILL = 'auto' } }
}
# Old names used by the benchmarks and the media controller.
$modes['r104-off'] = $modes.off; $modes['r104-dflash'] = $modes.dflash; $modes['r104-auto'] = $modes.auto
$modes['r15-off'] = $modes.off; $modes['r15-dflash'] = $modes.dflash; $modes['r15-auto'] = $modes.auto
if (-not $modes.ContainsKey($Mode)) { Stop-WithError "неизвестный режим '$Mode'. Есть: off, dflash, auto (r104-*/r15-off, -dflash, -auto — то же самое)." }
$cfg = $modes[$Mode]
$engine = if ($env:NOVA_START_ENGINE) { $env:NOVA_START_ENGINE } else { Join-Path $NovaConfig.engine_dir "release\examples\nova_serve.exe" }
if (Test-Path "$Root\chat\NOVA_OFF") { Stop-WithError "Nova выключена: есть файл chat\NOVA_OFF. Переименуй или удали его, чтобы разрешить запуск." }
$health = Get-NovaJson '/health'
if ($health -and $health.model) {
    $m = Get-NovaJson '/metrics'
    Write-Host "Nova уже работает: статус $($health.status), сборка $($m.engine_info.engine), режим $($m.engine_info.spec_mode), PID $($m.pid). Второй экземпляр не запускаю." -ForegroundColor Yellow
    Write-Host "Чтобы сменить режим, сначала запусти Stop-Nova.cmd."
    exit 0
}
if (Test-NovaPort) { Stop-WithError "порт $Port занят другой программой." }
$left = @(Get-NovaEngines)
if ($left.Count) { Stop-WithError "уже есть nova_serve.exe без сервера (PID $($left.ProcessId -join ', ')). Запусти Stop-Nova.cmd." }
if (-not (Test-Path $Python)) { Stop-WithError "не найден Python: $Python" }
if (-not (Test-Path $engine)) { Stop-WithError "не найдена сборка движка: $engine (запусти Install-Nova.cmd или tools\build-engine.ps1)" }
if (-not (Test-Path $Model)) { Stop-WithError "не найдена модель: $Model (папка моделей задаётся в nova.config.json, Install-Nova.cmd)" }
if ($Mode -in 'dflash', 'auto', 'r104-dflash', 'r104-auto', 'r15-dflash', 'r15-auto' -and -not (Test-Path $DFlash)) { Stop-WithError "не найден DFlash 2: $DFlash" }
$free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
Write-Host "Свободно RAM: $free ГБ"
if ($free -lt 12) { Write-Host "Мало свободной RAM: эксперты чаще читаются с SSD, скорость будет заметно ниже (обычно при запуске свободно около 18 ГБ)." -ForegroundColor Yellow }
# Switches left over from another launcher must not leak in.
Get-ChildItem Env: | Where-Object { $_.Name -like 'NOVA_*' -and $_.Name -notin 'NOVA_CHAT_PORT', 'NOVA_OPEN_MONITOR', 'NOVA_CHAT_STATES', 'NOVA_LIFECYCLE_LOG', 'NOVA_METRICS_LOG', 'NOVA_CHAT_WARMUP', 'NOVA_CHAT_CONTEXT',
    # Latency round: bridge and engine settings a caller (the latency benchmark,
    # the media controller) may set on purpose.
    'NOVA_CHAT_WARMUP_MODE', 'NOVA_PREPARE_MAX_AGE_H', 'NOVA_WAIT_READY_S', 'NOVA_BACKGROUND_PATTERNS', 'NOVA_PREEMPT_BACKGROUND',
    'NOVA_CKPT_MARGIN', 'NOVA_FG_RETURN_DELAY', 'NOVA_STABLE_TOOL_ORDER', 'NOVA_RESTORE_STARTED', 'NOVA_CHECKPOINTS', 'NOVA_CHECKPOINT_MIN',
    'NOVA_COMMIT_STOP', 'NOVA_SAVE_ABANDONED_MIN', 'NOVA_START_INCREMENTAL' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$common = @{ NOVA_ENGINE = $engine; NOVA_R9 = '1'; NOVA_ADAPTIVE_CACHE = '1'; NOVA_VRAM_LENDING = '1'; NOVA_ADAPTIVE_PREFETCH = '1'; NOVA_PREFETCH_AHEAD = '2'
    NOVA_RAM_SHADOW_POLICY = 'auto'; NOVA_INCREMENTAL_PREFILL = '256'; NOVA_REQUEST_METRICS = '1'; NOVA_BATCH_VERIFY = '1'; NOVA_SMALL_BATCH = '1'; NOVA_DFLASH_MODEL = $DFlash; NOVA_MODEL = $Model }
foreach ($set in $common, $cfg.env) { foreach ($k in $set.Keys) { Set-Item "Env:$k" $set[$k] } }
# NOVA_START_INCREMENTAL=256|auto|0 overrides the short-prompt threshold (latency benchmark A/B).
if ($env:NOVA_START_INCREMENTAL) { $env:NOVA_INCREMENTAL_PREFILL = $env:NOVA_START_INCREMENTAL }
Write-Host "Запускаю Nova: $($cfg.name)"
$mark = if (Test-Path $ChatLog) { (Get-Item $ChatLog).Length } else { 0 }
# A hidden process of its own: closing this window does not stop the server.
$p = Start-Process cmd.exe -ArgumentList '/d', '/c', "`"$Root\chat\Start-Nova-Chat.cmd`"" -WindowStyle Hidden -PassThru
$deadline = (Get-Date).AddMinutes(5)
$why = 'за 5 минут модель не загрузилась'
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 700
    $health = Get-NovaJson '/health'
    if ($health.status -eq 'ready') {
        $m = Get-NovaJson '/metrics'
        $i = $m.engine_info
        Write-Host "`nГотово: $($health.detail)" -ForegroundColor Green
        Write-Host "Сборка $($i.engine), speculation $($i.spec), режим $($i.spec_mode), DFlash $($i.dflash), контекст $($health.context), PID движка $($m.pid)"
        if ($Mode -in 'dflash', 'auto', 'r104-dflash', 'r104-auto', 'r15-dflash', 'r15-auto' -and $i.dflash -ne 'loaded') { Write-Host "DFlash 2 не загрузился (обычно не хватило VRAM), движок работает без него." -ForegroundColor Yellow }
        Write-Host "Чат: $Url   Монитор: http://127.0.0.1:8765"
        Write-Host "Это окно можно закрыть, сервер продолжит работать. Остановка: Stop-Nova.cmd"
        exit 0
    }
    if ($health.status -eq 'error') { $why = $health.detail; break }
    if ($p.HasExited) { $why = "сервер завершился, код $($p.ExitCode)"; break }
    Write-Host '.' -NoNewline
}
if (Test-Path $ChatLog) {
    Write-Host "`nПоследние строки chat\nova_chat.log:"
    $fs = [IO.File]::Open($ChatLog, 'Open', 'Read', 'ReadWrite'); $null = $fs.Seek($mark, 'Begin')
    (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd() -split "`n" | Select-Object -Last 15 | Write-Host
    $fs.Close()
}
Stop-WithError $why
