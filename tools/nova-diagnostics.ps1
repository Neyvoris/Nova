. "$PSScriptRoot\nova-common.ps1"
function Head($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
Head 'Сервер'
$m = Get-NovaJson '/metrics'
if ($m) {
    Write-Host "Статус: $($m.status) $($m.detail); модель $($m.model); контекст $($m.context)"
    Write-Host "Сборка: $($m.engine_info.engine) ($($m.engine_path))"
    Write-Host "Режим: speculation $($m.engine_info.spec), $($m.engine_info.spec_mode); DFlash $($m.engine_info.dflash)"
    if ($m.active) { Write-Host "Сейчас: $($m.active.phase), выдано токенов $($m.active.decode_tokens), $([math]::Round([double]$m.active.decode_tps, 1)) ток/с" } else { Write-Host 'Сейчас: запросов нет' }
} else { Write-Host "Сервер не отвечает на $Url" -ForegroundColor Yellow }
if (Test-Path "$Root\chat\NOVA_OFF") { Write-Host 'Запуск запрещён файлом chat\NOVA_OFF' -ForegroundColor Yellow }
Head 'Процессы'
$all = @(Get-NovaBridges) + @(Get-NovaEngines)
if (-not $all.Count) { Write-Host 'Процессов Nova нет' }
foreach ($p in $all) {
    $g = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
    if ($g) { Write-Host ("{0} PID {1}, родитель {2}, запущен {3:dd.MM HH:mm:ss}, RAM {4:N1} ГБ, commit {5:N1} ГБ" -f $p.Name, $p.ProcessId, $p.ParentProcessId, $p.CreationDate, ($g.WorkingSet64 / 1GB), ($g.PrivateMemorySize64 / 1GB)) }
}
if (@(Get-NovaEngines).Count -gt 1) { Write-Host 'ВНИМАНИЕ: работает больше одного движка' -ForegroundColor Red }
Head 'Память'
$os = Get-CimInstance Win32_OperatingSystem
Write-Host ("RAM: свободно {0:N1} из {1:N1} ГБ; commit: свободно {2:N1} из {3:N1} ГБ" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB), ($os.FreeVirtualMemory / 1MB), ($os.TotalVirtualMemorySize / 1MB))
try { Write-Host ('VRAM: ' + (& nvidia-smi '--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu' '--format=csv,noheader')) } catch { Write-Host 'nvidia-smi недоступна' }
Head 'Последний ответ и DFlash'
$r = $null
$file = "$Root\chat\logs\request_metrics.jsonl"
if (Test-Path $file) { $r = Get-Content $file -Tail 40 -Encoding UTF8 | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} } | Where-Object { $_.effective_tok_s } | Select-Object -Last 1 }
if ($r) {
    $when = [DateTimeOffset]::FromUnixTimeSeconds([long]$r.finished_at).LocalDateTime
    Write-Host ("{0:dd.MM HH:mm:ss}: {1} ток/с, токенов {2}, промпт {3}, p50 {4} мс, p95 {5} мс" -f $when, $r.effective_tok_s, $r.decode_tokens, $r.prompt_tokens, $r.p50_ms, $r.p95_ms)
    Write-Host "Эксперты: GPU $($r.gpu_expert_pct)%, RAM $($r.ram_expert_pct)%, SSD $($r.ssd_expert_pct)%; поставлено в очередь чтения SSD $($r.ssd_read_mib) МиБ"
    if ($r.spec -eq 'on') {
        Write-Host "DFlash: $($r.dflash); проходов $($r.spec_dflash_passes), принято $($r.spec_dflash_accepted) токенов, токенов за проход $($r.spec_tokens_per_pass), проход $($r.spec_pass_ms) мс, обычный шаг $($r.spec_single_ms) мс"
        Write-Host "Черновики: всего $($r.spec_dflash_draft_ms) мс, без проверки $($r.spec_dflash_unused); контроллер: включён $($r.ctl_dflash_on), выигрыш на черновик $($r.ctl_dflash_gain) шага, пауз $($r.ctl_dflash_pauses)"
    } else { Write-Host 'Speculation в этом ответе выключена' }
} else { Write-Host 'Записей об ответах нет' }
Head 'Запуски и остановки (logs\lifecycle.log)'
if (Test-Path $LifeLog) { Get-Content $LifeLog -Tail 12 -Encoding UTF8 } else { Write-Host 'Журнала ещё нет: он появится после первого запуска новой версии' }
Head 'Последние ошибки (nova_chat.log)'
if (Test-Path $ChatLog) {
    $bad = Get-Content $ChatLog -Tail 1500 -Encoding UTF8 | Where-Object { $_ -match 'failed|refused|error|PANIC|Traceback|UNEXPECTEDLY|pressure' -and $_ -notmatch 'stall ' } | Select-Object -Last 10
    if ($bad) { $bad | ForEach-Object { if ($_.Length -gt 260) { $_.Substring(0, 260) + '...' } else { $_ } } } else { Write-Host 'Ошибок в последних строках нет' }
}
