. "$PSScriptRoot\nova-common.ps1"
$bridges = @(Get-NovaBridges)
$engines = @(Get-NovaEngines)
if (-not $bridges.Count -and -not $engines.Count) { Write-Host 'Nova не запущена.'; exit 0 }
$asked = $false
try {
    $null = Invoke-RestMethod "$Url/nova/stop" -Method Post -Body '{}' -ContentType 'application/json' -TimeoutSec 5
    $asked = $true
    Write-Host 'Сохраняю открытый чат и останавливаю Nova...'
} catch { Write-Host 'Сервер не поддерживает штатную остановку (старая версия) или не отвечает.' }
if ($asked) {
    $deadline = (Get-Date).AddSeconds(45)
    while ((Get-Date) -lt $deadline -and (Test-NovaPort)) { Start-Sleep -Milliseconds 300 }
    Start-Sleep -Seconds 1
}
# The bridge first: it would start the engine again.
foreach ($p in @(Get-NovaBridges | Where-Object { -not $asked -or (Test-NovaPort) }) + @(Get-NovaEngines)) {
    Write-Host "Завершаю $($p.Name), PID $($p.ProcessId)"
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 500
if ((Test-NovaPort) -or @(Get-NovaEngines).Count) { Write-Host 'ОШИБКА: Nova ещё работает, смотри Nova-Diagnostics.cmd' -ForegroundColor Red; exit 1 }
Write-Host 'Nova остановлена. Монитор оставлен включённым.' -ForegroundColor Green
