# Logs every disk's temperature once per second until this window is closed.
# Run it in an admin PowerShell; Windows only gives disk temperatures to admins.
$log = Join-Path $PSScriptRoot 'ssd-temp.log'
$disks = Get-PhysicalDisk
while ($true) {
    $tick = [Diagnostics.Stopwatch]::StartNew()
    $line = (Get-Date -Format 'HH:mm:ss')
    foreach ($d in $disks) {
        $r = $d | Get-StorageReliabilityCounter
        $line += "  {0}={1}C(max {2})" -f $d.FriendlyName, $r.Temperature, $r.TemperatureMax
    }
    Add-Content -Path $log -Value $line -Encoding utf8
    Write-Host $line
    $wait = 1000 - $tick.ElapsedMilliseconds
    if ($wait -gt 0) { Start-Sleep -Milliseconds $wait }
}
