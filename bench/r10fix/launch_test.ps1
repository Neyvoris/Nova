# Launchers against the fake engine: no model.
$T = Join-Path $env:TEMP ("nova-launch-" + [guid]::NewGuid().ToString('N').Substring(0,8)); $null = mkdir $T
$NovaRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
. "$NovaRoot\tools\nova-config.ps1"
$py = $NovaConfig.python
"@`"$py`" -u `"$NovaRoot\bench\r10fix\fake_engine.py`"" | Out-File "$T\fake.cmd" -Encoding ascii
$env:NOVA_CHAT_PORT='18803';$env:NOVA_OPEN_MONITOR='0';$env:NOVA_CHAT_STATES="$T\s";$env:NOVA_LIFECYCLE_LOG="$T\life.log";$env:NOVA_METRICS_LOG="$T\m";$env:NOVA_CHAT_WARMUP='0';$env:NOVA_NO_PAUSE='1'
Set-Location $NovaRoot
$env:NOVA_START_ENGINE="$T\missing.exe"; "--- missing engine"; & .\Start-Nova.cmd; "code $LASTEXITCODE"
"--- bad mode"; & .\Start-Nova.cmd foo; "code $LASTEXITCODE"
"--- diagnostics while off"; & .\Nova-Diagnostics.cmd; "code $LASTEXITCODE"
$env:NOVA_START_ENGINE="$T\fake.cmd"; "--- start"; & .\Start-Nova.cmd auto; "code $LASTEXITCODE"
"--- second start"; & .\Start-Nova.cmd; "code $LASTEXITCODE"
"--- diag on"; & .\Nova-Diagnostics.cmd | Select-Object -First 14
"--- stop"; & .\Stop-Nova.cmd; "code $LASTEXITCODE"
"--- stop again"; & .\Stop-Nova.cmd; "code $LASTEXITCODE"
