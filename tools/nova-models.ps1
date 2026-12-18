# Nova local models menu: Qwen4 (text), Qwen Image (image), Wan 2.2 A14B (video).
# Starts services through the existing launchers and sends image/video jobs to the multimodal
# controller (http://127.0.0.1:18800), which hands the GPU from one model to the next.
. "$PSScriptRoot\nova-common.ps1"
$ErrorActionPreference = 'Continue'
$CtlUrl = 'http://127.0.0.1:18800'

function Say($text, $color = 'Gray') { Write-Host $text -ForegroundColor $color }
function Get-Ctl($path) { try { Invoke-RestMethod "$CtlUrl$path" -TimeoutSec 4 } catch { $null } }

function Start-Services {
    if (Get-Ctl '/v1/health') { return $true }
    Say 'Starting Nova (Qwen4 + multimodal controller) ...'
    $env:NOVA_NO_PAUSE = '1'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\nova-multimodal.ps1" start
    return [bool](Get-Ctl '/v1/health')
}

function Read-Default($question, $default) {
    $a = Read-Host "$question [$default]"
    if ([string]::IsNullOrWhiteSpace($a)) { $default } else { $a.Trim() }
}

function Submit-Job($body) {
    if (-not (Start-Services)) { Say 'The controller is not running; see outputs\multimodal\logs\controller.log' Red; return }
    try {
        $job = Invoke-RestMethod "$CtlUrl/v1/jobs" -Method Post -ContentType 'application/json; charset=utf-8' `
            -Body ([Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 4))) -TimeoutSec 15
    } catch { Say "Rejected: $($_.ErrorDetails.Message)" Red; return }
    Say "Job $($job.id) queued. Live progress: $CtlUrl/" Green
    Start-Process "$CtlUrl/"
    $last = ''
    while ($true) {
        Start-Sleep -Seconds 5
        $j = Get-Ctl "/v1/jobs/$($job.id)"
        if (-not $j) { continue }
        $line = "{0} {1}" -f $j.status, $j.stage
        if ($j.steps) { $line += " step $($j.step)/$($j.steps)" }
        if ($j.blocks) { $line += " block $($j.block)/$($j.blocks)" }
        if ($j.eta) { $line += " ETA $([int]$j.eta) s" }
        if ($line -ne $last) { Say ("  [{0:HH:mm:ss}] {1}" -f (Get-Date), $line); $last = $line }
        if ($j.status -in 'done', 'failed', 'cancelled') {
            if ($j.status -eq 'done') {
                Say "Done in $([int]$j.seconds) s:" Green
                foreach ($o in $j.outputs) { Say "  $o" Green }
                if ($j.outputs) { Start-Process -FilePath ($j.outputs | Select-Object -Last 1) }
            } else { Say "$($j.status): $($j.error)" Red }
            return
        }
    }
}

function Pick-Video {
    Say '  1) 480p, 3 s (49 frames)   2) 480p, 5 s (81 frames)'
    Say '  3) 720p, 3 s (49 frames)   4) 720p, 5 s (81 frames, slow: about 30 min or more)'
    $size = switch (Read-Default 'Size' '2') {
        '1' { @{resolution = '480p'; frames = 49 } }
        '3' { @{resolution = '720p'; frames = 49 } }
        '4' { @{resolution = '720p'; frames = 81 } }
        default { @{resolution = '480p'; frames = 81 } }
    }
    $size.aspect = Read-Default 'Shape (16:9 wide, 9:16 tall, 1:1 square)' '16:9'
    $size
}

while ($true) {
    Say ''
    Say 'Nova local models' Cyan
    Say '  1) Start everything (Qwen4 text + image + video service, opens the dashboard)'
    Say '  2) Start Qwen4 text only'
    Say '  3) Make an image (Qwen Image)'
    Say '  4) Animate an image into a video (Wan 2.2)'
    Say '  5) Text to video (Qwen4 writes the scene, Qwen Image draws frame 1, Wan animates)'
    Say '  6) Status and dashboard'
    Say '  7) Stop everything'
    Say '  Q) Quit'
    $c = Read-Host 'Choose'
    switch ($c.Trim().ToUpper()) {
        '1' { $env:NOVA_NO_PAUSE = '1'; & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\nova-multimodal.ps1" start }
        '2' { $env:NOVA_NO_PAUSE = '1'; & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\nova-start.ps1" off }
        '3' {
            $p = Read-Host 'Describe the image'
            if (-not $p) { continue }
            $aspect = Read-Default 'Aspect (1:1, 16:9, 9:16, 4:3, 3:4)' '16:9'
            Submit-Job @{kind = 'image'; prompt = $p; aspect = $aspect; source = 'launcher' }
        }
        '4' {
            $img = (Read-Default 'Image file path (or "last" for the newest Nova image)' 'last').Trim('"')
            if ($img -ne 'last' -and -not (Test-Path $img)) { Say "Not found: $img" Red; continue }
            $p = Read-Host 'Describe the motion'
            if (-not $p) { continue }
            $v = Pick-Video
            Submit-Job (@{kind = 'video'; prompt = $p; images = @($img); source = 'launcher' } + $v)
        }
        '5' {
            $p = Read-Host 'Describe the video'
            if (-not $p) { continue }
            $v = Pick-Video
            Submit-Job (@{kind = 'chain'; prompt = $p; source = 'launcher' } + $v)
        }
        '6' {
            $s = Get-Ctl '/v1/status'
            if (-not $s) { Say 'The multimodal controller is not running (choose 1 to start).' Yellow; continue }
            Say "GPU owner: $($s.owner)   Qwen4: $($s.text.state)"
            if ($s.current) { Say "Running: $($s.current.kind) $($s.current.id) $($s.current.stage)" }
            Say "Waiting: $(@($s.queue).Count)"
            Start-Process "$CtlUrl/"
        }
        '7' { $env:NOVA_NO_PAUSE = '1'; & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\nova-multimodal.ps1" stop }
        'Q' { exit 0 }
        default { }
    }
}
