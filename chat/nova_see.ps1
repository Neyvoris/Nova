# Nova's "eyes": reads an image (screenshot, photo, video frame) with the OCR built into Windows
# and writes a small BMP preview for the chat.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File nova_see.ps1 <image> <preview.bmp> [maxWidth]
# Output (UTF-8): "size W H", then one line per text line: "x y w h|text" (pixels of the original image).
param(
    [Parameter(Mandatory = $true)][string]$Path,
    [Parameter(Mandatory = $true)][string]$Preview,
    [int]$MaxWidth = 720
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
try {
    Add-Type -AssemblyName System.Drawing
    $image = [System.Drawing.Image]::FromFile($Path)
    try {
        "size $($image.Width) $($image.Height)"
        $scale = [Math]::Min(1.0, $MaxWidth / [double]$image.Width)
        $w = [Math]::Max(1, [int]($image.Width * $scale)); $h = [Math]::Max(1, [int]($image.Height * $scale))
        $thumb = New-Object System.Drawing.Bitmap $w, $h, ([System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
        $g = [System.Drawing.Graphics]::FromImage($thumb)
        $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $g.DrawImage($image, 0, 0, $w, $h)
        $g.Dispose()
        $thumb.Save($Preview, [System.Drawing.Imaging.ImageFormat]::Bmp)
        $thumb.Dispose()
    } finally { $image.Dispose() }

    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq "IAsyncOperation``1" })[0]
    function Await($op, $t) {
        $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(-1) | Out-Null; $task.Result
    }
    [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
    [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
    [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
    $file    = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Path)) ([Windows.Storage.StorageFile])
    $stream  = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap  = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $engine  = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if (-not $engine) { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language "en")) }
    if (-not $engine) { exit 0 }
    # OCR works on images up to MaxImageDimension; larger ones are read at their decoded size anyway.
    $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    foreach ($line in $result.Lines) {
        $x1 = [double]::MaxValue; $y1 = [double]::MaxValue; $x2 = 0.0; $y2 = 0.0
        foreach ($word in $line.Words) {
            $r = $word.BoundingRect
            $x1 = [Math]::Min($x1, $r.X); $y1 = [Math]::Min($y1, $r.Y)
            $x2 = [Math]::Max($x2, $r.X + $r.Width); $y2 = [Math]::Max($y2, $r.Y + $r.Height)
        }
        "{0} {1} {2} {3}|{4}" -f [int]$x1, [int]$y1, [int]($x2 - $x1), [int]($y2 - $y1), $line.Text
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
