param([Parameter(Mandatory=$true)][string]$GeneratedImage)
$ErrorActionPreference = 'Stop'
# Restrict the imagegen edit to the six red annotation strokes. All other
# pixels are copied verbatim from the original research figure.
Add-Type -AssemblyName System.Drawing
$infoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$original = [System.Drawing.Bitmap]::new((Join-Path $infoRoot 'docs/assets/weather.png'))
$generated = [System.Drawing.Bitmap]::new($GeneratedImage)
$registered = [System.Drawing.Bitmap]::new($original.Width, $original.Height)
$graphics = [System.Drawing.Graphics]::FromImage($registered)
$graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
$graphics.DrawImage($generated, 0, 0, $original.Width, $original.Height)
$graphics.Dispose()
$result = [System.Drawing.Bitmap]::new($original.Width, $original.Height, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
$copy = [System.Drawing.Graphics]::FromImage($result)
$copy.DrawImageUnscaled($original, 0, 0)
$copy.Dispose()
$rectangles = @(@(231,160,329,247), @(477,102,575,190), @(840,145,962,262), @(1087,88,1208,204), @(1460,144,1581,261), @(1710,96,1831,213))
$pixelCount = 0
foreach ($rect in $rectangles) {
    for ($y=$rect[1]-1; $y -le $rect[3]+1; $y++) {
        for ($x=$rect[0]-1; $x -le $rect[2]+1; $x++) {
            if ($x -le $rect[0]+3 -or $x -ge $rect[2]-3 -or $y -le $rect[1]+3 -or $y -ge $rect[3]-3) {
                $result.SetPixel($x, $y, $registered.GetPixel($x, $y))
                $pixelCount++
            }
        }
    }
}
$result.Save((Join-Path $infoRoot 'docs/assets/weather-display.png'), [System.Drawing.Imaging.ImageFormat]::Png)
$result.Dispose(); $registered.Dispose(); $generated.Dispose(); $original.Dispose()
Write-Output "Confined display retouch to $pixelCount annotation-band pixels."
