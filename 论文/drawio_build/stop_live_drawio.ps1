$ErrorActionPreference = 'Stop'
$buildDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidPath = Join-Path $buildDir 'live_drawio_bridge.pid'

if (-not (Test-Path -LiteralPath $pidPath)) {
    Write-Output 'No live bridge process is recorded.'
    exit 0
}

$processId = [int](Get-Content -LiteralPath $pidPath -Raw)
$process = Get-Process -Id $processId -ErrorAction SilentlyContinue
if ($process) {
    Stop-Process -Id $processId
    $null = $process.WaitForExit(3000)
}
Remove-Item -LiteralPath $pidPath -Force
Write-Output 'Live Draw.io bridge stopped.'
