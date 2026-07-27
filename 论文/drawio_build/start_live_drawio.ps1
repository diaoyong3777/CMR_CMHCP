param(
    [int]$Port = 17840,
    [switch]$NoOpen,
    [switch]$KeepRunning
)

$ErrorActionPreference = 'Stop'
$buildDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$fileName = -join @([char]0x8BBA, [char]0x6587, [char]0x6A21, [char]0x578B, [char]0x56FE)
$diagramPath = Join-Path (Split-Path -Parent $buildDir) ($fileName + '.drawio')
$serverPath = Join-Path $buildDir 'live_drawio_bridge.mjs'
$pidPath = Join-Path $buildDir 'live_drawio_bridge.pid'
$stdoutPath = Join-Path $buildDir 'live_drawio_bridge.log'
$stderrPath = Join-Path $buildDir 'live_drawio_bridge.error.log'
$url = "http://127.0.0.1:$Port/"

function Test-LiveServer {
    try {
        # Large embedded reference images can briefly occupy the bridge while a
        # changed diagram is being reloaded, so allow a little more time here.
        $response = Invoke-RestMethod -Uri "${url}api/health" -TimeoutSec 8
        return $response.ok -eq $true
    }
    catch {
        return $false
    }
}

if (-not (Test-Path -LiteralPath $diagramPath)) {
    throw "Draw.io file not found: $diagramPath"
}

if (-not (Test-LiveServer)) {
    $node = (Get-Command node -ErrorAction Stop).Source
    $arguments = @($serverPath, $diagramPath, $Port)
    if (-not $NoOpen -and -not $KeepRunning) {
        $arguments += '--exit-when-idle'
    }
    $process = Start-Process -FilePath $node `
        -ArgumentList $arguments `
        -WorkingDirectory $buildDir `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdoutPath `
        -RedirectStandardError $stderrPath `
        -PassThru
    Set-Content -LiteralPath $pidPath -Value $process.Id -Encoding ascii

    $ready = $false
    foreach ($attempt in 1..30) {
        Start-Sleep -Milliseconds 200
        if (Test-LiveServer) {
            $ready = $true
            break
        }
        if ($process.HasExited) {
            $details = if (Test-Path -LiteralPath $stderrPath) {
                Get-Content -LiteralPath $stderrPath -Raw
            } else {
                'No error log.'
            }
            throw "Live Draw.io bridge failed to start: $details"
        }
    }
    if (-not $ready) {
        throw "Live Draw.io bridge did not become ready in time."
    }
}

if (-not $NoOpen) {
    Start-Process $url
}

Write-Output $url
