# Runs the full app (all models) on this PC and shares it through a temporary public
# Cloudflare URL (https://<random>.trycloudflare.com). Start with: npm run share
# The link works only while this window is open; a new random URL is created on every run.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) { $cloudflared = 'C:\Program Files (x86)\cloudflared\cloudflared.exe' }
if (-not (Test-Path $cloudflared)) {
    throw 'cloudflared not found. Install it with: winget install --id Cloudflare.cloudflared'
}

Write-Host 'Building frontend...'
npm run build
if ($LASTEXITCODE) { throw 'Frontend build failed.' }

# Own ports, so this runs next to `npm run dev` (3000 / 8000) without clashing.
$port = 3100
$env:NODE_ENV = 'production'
$env:PORT = "$port"
$env:PYTORCH_API_URL = 'http://127.0.0.1:8100'
# Cloudflare ends any request after 100 s. 20 DDPM steps keeps "Compare All" around a minute on CPU.
if (-not $env:DDPM_STEPS) { $env:DDPM_STEPS = '20' }

if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $port is already in use. Is another 'npm run share' still running?"
}

$server = Start-Process node -ArgumentList 'server.ts' -NoNewWindow -PassThru
try {
    Write-Host 'Waiting for the app to start...'
    $ready = $false
    for ($i = 0; $i -lt 60 -and -not $server.HasExited; $i++) {
        try { Invoke-WebRequest "http://127.0.0.1:$port/api/health" -UseBasicParsing -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) { throw 'The app did not start; see the messages above.' }
    Write-Host ''
    Write-Host 'Starting tunnel. Share the https://....trycloudflare.com URL printed below.'
    Write-Host 'Models finish loading about a minute after start. Press Ctrl+C to stop sharing.'
    Write-Host ''
    & $cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$port"
}
finally {
    # Stop the Node server and the Python backend it started
    taskkill /PID $server.Id /T /F 2>$null | Out-Null
}
