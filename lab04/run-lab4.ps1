param([int]$Seconds = 150)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (!(Test-Path $py)) { throw 'Python 3.11: py -3.11 -m venv .venv' }
if ($Seconds -lt 30) { throw 'Use at least 30 seconds.' }
$env:PYTHONIOENCODING = 'utf-8'
$env:DO_NOT_TRACK = '1'
$env:EVIDENTLY_DISABLE_TELEMETRY = '1'
New-Item -ItemType Directory -Force evidence | Out-Null
& $py -m pytest -q
if ($LASTEXITCODE) {throw 'API checks failed'}
docker compose up -d --build --wait --wait-timeout 120
if ($LASTEXITCODE) {throw 'Docker Compose failed'}
$port = if ($env:API_PORT) { [int]$env:API_PORT } else {8001}
$api = "http://127.0.0.1:$port"
if ((Invoke-RestMethod "$api/health").status -ne 'ready') { throw 'API unavailable' }
Write-Host 'Grafana http://127.0.0.1:3000/   Prometheus http://127.0.0.1:9090/targets'
Start-Sleep -Seconds 18
foreach ($phase in @('normal','drift')) {
    $env:PHASE = $phase
    Write-Host "Locust $phase http://127.0.0.1:8089/"
    & $py -m locust -f locustfile.py --host $api --autostart --autoquit 4 `
        --web-host 127.0.0.1 -u 50 -r 5 -t "${Seconds}s" --csv "evidence/$phase" --only-summary
    if ($LASTEXITCODE) { throw "Locust $phase failed" }
}
& $py drift_detector.py
if ($LASTEXITCODE) {throw 'Drift audit failed'}
Write-Host 'Open data_drift_report.html. To stop the stack, run docker compose stop.'
