$ErrorActionPreference = 'Stop'
$work = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid())
$oldTag = $env:IMAGE_TAG
$oldName = $env:IMAGE_NAME
function DockerCmd {
    & docker @args
    if ($LASTEXITCODE) { throw "Docker failed: $args" }
}
function CheckRelease($version) {
    $body = '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
    $r = Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8000/v1/predict `
        -Method Post -ContentType application/json -Body $body
    $data = $r.Content | ConvertFrom-Json
    Write-Host "HTTP $($r.StatusCode) $($r.Content)"
    if ($r.StatusCode -ne 200 -or $data.model_status -ne $version -or
        $data.predicted_class -ne 0) { throw 'Unexpected prediction' }
    DockerCmd inspect --format '{{.Image}}' (DockerCmd compose ps -q iris-api)
}
New-Item -ItemType Directory -Path $work | Out-Null
Push-Location $PSScriptRoot
try {
    $env:IMAGE_NAME = 'iris_api_service'
    $env:IMAGE_TAG = 'local-v1'
    DockerCmd compose up -d --build --force-recreate --wait --wait-timeout 60
    $stable = CheckRelease 'iris_onnx_v1.0'
    Write-Host "Stable: $stable"
    Copy-Item Dockerfile,requirements.txt,main.py,iris_model.onnx,docker-compose.yml -Destination $work
    $file = Join-Path $work 'main.py'
    $source = [IO.File]::ReadAllText($file)
    [IO.File]::WriteAllText($file, $source.Replace('iris_onnx_v1.0','iris_onnx_v1.1_updated'))
    try {
        $env:IMAGE_TAG = 'local-v2'
        DockerCmd compose -f "$work/docker-compose.yml" up -d --build --wait --wait-timeout 60
        $updated = CheckRelease 'iris_onnx_v1.1_updated'
        Write-Host "Updated: $updated"
        if ($updated -eq $stable) { throw 'Image unchanged' }
        DockerCmd compose -f docker-compose.yml -f compose.failure.yml up -d
        Start-Sleep -Seconds 3
        $logs = DockerCmd compose logs --no-color --tail 8
        $logs | Select-Object -Last 3
        if (-not ($logs -match 'RuntimeError: Simulated release failure')) { throw 'Failure missing' }
    } finally {
        $env:IMAGE_TAG = 'local-v1'
        DockerCmd compose up -d --no-build --wait --wait-timeout 60
        $restored = CheckRelease 'iris_onnx_v1.0'
        Write-Host "Rollback: $restored"
        if ($restored -ne $stable) { throw 'Wrong rollback image' }
    }
} finally {
    Pop-Location
    $env:IMAGE_TAG = $oldTag
    $env:IMAGE_NAME = $oldName
    Remove-Item -LiteralPath $work -Recurse -Force
}
