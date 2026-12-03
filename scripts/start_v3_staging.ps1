[CmdletBinding()]
param(
    [switch]$BuildImage
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repo
try {
    $python = Join-Path $repo '.venv\Scripts\python.exe'
    $envFile = 'staging/.env.local'
    $compose = @('compose', '--project-name', 'food101-v3-staging', '--env-file',
        $envFile, '-f', 'docker-compose.v3-staging.yml')
    $catalog = 'staging/label_catalog_v3.json'
    $release = './artifacts/models/food101_v3/efficientnet_b0/v3-rtx3050-v1'
    foreach ($required in @($python, $catalog, "$release/checksum.sha256", "$release/model.pth")) {
        if (!(Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing $required" }
    }
    docker info --format '{{.ServerVersion}}'
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and run this script again.' }
    if (!(Test-Path -LiteralPath $envFile -PathType Leaf)) {
        $password = & $python -B -c "import secrets; print(secrets.token_hex(24))"
        if ($LASTEXITCODE -ne 0 -or $password -notmatch '^[0-9a-f]{48}$') {
            throw 'Failed to generate the staging database password.'
        }
        Set-Content -LiteralPath $envFile -Value "FOOD_V3_DB_PASSWORD=$password" -Encoding ASCII
    }
    if ($BuildImage) {
        docker build --build-arg INSTALL_ML=true --tag food-assistant-v3-staging:local .
        if ($LASTEXITCODE -ne 0) { throw 'Staging image build failed.' }
        $imageConfig = @(Get-Content -LiteralPath $envFile | Where-Object { $_ -notmatch '^FOOD_V3_IMAGE=' })
        Set-Content -LiteralPath $envFile -Value ($imageConfig + 'FOOD_V3_IMAGE=food-assistant-v3-staging:local') -Encoding ASCII
    }
    docker @compose config --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Staging Compose configuration is invalid.' }
    $images = docker @compose config --images
    if ($LASTEXITCODE -ne 0) { throw 'Could not resolve staging images.' }
    $runtime = @($images | Where-Object { $_ -ne 'postgres:16' } | Select-Object -Unique)
    if ($runtime.Count -ne 1) { throw 'Expected one runtime image for staging.' }
    docker image inspect $runtime[0] --format '{{.Id}}'
    if ($LASTEXITCODE -ne 0) { throw 'Local runtime image missing. Run this script with -BuildImage.' }
    docker @compose up -d --no-build --wait --wait-timeout 180
    if ($LASTEXITCODE -ne 0) { throw 'Staging did not start. Check staging backend logs.' }
    $foods = Invoke-RestMethod 'http://127.0.0.1:8001/api/v1/foods'
    $models = Invoke-RestMethod 'http://127.0.0.1:8001/api/v1/models'
    $health = Invoke-RestMethod 'http://127.0.0.1:8001/health'
    $expected = @((Get-Content -LiteralPath $catalog -Raw -Encoding UTF8 | ConvertFrom-Json).labels)
    $keys = @($foods | ForEach-Object { $_.dataset_key })
    if ($health.environment -ne 'staging' -or $keys.Count -ne 101 -or
        (Compare-Object @($expected.class_key | Sort-Object) @($keys | Sort-Object))) {
        throw 'Staging catalog or API environment differs from expected.'
    }
    if (!($models | Where-Object { $_.selector -eq 'efficientnet_b0/v3-rtx3050-v1' -and
        $_.num_classes -eq 101 -and $_.enabled -and $_.trained })) {
        throw 'Staging API did not list the expected V3 release.'
    }
    Write-Host 'PASS: 101 food keys and the V3 release. Open http://127.0.0.1:8502'
} finally {
    Pop-Location
}
