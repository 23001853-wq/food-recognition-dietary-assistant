param(
    [ValidateSet('efficientnet_b0', 'resnet18', 'hog_svm')]
    [string]$Model = 'efficientnet_b0',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,69}$')]
    [string]$RunId = 'food101-101-rtx3050-v1',
    [switch]$CheckBatch
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if ($Model -eq 'hog_svm') {
    $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
    $configPath = 'configs/food101_101/hog_svm.yaml'
    if (-not $PSBoundParameters.ContainsKey('RunId')) { $RunId = 'food101-101-cpu-v1' }
} else {
    $pythonPath = Join-Path $projectRoot '.venv-cuda\Scripts\python.exe'
    $configPath = "configs/food101_101/${Model}_rtx3050.yaml"
}
if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Missing interpreter: $pythonPath" }
$runDirectory = Join-Path $projectRoot "artifacts/models/food101_101/$Model/$RunId"
$reportDirectory = Join-Path $projectRoot "artifacts/reports/food101_101/$Model/$RunId"
$trainingArgs = @(
    "scripts/train_${Model}.py",
    '--config', $configPath,
    '--manifest-dir', 'data/splits/food101-101-v2',
    '--output-root', 'artifacts/models/food101_101',
    '--run-id', $RunId
)
if ($CheckBatch) {
    $trainingArgs += '--check-batch'
} elseif (Test-Path -LiteralPath $runDirectory) {
    $metadataPath = Join-Path $runDirectory 'model_config.json'
    if (-not (Test-Path -LiteralPath $metadataPath)) { throw 'Incomplete run folder; choose a new -RunId' }
    $metadata = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
    if ($metadata.trained) {
        Write-Output "Run already completed: $runDirectory. No training started."
        return
    }
    if ($Model -eq 'hog_svm') {
        throw 'HOG/SVM cannot resume inside a fit. Preserve this run and choose a new -RunId.'
    }
    $resumePath = Join-Path $runDirectory 'resume.pth'
    if (-not (Test-Path -LiteralPath $resumePath)) { throw 'No resume checkpoint; choose a new -RunId' }
    $trainingArgs += @('--resume', $resumePath, '--resume-in-place')
    Write-Output 'Resuming from the last completed epoch (or initial checkpoint).'
}
New-Item -ItemType Directory -Path $reportDirectory -Force | Out-Null
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$logPath = Join-Path $reportDirectory "training_$stamp.log"
Write-Output "Log: $logPath"
Push-Location -LiteralPath $projectRoot
try {
    # Capture native stderr without Windows PowerShell treating warnings as terminating errors.
    $ErrorActionPreference = 'Continue'
    & $pythonPath -u @trainingArgs 2>&1 | Tee-Object -FilePath $logPath
    $trainingExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($trainingExit -ne 0) { throw "Training stopped with exit $trainingExit; rerun the same command to resume." }
    if (-not $CheckBatch) {
        foreach ($name in @('metrics_val.json', 'training_history.csv', 'model_config.json')) {
            Copy-Item -LiteralPath (Join-Path $runDirectory $name) -Destination $reportDirectory
        }
    }
} finally {
    $ErrorActionPreference = 'Stop'
    Pop-Location
}
