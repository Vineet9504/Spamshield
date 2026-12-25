$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$FrontendRoot = Join-Path $ProjectRoot 'frontend'
$ArtifactRoot = Join-Path $ProjectRoot 'desktop_artifacts'
$BackendDist = Join-Path $ArtifactRoot 'backend-build-reviewed-v2'
$BackendWork = Join-Path $ArtifactRoot 'pyinstaller-work'
$BackendSpec = Join-Path $ArtifactRoot 'pyinstaller-spec'

if (-not (Test-Path $PythonExe)) {
    throw "Project virtual-environment Python was not found: $PythonExe"
}

$ModelFiles = @(
    'sms_svm_model.pkl',
    'sms_smishing_model.pkl',
    'email_spam_model.pkl'
)

foreach ($ModelFile in $ModelFiles) {
    $ModelPath = Join-Path $ProjectRoot $ModelFile
    if (-not (Test-Path $ModelPath)) {
        throw "Required model file was not found: $ModelPath"
    }
}

$PyInstallerArgs = @(
    '--noconfirm',
    '--clean',
    '--onedir',
    '--name', 'SpamShieldAPI',
    '--distpath', $BackendDist,
    '--workpath', $BackendWork,
    '--specpath', $BackendSpec,
    '--hidden-import', 'sklearn.calibration',
    '--hidden-import', 'sklearn.pipeline',
    '--hidden-import', 'sklearn.feature_extraction.text',
    '--hidden-import', 'sklearn.feature_extraction._stop_words',
    '--hidden-import', 'sklearn.svm._classes',
    '--hidden-import', 'sklearn.linear_model._logistic',
    '--hidden-import', 'sklearn.naive_bayes',
    '--hidden-import', 'uvicorn.logging',
    '--hidden-import', 'uvicorn.loops.auto',
    '--hidden-import', 'uvicorn.protocols.http.auto',
    '--hidden-import', 'uvicorn.lifespan.on'
)

foreach ($ModelFile in $ModelFiles) {
    $ModelPath = Join-Path $ProjectRoot $ModelFile
    $PyInstallerArgs += @('--add-data', "$ModelPath;.")
}

$PyInstallerArgs += (Join-Path $ProjectRoot 'desktop_api.py')

Push-Location $ProjectRoot
try {
    & $PythonExe -m PyInstaller @PyInstallerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}

Push-Location $FrontendRoot
try {
    npm run desktop:dist
    if ($LASTEXITCODE -ne 0) {
        throw "Electron installer build failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}

Write-Host "Installer created under: $(Join-Path $FrontendRoot 'release')"
