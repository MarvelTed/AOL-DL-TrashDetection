# Run from any directory: powershell -File scripts/setup.ps1
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Push-Location $taskRoot
try {
    $taskUv = (Get-Command uv -ErrorAction Stop).Source
    & $taskUv python install 3.11.17 --install-dir .tools/python --no-bin --no-registry --cache-dir .tools/uv-cache --no-progress
    if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
    $taskBasePython = Join-Path $taskRoot '.tools/python/cpython-3.11.17-windows-x86_64-none/python.exe'
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        & $taskUv venv .venv --python $taskBasePython --seed --cache-dir .tools/uv-cache
        if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
    }
    # App-local Microsoft runtime for Windows sessions missing the C++ prerequisite.
    $taskRuntimeProbe = @"
import ctypes
try:
    ctypes.WinDLL('msvcp140.dll')
    ctypes.WinDLL('msvcp140_1.dll')
except OSError:
    print('missing')
else:
    print('available')
"@
    $taskRuntimeReady = & .venv/Scripts/python.exe -c $taskRuntimeProbe
    if ($taskRuntimeReady -ne 'available') {
        $taskPackage = Join-Path $taskRoot '.tools/Microsoft.VCLibs.x64.14.00.Desktop.appx'
        if (-not (Test-Path -LiteralPath $taskPackage)) {
            Invoke-WebRequest -Uri 'https://aka.ms/Microsoft.VCLibs.x64.14.00.Desktop.appx' -OutFile $taskPackage -UseBasicParsing -TimeoutSec 120
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $taskArchive = [System.IO.Compression.ZipFile]::OpenRead($taskPackage)
        try {
            foreach ($taskEntry in $taskArchive.Entries) {
                if ($taskEntry.FullName -notmatch '/' -and $taskEntry.Name -match '^(msvcp140|vcruntime140|concrt140).*\.dll$') {
                    foreach ($taskDirectory in @((Join-Path $taskRoot '.venv/Scripts'), (Split-Path -Parent $taskBasePython))) {
                        $taskTarget = Join-Path $taskDirectory $taskEntry.Name
                        if (-not (Test-Path -LiteralPath $taskTarget)) {
                            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($taskEntry, $taskTarget)
                        }
                    }
                }
            }
        } finally { $taskArchive.Dispose() }
    }
    $env:UV_HTTP_TIMEOUT = '300'
    & $taskUv pip install --python .venv/Scripts/python.exe --cache-dir .tools/uv-cache -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & .venv/Scripts/python.exe -m ipykernel install --prefix .venv --name trashvision --display-name 'Python (TrashVision)'
    if ($LASTEXITCODE -ne 0) { throw 'Kernel setup failed.' }
    & .venv/Scripts/python.exe scripts/prepare_trashnet.py
    if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
    & .venv/Scripts/python.exe scripts/verify_setup.py
    if ($LASTEXITCODE -ne 0) { throw 'Verification failed.' }
} finally {
    Pop-Location
}
