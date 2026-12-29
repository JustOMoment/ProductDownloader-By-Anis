$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

function Refresh-EnvPath {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user    = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user"
}

Write-Host "=== ProductDownloader By Anis - Automated Setup ===" -ForegroundColor Cyan

# 1. Check winget availability
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: winget is not available. Please update 'App Installer' from the Microsoft Store." -ForegroundColor Red
    exit 1
}

# 2. Install Python 3.12, Tesseract OCR, and FFmpeg
$wingetFlags = @("--exact", "--accept-package-agreements", "--accept-source-agreements", "--no-upgrade")

Write-Host "`n[1/5] Installing Python 3.12..." -ForegroundColor Yellow
winget install --id Python.Python.3.12 @wingetFlags

Write-Host "`n[2/5] Installing Tesseract OCR..." -ForegroundColor Yellow
winget install --id tesseract-ocr.tesseract @wingetFlags
if ($LASTEXITCODE -ne 0) {
    Write-Host "Trying fallback package UB-Mannheim.TesseractOCR..." -ForegroundColor Gray
    winget install --id UB-Mannheim.TesseractOCR @wingetFlags
}

Write-Host "`n[3/5] Installing FFmpeg..." -ForegroundColor Yellow
winget install --id Gyan.FFmpeg @wingetFlags

# Add Tesseract to User PATH if missing, then refresh current session
$tessDir = "C:\Program Files\Tesseract-OCR"
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ((Test-Path $tessDir) -and ($userPath -notlike "*$tessDir*")) {
    [Environment]::SetEnvironmentVariable("Path", "$userPath;$tessDir", "User")
}
Refresh-EnvPath

# 3. Locate real Python 3.12 (bypass Microsoft Store alias)
$pyExe = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pyExe = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
}
if (-not $pyExe) {
    foreach ($cand in @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "C:\Program Files\Python312\python.exe"
    )) {
        if (Test-Path $cand) { $pyExe = $cand; break }
    }
}
if (-not $pyExe) {
    Write-Host "ERROR: Python 3.12 was not found after installation. Please re-run Setup.bat." -ForegroundColor Red
    exit 1
}

# 4. Create / recreate .venv (removes a broken .venv copied from another PC)
Write-Host "`n[4/5] Setting up virtual environment (.venv) and Python packages..." -ForegroundColor Yellow
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$venvOk = $false
if (Test-Path $venvPy) {
    & $venvPy --version *> $null
    if ($LASTEXITCODE -eq 0) { $venvOk = $true }
}
if (-not $venvOk) {
    if (Test-Path ".venv") { Remove-Item ".venv" -Recurse -Force }
    & $pyExe -m venv .venv
}

& $venvPy -m pip install --upgrade pip
if (Test-Path "requirements.txt") {
    & $venvPy -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
} else {
    & $venvPy -m pip install playwright beautifulsoup4 openpyxl pillow torch open_clip_torch scikit-learn joblib pytesseract numpy requests
}

# 5. Install Chromium browser for Playwright
Write-Host "`n[5/5] Installing Chromium browser (Playwright)..." -ForegroundColor Yellow
& $venvPy -m playwright install chromium

# Final verification
Write-Host "`n=== Setup Verification ===" -ForegroundColor Cyan
Write-Host "Python (.venv): $(& $venvPy --version 2>&1)"
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    Write-Host "FFmpeg:         OK" -ForegroundColor Green
} else {
    Write-Host "FFmpeg:         MISSING (Pillow will be used as fallback)" -ForegroundColor Yellow
}
if (Get-Command tesseract -ErrorAction SilentlyContinue) {
    Write-Host "Tesseract OCR:  OK" -ForegroundColor Green
} else {
    Write-Host "Tesseract OCR:  Not found in PATH (reopen terminal or check C:\Program Files\Tesseract-OCR)" -ForegroundColor Yellow
}

Write-Host "`nDone! You can now start the app by double-clicking Run.bat." -ForegroundColor Green