<#
.SYNOPSIS
  Put one secret into this folder's .env, or take it out, without it ever showing on screen, in chat, or in a log.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\set_env_secret.ps1 -Name RUNPOD_API_KEY
  (asks for the value with hidden typing; paste it and press Enter)

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\set_env_secret.ps1 -Name S19_POD_TOKEN -Generate
  (makes a new random 48-character token; nothing to paste)

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\set_env_secret.ps1 -Name RUNPOD_API_KEY -Off
  (removes the line from .env; then delete or let expire the key itself on console.runpod.io -> Settings -> API Keys)

.NOTES
  Copied from Stage 15 (adapted there from Stage 11). Replaces the NAME=... line if it exists, otherwise adds it.
  Prints only the name and what was done. Refuses to run if .env is not git-ignored. Check afterwards with:
  .venv\Scripts\python.exe scripts\pod.py preflight
#>
param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[A-Z][A-Z0-9_]{2,63}$')][string]$Name,
    [switch]$Generate,
    [switch]$Off,
    [string]$EnvFile = ''  # tests only: a throwaway file instead of this folder's .env
)
$ErrorActionPreference = 'Stop'
if ($Generate -and $Off) { throw 'Use -Generate or -Off, not both.' }
$root = Split-Path -Parent $PSScriptRoot
$envFile = if ($EnvFile) { $EnvFile } else { Join-Path $root '.env' }

if (-not $EnvFile) {
    Push-Location $root
    try {
        git check-ignore -q .env
        if ($LASTEXITCODE -ne 0) { throw '.env is not git-ignored here; stopping before touching any secret.' }
    } finally { Pop-Location }
}

$lines = @()
if (Test-Path $envFile) { $lines = @(Get-Content -LiteralPath $envFile -Encoding UTF8) }
$kept = @($lines | Where-Object { $_ -notmatch "^$Name=" })
# UTF-8 without a byte-order mark (Windows PowerShell 5.1's -Encoding UTF8 adds one)
$utf8 = New-Object System.Text.UTF8Encoding($false)

if ($Off) {
    $removed = $lines.Count - $kept.Count
    [System.IO.File]::WriteAllLines($envFile, [string[]]$kept, $utf8)
    if ($removed -gt 0) { Write-Output "removed $Name from .env" } else { Write-Output "$Name was not in .env" }
    return
}

if ($Generate) {
    $bytes = New-Object byte[] 36
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $value = [Convert]::ToBase64String($bytes).Replace('+', '-').Replace('/', '_')
} else {
    $secure = Read-Host -Prompt "Paste $Name (hidden) and press Enter" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { $value = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}
if ([string]::IsNullOrWhiteSpace($value)) { throw "No value given for $Name; .env unchanged." }
if ($value -match '[\r\n]') { throw "The value for $Name contains a line break; .env unchanged." }

$kept += "$Name=$value"
[System.IO.File]::WriteAllLines($envFile, [string[]]$kept, $utf8)
$value = $null
Write-Output "set $Name in .env"
