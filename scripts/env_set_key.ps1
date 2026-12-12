# Store the Stage 19 API key in .env without showing it on screen or in history.
#   powershell -ExecutionPolicy Bypass -File scripts\env_set_key.ps1
# Use a key made for this stage only, with its own spend limit set in the Anthropic Console.
# The key is typed into a hidden prompt. Nothing is printed except "set".

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root '.env'

$secure = Read-Host -Prompt 'Paste the Stage 19 API key (hidden)' -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr).Trim()
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
}
if (-not $key) { Write-Host 'Nothing entered; .env unchanged.'; exit 1 }

$lines = @()
if (Test-Path $envFile) {
    $lines = @(Get-Content $envFile -Encoding UTF8 |
        Where-Object { $_ -notmatch '^\s*(ANTHROPIC_API_KEY|S19_API_CAP_USD)\s*=' })
}
$lines += "ANTHROPIC_API_KEY=$key"
$lines += 'S19_API_CAP_USD=0.50'  # the owner's approved API cap (2026-12-08); the code refuses anything higher

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllLines($envFile, [string[]]$lines, $utf8NoBom)
Remove-Variable key
Write-Host 'ANTHROPIC_API_KEY: set (in .env, which git ignores)'
