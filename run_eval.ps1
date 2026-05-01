$envFile = Join-Path $PSScriptRoot ".env"

if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
        $parts = $_ -split '=', 2
        if ($parts.Count -eq 2) {
            $name = $parts[0].Trim()
            $value = $parts[1].Trim().Trim('"').Trim("'")
            if ($name) {
                Set-Item -Path "Env:$name" -Value $value
            }
        }
    }
}

if (-not $env:HF_TOKEN) {
    Write-Error "HF_TOKEN no está configurado. Definilo en .env o en variables de entorno."
    exit 1
}

& ".\.venv\Scripts\python.exe" ".\scripts\evaluate_nuextract.py" @args
