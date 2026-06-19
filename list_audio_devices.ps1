$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    py -3.13 -m venv .venv
}

$missing = & $python -c "import importlib.util; print(' '.join(name for name in ['sounddevice'] if importlib.util.find_spec(name) is None))"
if ($missing.Trim()) {
    & $python -m pip install $missing.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
}

& $python scripts\realtime_transcribe.py --list-devices
