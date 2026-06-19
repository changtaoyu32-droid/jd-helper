param(
    [string]$Device = "1",
    [int]$PollMs = 1000,
    [double]$HintInterval = 6.0,
    [switch]$NoTranscribe
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    py -3.13 -m venv .venv
}

$missing = & $python -c "import importlib.util; print(' '.join(name for name in ['websockets','sounddevice','customtkinter','pypdf','docx','openai','CTkMessagebox'] if importlib.util.find_spec(name) is None))"
if ($missing.Trim()) {
    & $python -m pip install $missing.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
}

$argsList = @(
    "scripts\full_assistant.py",
    "--device", $Device,
    "--poll-ms", [string]$PollMs,
    "--hint-interval", [string]$HintInterval
)

if ($NoTranscribe) {
    $argsList += "--no-autostart"
}

& $python @argsList
