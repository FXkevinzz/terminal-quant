# Registers (or updates) the watchdog: every 15 minutes it checks the automation
# and tells Telegram what fails and what recovers.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_watchdog_task.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_watchdog_task.ps1 -Remove
#
# Runs every day from 07:30 to 20:00 local time (weekends it only checks the tasks).

param(
    [string]$From = "07:30",
    [int]$Hours = 13,
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$TaskName = "TradingQuant - Vigilante"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "data\clean\quality"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Tarea '$TaskName' eliminada."
    exit 0
}

if (-not (Test-Path $Python)) { throw "No se encontro el entorno virtual: $Python" }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$command = "Set-Location -LiteralPath '$Root'; `$env:PYTHONIOENCODING='utf-8'; & '$Python' -m scripts.watchdog --log '$LogDir\watchdog.log'; exit `$LASTEXITCODE"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
$trigger = New-ScheduledTaskTrigger -Daily -At $From
$repeat = New-ScheduledTaskTrigger -Once -At $From -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Hours $Hours)
$trigger.Repetition = $repeat.Repetition
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 5) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Revisa cada 15 min las tareas de TradingQuant y avisa por Telegram de fallos y recuperaciones." -Force | Out-Null

Write-Host "Tarea '$TaskName' registrada: cada 15 min desde las $From durante $Hours h (hora local)."
Write-Host "Registro: $LogDir\watchdog.log"
