# Registers (or updates) the daily maintenance task for the current Windows user.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1            # 17:30 local, with Telegram alerts
#   powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1 -At 18:00 -NoNotify
#   powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1 -Remove
#
# The task runs scripts.daily_maintenance from the project folder: it imports
# ATAS data (ATAS must be open), backs up every database outside OneDrive,
# checks data quality and, with alerts enabled, sends a Telegram message only
# when something needs attention. If the PC was off at that time, it runs as
# soon as possible afterwards. No administrator rights are needed.

param(
    [string[]]$At = @("16:15", "17:30"),
    [switch]$NoNotify,
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$TaskName = "TradingQuant - Mantenimiento diario"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "data\clean\quality"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Tarea '$TaskName' eliminada."
    exit 0
}

if (-not (Test-Path $Python)) { throw "No se encontró el entorno virtual: $Python" }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$flags = if ($NoNotify) { "" } else { "--notify" }
# The Python script writes its own UTF-8 log (PowerShell 5 would re-encode piped output).
$command = "Set-Location -LiteralPath '$Root'; `$env:PYTHONIOENCODING='utf-8'; & '$Python' -m scripts.daily_maintenance $flags --log '$LogDir\maintenance.log'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
# 16:15: right after the regular session, usually still at home with ATAS connected
# (it also saves the session review for the 18:00 sender); 17:30: fallback.
$trigger = foreach ($time in $At) { New-ScheduledTaskTrigger -Daily -At $time }
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Importa datos de ATAS, copia y verifica las bases de datos y revisa la calidad de datos." -Force | Out-Null

Write-Host "Tarea '$TaskName' registrada: todos los días a las $($At -join ' y ') (hora local)."
Write-Host "Registro: $LogDir\maintenance.log"
