# Registers (or updates) the task that sends the session review to Telegram.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_review_task.ps1            # 18:00 local, weekdays
#   powershell -ExecutionPolicy Bypass -File scripts\install_review_task.ps1 -At 19:00
#   powershell -ExecutionPolicy Bypass -File scripts\install_review_task.ps1 -Remove
#
# The review is built by the daily maintenance (16:15 / 17:30) while ATAS is
# connected; this task only sends it, so it works on networks that block the
# ATAS connection. A missed run (laptop off) runs as soon as the laptop is on;
# if Telegram is unreachable it retries every 30 minutes, up to 4 times.

param(
    [string]$At = "18:00",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$TaskName = "TradingQuant - Revision de la sesion"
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

$command = "Set-Location -LiteralPath '$Root'; `$env:PYTHONIOENCODING='utf-8'; & '$Python' -m scripts.send_review --from-saved --log '$LogDir\review.log'; exit `$LASTEXITCODE"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 15) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 4 -RestartInterval (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Envía por Telegram la revisión de la sesión guardada por el mantenimiento diario." -Force | Out-Null

Write-Host "Tarea '$TaskName' registrada: lunes a viernes a las $At (hora local)."
Write-Host "Registro: $LogDir\review.log"
