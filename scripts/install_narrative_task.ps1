# Registers (or updates) the task that sends the narrative of the day to Telegram.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_narrative_task.ps1            # 12:30 local, weekdays
#   powershell -ExecutionPolicy Bypass -File scripts\install_narrative_task.ps1 -At 13:00
#   powershell -ExecutionPolicy Bypass -File scripts\install_narrative_task.ps1 -Remove
#
# The narrative reads the live 1-minute bars of ATAS, so ATAS must be open. A
# missed run (laptop off or asleep) runs as soon as the laptop is on, but
# scripts.send_narrative only sends within an hour of the set time; if
# Telegram is unreachable it retries every 10 minutes, up to 3 times.

param(
    [string]$At = "12:30",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$TaskName = "TradingQuant - Narrativa del dia"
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

$command = "Set-Location -LiteralPath '$Root'; `$env:PYTHONIOENCODING='utf-8'; & '$Python' -m scripts.send_narrative --at-local $At --log '$LogDir\narrative.log'; exit `$LASTEXITCODE"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 15) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 10)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Envia por Telegram la narrativa de la sesion de Nueva York (tramos de 30 min) a las $At hora local." -Force | Out-Null

Write-Host "Tarea '$TaskName' registrada: lunes a viernes a las $At (hora local)."
Write-Host "Registro: $LogDir\narrative.log"
