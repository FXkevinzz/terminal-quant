# Registers (or updates) the weekday session recorder (GEX levels of ES and NQ) for the current Windows user.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_recorder_task.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_recorder_task.ps1 -Remove
#
# Starts at 09:15 New York and records every minute until 16:05 NY, without
# the web app. Windows triggers use local time while New York switches to
# daylight saving time, so the task fires at both local times that can match
# 09:15 NY; scripts.record_session exits at once outside the session, and a
# second start while one is running is ignored (MultipleInstances IgnoreNew).
# ATAS must be open with the ES and NQ Options Boards. No administrator rights.

param([switch]$Remove)

$ErrorActionPreference = "Stop"
$TaskName = "TradingQuant - Grabador sesion NY"
$AtNY = "09:15"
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

$nyZone = [System.TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
$localZone = [System.TimeZoneInfo]::Local
$target = [datetime]::ParseExact($AtNY, "HH:mm", $null)
$times = @()
foreach ($month in 1, 7) {
    $nyMoment = [datetime]::new(2027, $month, 15, $target.Hour, $target.Minute, 0, [System.DateTimeKind]::Unspecified)
    $local = [System.TimeZoneInfo]::ConvertTime($nyMoment, $nyZone, $localZone)
    $times += $local.ToString("HH:mm")
}
$times = $times | Sort-Object -Unique

$command = "Set-Location -LiteralPath '$Root'; `$env:PYTHONIOENCODING='utf-8'; & '$Python' -m scripts.record_session --log '$LogDir\recorder.log'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$triggers = foreach ($time in $times) { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $time }
# A missed start (PC off) runs as soon as the PC is on and still records the rest of the session.
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 8) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun -StartWhenAvailable -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings `
    -Description "Graba cada minuto los niveles GEX (walls, flip, régimen, expected move) de ES y NQ desde ATAS entre las 09:15 y las 16:05 de Nueva York." -Force | Out-Null

Write-Host "Tarea '$TaskName' registrada: lunes a viernes a las $($times -join ' y ') (hora local) -> graba de 09:15 a 16:05 NY."
Write-Host "Registro: $LogDir\recorder.log"
