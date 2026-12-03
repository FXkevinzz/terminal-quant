# Registers (or updates) the weekday market-brief task (Telegram) for the current Windows user.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_brief_task.ps1              # 09:15 New York
#   powershell -ExecutionPolicy Bypass -File scripts\install_brief_task.ps1 -AtNY 09:00
#   powershell -ExecutionPolicy Bypass -File scripts\install_brief_task.ps1 -Remove
#
# Windows triggers use local time while New York switches to daylight saving
# time, so the task fires at both local times that can match the New York
# hour and scripts.send_brief --at-ny sends only from the one that does
# (once per day). ATAS should be open for the GEX part; without it the brief
# still carries the volatility plan. No administrator rights are needed.

param(
    [string]$AtNY = "09:15",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$TaskName = "TradingQuant - Analisis apertura NY"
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

# Local times equal to the New York time in standard time and in daylight saving time.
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

$command = "Set-Location -LiteralPath '$Root'; `$env:PYTHONIOENCODING='utf-8'; & '$Python' -m scripts.send_brief --at-ny $AtNY --log '$LogDir\brief.log'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
$days = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$triggers = foreach ($time in $times) { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $time }
# WakeToRun wakes a sleeping PC; StartWhenAvailable runs a missed trigger as soon as the PC is on
# (send_brief only sends until 45 min after the New York time, so a late run near noon does nothing).
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 15) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings `
    -Description "Envía por Telegram el análisis (GEX de ATAS, plan de volatilidad HAR, guardián) a las $AtNY de Nueva York." -Force | Out-Null

Write-Host "Tarea '$TaskName' registrada: lunes a viernes a las $($times -join ' y ') (hora local) -> envía a las $AtNY NY."
Write-Host "Registro: $LogDir\brief.log"

