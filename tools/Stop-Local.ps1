$root = Split-Path -Parent $PSScriptRoot
$f = Join-Path $root 'runtime\server.pid'
if (Test-Path $f) {
  $id = [int](Get-Content $f | Select-Object -First 1)
  $proc = Get-Process -Id $id -ErrorAction SilentlyContinue
  if ($proc -and $proc.ProcessName -like 'python*') { & taskkill /PID $id /T /F | Out-Null; Write-Host "Stopped server $id." } else { Write-Host 'Recorded server is not running.' }
  Remove-Item $f -Force
} else { Write-Host 'No server started by this folder.' }
