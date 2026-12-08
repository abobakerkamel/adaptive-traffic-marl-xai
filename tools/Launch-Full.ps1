$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'runtime\python\python.exe'
if (-not (Test-Path $py)) { $py = Join-Path $env:LOCALAPPDATA 'ATv\Scripts\python.exe' }
if (-not (Test-Path $py)) { $cmd = Get-Command python -ErrorAction SilentlyContinue; if ($cmd) { $py = $cmd.Source } }
if (-not $py -or -not (Test-Path $py)) { Write-Host 'Python not found. Run Setup_Full_Local.cmd first.'; exit 1 }
$env:PYTHONPATH = Join-Path $root 'source\src'
$sumo = Join-Path $root 'runtime\sumo'
if (Test-Path $sumo) { $env:SUMO_HOME = $sumo }
$busy = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $_.LocalPort })
$port = (8000..8020 | Where-Object { $busy -notcontains $_ } | Select-Object -First 1)
if (-not $port) { Write-Host 'No free port in 8000-8020.'; exit 1 }
$work = Join-Path $root 'data\final'; if (-not (Test-Path $work)) { $work = Join-Path $root 'data\smoke' }
$null = New-Item -ItemType Directory -Force -Path (Join-Path $root 'runtime')
$p = Start-Process -FilePath $py -ArgumentList @('-m','traffic_rl','serve','--host','127.0.0.1','--port',"$port",'--workdir',$work) -WorkingDirectory (Join-Path $root 'source') -WindowStyle Minimized -PassThru
$p.Id | Out-File -Encoding ascii (Join-Path $root 'runtime\server.pid')
$ok = $false
for ($i = 0; $i -lt 40; $i++) { Start-Sleep -Milliseconds 500; try { $r = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$port/api/health" -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {} }
if (-not $ok) { Write-Host 'Server did not become healthy.'; Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; exit 1 }
Start-Process "http://127.0.0.1:$port/"
Write-Host "Running at http://127.0.0.1:$port/  (use Stop_Local.cmd to stop)"
