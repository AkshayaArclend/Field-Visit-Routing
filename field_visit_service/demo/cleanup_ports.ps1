# Free ports held by earlier demo runs (stray python servers on 8111-8130).
Get-NetTCPConnection -State Listen -LocalPort (8111..8130) -ErrorAction SilentlyContinue |
  ForEach-Object {
    $procId = $_.OwningProcess
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'python') {
      Write-Host "stopping python on port $($_.LocalPort) (pid $procId)"
      Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
  }
Write-Host "done - ports 8111-8130 cleared of stray python servers"
