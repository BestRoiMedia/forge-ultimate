$ErrorActionPreference='SilentlyContinue'
$ue='C:\Program Files\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
$root = if ($env:PC_MOCAP_ROOT) { $env:PC_MOCAP_ROOT } else { $PSScriptRoot }
$out="$root\poses"; $script="$root\scripts\dump_poses.py"
$env:MOCAP_OUT=$out
$jobs=@(@('vault',"$root\VaultExport\VaultExport.uproject"))
foreach ($job in $jobs) {
  $tag=$job[0]; $env:MOCAP_TAG=$tag
  for ($try=0; $try -lt 400; $try++) {
    $st = Get-Content "$out\$tag.status.json" -Raw | ConvertFrom-Json
    if ($st.finished) { break }
    $p = Start-Process -FilePath $ue -ArgumentList "`"$($job[1])`" -run=pythonscript -script=`"$script`" -unattended -nosplash -nullrdr" -PassThru -WindowStyle Hidden -RedirectStandardOutput "$root\run_$tag.log"
    $started = Get-Date
    while (-not $p.HasExited) {
      Start-Sleep -Seconds 10
      $last = (Get-Item "$out\$tag.jsonl").LastWriteTime
      if (-not $last) { $last = $started }
      if ($last -lt $started) { $last = $started.AddSeconds(600) }  # allow startup and asset discovery
      if (((Get-Date) - $last).TotalSeconds -gt 150) { Stop-Process -Id $p.Id -Force; "$(Get-Date -Format s) killed $tag try $try" | Add-Content "$root\watchdog.log"; break }
    }
    Start-Sleep -Seconds 3
  }
}
'done' | Set-Content "$out\ALL_DONE.txt"
