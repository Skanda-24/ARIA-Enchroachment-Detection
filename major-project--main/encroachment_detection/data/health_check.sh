#!/bin/bash
prev_battery=""
GPU_PAUSE_THRESHOLD=82
GPU_RESUME_THRESHOLD=70

while true; do
  gpu_temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null)
  proc_alive=$(powershell -NoProfile -Command "if (Get-Process -Name python -ErrorAction SilentlyContinue) { 'yes' } else { 'no' }" 2>/dev/null | tr -d '\r')
  free_disk=$(powershell -NoProfile -Command "(Get-Volume -DriveLetter C).SizeRemaining / 1GB" 2>/dev/null | tr -d '\r')
  battery=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Battery).EstimatedChargeRemaining" 2>/dev/null | tr -d '\r')

  alert=""
  if [ "$proc_alive" = "no" ]; then
    alert="${alert}No training process currently running. "
  fi

  if [ -n "$gpu_temp" ] && [ "$gpu_temp" -ge "$GPU_PAUSE_THRESHOLD" ] 2>/dev/null; then
    if [ "$proc_alive" = "yes" ]; then
      powershell -NoProfile -Command "Get-Process -Name python -ErrorAction SilentlyContinue | Stop-Process -Force" 2>/dev/null
      echo "OVERHEAT ALERT: GPU hit ${gpu_temp}C (threshold ${GPU_PAUSE_THRESHOLD}C) -- PAUSED TRAINING (killed python process) to let it cool. Will resume automatically once GPU drops below ${GPU_RESUME_THRESHOLD}C."
      # Wait for cooldown before resuming
      while true; do
        sleep 60
        cool_temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null)
        if [ -n "$cool_temp" ] && [ "$cool_temp" -le "$GPU_RESUME_THRESHOLD" ] 2>/dev/null; then
          echo "COOLDOWN COMPLETE: GPU now ${cool_temp}C, safe to resume training."
          break
        fi
      done
    fi
  fi

  if [ -n "$prev_battery" ] && [ -n "$battery" ]; then
    if [ "$battery" -lt "$prev_battery" ] 2>/dev/null; then
      alert="${alert}Battery still draining (${prev_battery}%% -> ${battery}%%). "
    fi
  fi
  if [ -n "$free_disk" ]; then
    disk_int=${free_disk%%.*}
    if [ "$disk_int" -lt 15 ] 2>/dev/null; then
      alert="${alert}DISK SPACE LOW (${free_disk}GB free). "
    fi
  fi

  if [ -n "$alert" ]; then
    echo "HEALTH ALERT: $alert (gpu=${gpu_temp}C battery=${battery}% disk=${free_disk}GB)"
  fi

  prev_battery="$battery"
  sleep 420
done
