#!/bin/sh
# Freeze the Inkling refinement (PID $1 and its workers) when anything else could be slowed; resume when calm.
P=$1; state=${2:-run}; calm=0  # pass "stop" when starting on a frozen process
pids() { echo "$P $(pgrep -P $P | tr '\n' ' ')"; }
while kill -0 $P 2>/dev/null; do
    free=$(memory_pressure | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')
    warn=$(pmset -g therm 2>/dev/null | grep -vc "No ")
    mine=" $(pids) "
    heavy=$(ps -axo pid=,pcpu= | awk -v m="$mine" '{ if (index(m, " " $1 " ") == 0 && $2 > 250) print $1 }' | head -1)
    busy=0; [ -e "$HOME/GitHub/.gpu.priority" ] || [ "$free" -lt 20 ] || [ "$warn" -gt 0 ] || [ -n "$heavy" ] && busy=1
    if [ $busy = 1 ] && [ $state = run ]; then
        kill -STOP $(pids); state=stop; calm=0
        echo "[$(date '+%H:%M:%S')] STOP free=$free% warn=$warn heavy=$heavy"
    elif [ $busy = 0 ] && [ $state = stop ]; then
        calm=$((calm + 1))
        if [ $calm -ge 2 ]; then kill -CONT $(pids); state=run; echo "[$(date '+%H:%M:%S')] CONT free=$free%"; fi
    fi
    sleep 30
done
echo "[$(date '+%H:%M:%S')] refinement process gone, watch ends"
