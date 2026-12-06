#!/bin/sh
# One idle-time GPU dispatcher for this repo (Astra trajectory review 4 Dec, point 8): runs the first unfinished job
# of logs/gpu-jobs.txt through scripts/gpuq.sh, then rereads the file, so the file's order is the priority and jobs
# can be added or reordered while it runs. Line format: "[TOKDUMP=1] NAME SET"; '#' starts a comment. A job whose log
# is still incomplete after its run moves to logs/gpu-jobs-failed.txt. One instance at a time (pid file).
cd "$(dirname "$0")/.."
Q=logs/gpu-jobs.txt; PF=logs/gpud.pid
[ -f $PF ] && kill -0 "$(cat $PF)" 2>/dev/null && { echo "gpud already runs ($(cat $PF))"; exit 1; }
echo $$ > $PF
log_of() { # NAME SET [tok] -> the log gpuq.sh writes
    case $2 in DV-*) echo logs/ppl-dv-${2#DV-}-$1-P3.log;; *) [ -n "$3" ] && echo logs/ppl-tok-$1-$2-P3.log || echo logs/ppl-final-$1-$2-P3.log;; esac
}
. scripts/kld-done.sh
done_job() { d=; { [ $2 = Mt ] || [ -n "${3:-}" ]; } && d=logs/kld-tokens-$1-$2.f32; done_log "$(log_of "$@")" $d; }
while :; do
    job=; tok=
    while read -r a b c; do
        case $a in ''|\#*) continue;; esac
        if [ "$a" = TOKDUMP=1 ]; then n=$b s=$c t=1; else n=$a s=$b t=; fi
        done_job $n $s $t && continue
        grep -qx "$a $b${c:+ $c}" logs/gpu-jobs-failed.txt 2>/dev/null && continue
        job="$n $s"; tok=$t; line="$a $b${c:+ $c}"; break
    done < $Q
    [ -z "$job" ] && { sleep 60; continue; }
    TOKDUMP=${tok:-0} sh scripts/gpuq.sh "$job"
    set -- $job; done_job $1 $2 $tok || { echo "$line" >> logs/gpu-jobs-failed.txt; echo "[$(date +%T)] FAILED: $line"; }
done
