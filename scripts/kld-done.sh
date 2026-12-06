# Sourced by scripts/gpuq.sh and scripts/gpud.sh. done_log LOG [DUMP]: 0 if LOG holds a finished KL score and, when a
# per-token dump is expected, DUMP holds every scored token (4 bytes x chunks x (n_ctx - 1 - n_ctx/2)); a failed dump
# write still prints "Mean KLD" (Astra 5 Dec point 10).
done_log() {
    [ -f "$1" ] && grep -q 'Mean *KLD' "$1" || return 1
    [ -z "${2:-}" ] && return 0
    set -- $(sed -n 's/.*computing over \([0-9]*\) chunks, n_ctx=\([0-9]*\).*/\1 \2/p' "$1" | head -1) "$2"
    [ -f "$3" ] && [ "$(stat -f%z "$3")" -eq $(( 4 * $1 * ($2 - 1 - $2 / 2) )) ]
}
