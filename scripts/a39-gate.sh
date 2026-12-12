#!/bin/sh
# Starts scripts/a39-expert.sh once ~/GitHub/.gpu.priority is absent or reads "inkling" (compute manager, 9 Dec).
P=$HOME/GitHub/.gpu.priority
until [ ! -e "$P" ] || [ "$(cat "$P" 2>/dev/null)" = inkling ]; do sleep 120; done
exec sh "$(dirname "$0")/a39-expert.sh"
