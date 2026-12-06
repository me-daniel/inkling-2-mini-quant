#!/bin/sh
# Amendment 33: Mt for the pilot arms and the rival (CL "set Mt", ~11:10), after their DV and M jobs. Resumes.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/a33-(dn|pnf|rival)\.sh|scripts/dl-abenzerps\.sh" > /dev/null; do sleep 60; done
sh scripts/gpuq.sh "a33-p-dn-g Mt" "a33-p-dn-nf Mt" "a33-p-dn-ud Mt" "a33-p-nf Mt" "abenzerps-IQ2_XS Mt"
