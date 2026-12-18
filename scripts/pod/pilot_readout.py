"""Pilot readout for scripts/pod/mt.sh (amendment 43): cases, accuracy, harness errors and suspected tool-call parse
failures in results/bfcl-inspect/NAME/*.eval. A parse failure is suspected when an assistant turn carries no parsed
tool call but its text holds the template's tool marker or a raw {"name": ...} call (the model tried to call a tool
and llama-server's parser did not turn it into one). Prints one line and exits 1 if the harness, not the model,
would decide the score: errors over 10% of cases, suspected parse failures in over 10% of cases, or accuracy outside
10-60% (Ora's card: 33.0; the Mac smoke: 6 of 15).

    python -I scripts/pod/pilot_readout.py NAME
"""
import glob
import re
import sys

from inspect_ai.log import read_eval_log

RAW = re.compile(r'content_invoke_tool|\{\s*"name"\s*:\s*"[A-Za-z_]')
name = sys.argv[1]
seen, right, errs, pf_cases, turns, pf_turns = set(), 0, 0, 0, 0, 0
for f in sorted(glob.glob(f"results/bfcl-inspect/{name}/*.eval")):
    for s in read_eval_log(f).samples or []:
        if s.id in seen:
            continue
        seen.add(s.id)
        if s.error or not s.scores:
            errs += 1
            continue
        v = next(iter(s.scores.values())).value
        right += int(v == 1 or v == "C")
        bad = 0
        for m in s.messages:
            if m.role != "assistant":
                continue
            turns += 1
            if not getattr(m, "tool_calls", None) and RAW.search(m.text or ""):
                bad += 1
        pf_turns += bad; pf_cases += int(bad > 0)
n = len(seen)
acc = 100 * right / n if n else 0
print(f"{name}: {n} cases, accuracy {acc:.1f}, harness errors {errs}, suspected parse failures in {pf_cases} cases "
      f"({pf_turns} of {turns} assistant turns)")
sys.exit(1 if n == 0 or errs > 0.1 * n or pf_cases > 0.1 * n or not 10 <= acc <= 60 else 0)
