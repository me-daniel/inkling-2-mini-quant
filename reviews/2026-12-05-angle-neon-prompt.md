ROLE: idea reviewer ("Neon"), high effort. Find a possible new, efficient angle for the 8.5-8.7 GB Inkling 2 Mini file. Web search is allowed (llama.cpp, quantization papers and model cards from 2025-2026), cite URLs you actually opened.

Read first: ~/GitHub/inkling-2-mini-quant/reviews/2026-12-05-context.md, then results/a33/mt-tokens.md, results/a33/heldout.md, docs/plan-9gb-v3.md, reviews/2026-12-04-ideas-neon.md (your last ideas and reviews/2026-12-04-ideas-neon-response.md, the answers; do not repeat rejected ones without new evidence).

The situation: our code refiner equals Unsloth's codes on chat but not better; swapping in Unsloth's gate_up everywhere still leaves 15% of the chat gap (40% of it outside gate_up); chat-text calibration helps chat but costs documents. Budget: idle GPU on a 48 GB M-series Mac, CPU-hours fine, no cloud. Must be our own method (copying a rival's tensors is a diagnostic, not a release).

Give at most 5 angles, ranked by expected gain per compute hour. For each: the idea, why it should close the chat gap specifically, the cheapest test that kills or confirms it (hours), and the risk. Mark measured / inference / guess. Under 800 words.
