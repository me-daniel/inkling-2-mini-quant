# Technical review of the post-B plan: sol, 28 Nov 2026

Model: gpt-6.2-sol via codex-ask.sh, effort xhigh. Prompt: `reviews/2026-11-28-after-b-prompt.md` (B interim numbers at about 20:20).

## Reply (verbatim)

1. [measured] The 0.5 bpw step is correct, but the cap rules out all four promotions even with the head downgrade. IQ2_S and IQ3_XXS use 82 and 98 bytes per 256 weights, so the step is 42,467,328 bytes and U costs 169,869,312 bytes. UD leaves 96,595,776 bytes of headroom. A pair leaves 11,661,120 bytes before the head downgrade, and U plus that downgrade still exceeds the cap by about 15.3 MB. Check final serialized sizes. [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)

2. [needs source] The file-size ledger leaves about 2.4 MB unexplained on the stated figures. Attention accounts for roughly 99 MB of the 96.6 MB total difference, and UD’s 24 per-expert F32 scale vectors add only about 12 KB. Reconcile exact tensor names, shapes, types, payloads, metadata and padding. Verify the effective down weights, including external scales, before treating them as identical. [GGUF layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/gguf.h)

3. [inference] The interim result for X is a forecast. Under log additivity, four 1.037 penalties give \(0.941(1.037)^4 \approx 1.088\). Break-even requires the four penalty ratios to average about 1.015 geometrically. Finish all five demotion runs on matched DV documents, rank by KL penalty since byte savings are equal, and score X intact. Apply the registered 0.97 rule if X is a release candidate.

4. [inference] The donor swaps estimate each group’s effect on the v2c-A background. Add the joint swap to make a 2×2 and estimate the interaction on log G with a paired document bootstrap. Compare the joint swap directly with UD to check for a residual gap. Verify that the runtime consumes the donor scales in the intended expert order. A claim about the encoder itself requires matching source weights, formats, and scale handling.

5. [needs source] Step 2(a) measures a splice from the Q8_0 reference file if those tensors are copied directly. Specify the source and method for both attention groups and the head. Stock Q8_0 ignores imatrix weights and rounds after block scaling when it encodes weights. For a precision-only comparison, generate both formats from the same source. Treat CPU embedding placement as a property of the pinned build and verify it in the load log. [Q8_0 encoder](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) · [Model loader](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp)

6. [inference] Summed log G is a screening heuristic, and intact DV scores determine whether the shortlisted builds meet the DV gate. The roughly 2% residual on S used stock codes and a different dataset and scale, so its sign and size may change. Include feasible single edits in the ranking, use the second build for a materially different combination if rankings are close, and record each build’s observed-minus-predicted log G.

7. [inference] About 15 adaptive DV looks can make the winning DV estimate optimistic, while an independent A4 can still confirm the frozen winner. Finish scores before applying the DV rule. Freeze the file, A4 sampling and success rule before inspecting A4. Exclude overlap with DV and calibration data, then score the frozen candidate and declared comparators on identical A4 chunks once. [Adaptive holdout analysis](https://arxiv.org/abs/1506.02629)

8. [inference] The release gate establishes a 3% point-estimate improvement over v2c-A plus evidence of some improvement. At exactly 0.97, the implied DV ratio versus UD is \(0.97\times1.068=1.036\). Prespecify a direct paired A4 comparison with UD if beating UD is the objective. If the claim is an improvement of at least 3% over v2c-A, require the A4 upper bound to be at most 0.97.

9. [needs source] Verify that the scoring harness exports actual per-chunk KL. Upstream llama.cpp’s KL progress rows are cumulative, its cached reference is approximate, and its 1024-token path scores 511 positions. Check the pinned implementation against full-vocabulary KL on a subset, specify handling of nonpositive chunk values before taking logs, and resample the same document IDs across arms within each fixed domain. [llama.cpp KL implementation](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/perplexity.cpp)

10. [inference] The layer comparisons conflate visit count with layer identity and executed depth. Layers 5 and 6 border loop entry, while 17 and 18 border loop exit, and layer 17 already uses IQ3_XXS. At fixed P = 3, apply the same promoted layer-6 tensor on each visit individually and then on all three visits. That tests the effect of reusing that tensor at its actual execution positions. Use matched baselines and refinement for any boundary comparison.
