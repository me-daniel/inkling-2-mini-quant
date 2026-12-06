# Technical review: patch 0014 (dense input dump) and scripts/attn-comp.py (Sol, medium)

Read: patches/llama.cpp-pending/0014-*.patch (applied in vendor/llama.cpp-vg, tools/imatrix/imatrix.cpp), scripts/attn-comp.py,
scripts/a33-attc.sh, and the CHANGELOG entry "### Amendment 33, compensating attention". Do not open private/.

Goal: for attn_v / attn_output (Q8_0) find W' minimising ||W' X_q^T - W X_r^T|| where X_r are the inputs the Q8_0
reference sees and X_q the inputs our quantized file sees on the same tokens and visits; W = the shared Q8_0 weights.
Check, with file:line evidence:
1. Row alignment: does the dump give the same row order for the two models (ubatch splits, the `src1->ne[1] < 16` skip,
   looped visits, i2/i3 loops, graph differences between a Q8_0 and an IQ2-expert file, Metal vs host copies)? Any case
   where rows shift silently? Is the cosine check (median 0.8 floor) enough?
2. The solve: is W* = W + alpha W (G_qr^T - G_qq)(G_qq + lam Diag G_qq)^-1 the damped least-squares solution for that
   objective with rows as tokens (G_qq = X_q^T X_q, G_qr = X_q^T X_r)? Transposes in np.linalg.solve; out_err formula.
3. gguf-py: shapes of t.data / dequantize / quantize for Q8_0 2D tensors; GGUFWriter add_tensor with raw_dtype and the
   later splice; anything that would write the wrong shape or byte order.
4. Held-out choice: last 20% of each dump as held-out; any leakage or bias; float32 Gram accumulation precision over
   ~60K rows of 3072.
5. Anything that would make the KL result mean something else.
Numbered findings with severity (blocker, fix, note) and file:line. Under 600 words.
