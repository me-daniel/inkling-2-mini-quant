You are reviewing two proposed additions to a quantization study before any of their data exist. Be concrete and critical. Reply in at most 8 numbered points, each labelled measured, inference or guess. Say plainly if an idea should be dropped.

## Setting

- A looped MoE language model: layers 6-17 run three times per token (visits 1, 2, 3, same weights). 128 experts per layer, top-8 routing, routing differs between visits.
- We quantize the fused expert gate_up tensor (2304 x 2304 per expert, IQ3_XXS-type codebook with per-block fp16 scales) and refine its codes on CPU by coordinate descent on J = tr(E H E^T), with E = W_q - W, H = M + 0.1 diag(M), M an input Gram per expert. Experts with fewer than 2304 routed rows are left at their starting codes.
- Metric: G = exp(mean over 5 domains of mean log chunk-KL ratio) against a Q8_0 reference, on a 60-document dev set (DV), with a document bootstrap. G < 1 means closer to the reference.

## Already registered (amendment 27, a pilot on loop layers 6, 7, 8, 12)

- A per-visit capture records for each expert the visit Grams G_p = sum_t z_tp z_tp^T and symmetrised cross Grams C_pq (z_tp = input row of token t on visit p, zero if not routed to the expert on that visit).
- Arm C: M = sum_p G_p + 2 sum_{p<q} C_pq, i.e. the Gram of s_t = sum_p z_tp (weights a = (1, 1, 1)). Control A': M = sum_p G_p (the ordinary pooled Gram). Both refined from the same starting codes and settings, spliced in, scored on DV. An end-to-end capture check passed. Routing overlap: 43-55% of rows meet the same expert on two visits (6% under uniform routing).

## New measurement (descriptive, one layer)

Replacing layer 6's gate_up (IQ2_S) with a better refined IQ3_XXS encoding on only some visits, via per-visit tensor slots (a no-op slot build reproduced the baseline within 1e-5):

| better tensor on | G against baseline |
|---|---|
| visit 1 only | 0.992 [0.981, 1.004] |
| visit 2 only | 0.996 [0.990, 1.002] |
| visit 3 only | 0.998 [0.994, 1.001] |
| all three | 0.985 [0.974, 0.995] |

log G(all) / sum of single-visit log G = 1.080.

## Proposal 1: a third arm W in the same pilot

Same capture, same refiner; M_W = sum_p a_p^2 G_p + 2 sum_{p<q} a_p a_q C_pq with a = (1, 1/sqrt 2, 1/2), i.e. a_p^2 in the ratio 4 : 2 : 1 of the single-visit log gains above. Reasoning: if the KL cost of a visit's output error scales with a per-visit sensitivity s_p, weighting visit p's input by sqrt(s_p) makes the quadratic proxy track that sensitivity. Cost: one more CPU refine and one more DV score (about 1 GPU hour). Rule would be descriptive (G(W / C) and G(W / v2c-A)); no expansion decision rides on it alone.

Questions: Is a_p^2 proportional to the single-visit gains the right mapping, or should it be a_p, or should the cross terms be dropped for W? Is one layer's noisy ratio (visit 2 and 3 intervals include 1) enough to justify the arm, or is it fitting noise? Does the overall scale of M matter given H = M + 0.1 diag(M)? Any confound with the fact that visit-1 error also propagates into visits 2 and 3 (so the single-visit gains already include downstream effects)?

## Proposal 2 (I lean to dropping it): a per-expert scale like the competitor's

The competitor file stores an F32 scale per expert (about 5.7e-5) next to gate_up and quantizes the unscaled weights. My view: a uniform per-expert scale commutes with the block codebook, so it changes reconstructions only through fp16 rounding of block scales, and no block scale is subnormal in either file (measured). So it cannot explain their 4.5% KL edge from same-byte gate_up codes. Is that right, or is there a mechanism I am missing (for example the scale changing which grid points the quantizer's search reaches, or interacting with an importance-weighted search)?

## Proposal 3: a screening tier

Each full DV score costs 56 GPU minutes (4 chunks of 1024 tokens per document). Screen candidate arms on chunk 1 of every document (a quarter of the cost), score only finalists on full DV, keep all registered verdicts on full DV. Any trap (for example chunk 1 being unrepresentative because it has the shortest context)?
