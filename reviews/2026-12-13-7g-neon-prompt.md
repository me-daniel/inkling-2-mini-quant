# 7.7 GB tier plateau: cut or pick (Neon high)

Goal (owner): a GGUF of Inkling 2 Mini (24 layers, 128 routed experts per layer, looped: P = 3 passes) under the two public 7.76 GB files, for 10 GB GPUs. Rivals: Unsloth UD-IQ1_S (7,764,293,056 B) and Ora 2.4bpw (7,764,270,688 B). "Beat" means closer to the Q8_0 reference in KL on our selection sets (Mt: model-written chat, 53 chunks; DV: documents, 5 domains), then confirmed on sets that did not pick the file (A5 documents, Fc 580 fresh chats, B5 158 held-out tool calls). Compute is scarce: the Mac's GPU is shared and the owner gave this tier "little compute"; one block of 3-4 GPU-h was just used.

Facts (measured unless labelled):
- Both rivals share one layout outside the gate_up experts: same attention/embedding/output types (output and token_embd IQ4_XS, 0.246 GB each), down projections Q2_0 except NVFP4 in layer 9. gate_up totals are equal (4.141 GB). Ora spends more on layers 3, 4, 6 (IQ2_XXS where UD has IQ1_S), Unsloth more on 16-23. No expert tensor is byte-identical between UD-IQ2_XXS (8.49 GB), UD-IQ1_S and Ora, even at the same type.
- Our 8.4 GB file a35-full = UD-IQ2_XXS + our Gram-based code refinement of gate_up in all 24 layers + loop-control tensors stored as BF16 (bit-exact, -56.6 MB). On confirmation it was level with UD-IQ2_XXS on documents (A5 0.999) and 2.6% closer on chat (Fc 0.974 [0.963, 0.985]).
- a41-k1 = a35-full with UD-IQ1_S's tensors at the 12 slots where its layout differs (6 down NVFP4->Q2_0, 6 gate_up one step lower), 7,707,669,952 B. Screen, ratio of KL (lower = closer): DV k1/UD-IQ1_S 1.003 [0.992, 1.015], Mt 1.059 [1.031, 1.086]; k1/Ora DV 0.821, Mt 0.874; Ora/UD-IQ1_S DV 1.222, Mt 1.211. Cutting a35-full to this layout cost 1.32 (DV) and 1.25 (Mt).
- a42-u0 = UD-IQ1_S with BF16 loop tensors: same weights, 7,707,669,952 B (56.6 MB under both rivals). Not scored (expected identical up to kernel numerics).
- Earlier prices at the 11.6 GB tier (amendment 25, DV ratio per change): token_embd one step smaller -61.5 MB -> 1.049; output Q6_K +61.5 MB -> 0.986; two attention groups +32.6 MB -> 0.985; 5 gate_up layers IQ3_XXS +212 MB -> about 0.974. Embedding stays on the CPU in llama.cpp (costs disk, not GPU memory).
- Our refinement needs per-layer Gram captures: last time about 8-9 GPU-h (3 calibration sources x 400-1000 chunks x 24 layers) plus about 6 CPU-h; the Grams were deleted for disk. Refine starts from a file's own codes (--init quant), so it can start from UD-IQ1_S.

Options as I see them:
A. Stop the tier. Report to the owner that UD-IQ1_S is not beaten cheaply; do not publish a trimmed copy of a rival's file (u0) as ours.
B. Refine UD-IQ1_S's own gate_up codes (our method) and spend the free 56.6 MB on two gate_up steps. Cost about 8-9 GPU-h at the old capture size, perhaps 3-4 GPU-h with one source and fewer chunks (guess). Expected gain about 2-4% on chat (inferred from a35-full vs UD-IQ2_XXS), documents level.
C. A cheaper diagnosis first (about 1 GPU-h): why k1 lost on chat. E.g. UD-IQ1_S + a35-full's refined gate_up in only the layers where the refinement helped most, to see whether refined UD-IQ2_XXS codes beat UD-IQ1_S's own codes per layer.
D. Something I have not listed.

Questions:
1. Which option, and why? Cut anything that does not change the owner's decision (publish a 7.7 file or not).
2. If B: the smallest Gram capture that keeps most of the refinement's gain, and a registered "decides:" rule.
3. Is a claim "closer than UD-IQ1_S on chat, level on documents" worth a release at this size, given a 2-4% expected effect and the confirmation cost (about 12 GPU-h last time, trimmed)?
Answer in short numbered points, each with its evidence label (measured / inferred / guess).
