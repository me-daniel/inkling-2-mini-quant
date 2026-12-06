# Theory review (Fable, direction, 5 Dec 2026)

Short answer: as written, the hypothesis is already in trouble on our own logs. One arm was never run; it costs an afternoon.

CL = this repo's CHANGELOG.md, u10 = `../inkling-2-mini-under10/CHANGELOG.md`.

1. Sharpest form. UD's file names one calibration input, an imatrix built from a conversation file (measured, CL:183; inference: no other channel). "Calibration domain" must then mean: stock llama-quantize fed UD's imatrix reproduces most of UD's gate_up edge on chat and helps chat more than documents. Competitors:
   - Encoder deficit: UD's codes win on any text, an imatrix swap moves nothing, no file-by-domain tilt.
   - Loop accumulation: swaps are superadditive (measured interaction 6% on Mt, CL:1432; a fifth on M), also without tilt.
   - Template conditioning: the gap sits near the prompt (measured: first 64 written tokens 1.24, beyond 256 1.10, bench-fable 6) and in the non-expert tensors.

2. The premise is partly false. Measured: m0rk-A's codes use the ggml-org imatrix, built from the v6 text (imatrix metadata), and 30% of calib-mixc's characters are model turns in the chat template (whole file, scratch count). We never calibrated on documents only; what is missing is text the model wrote itself.

3. Existing data against "mainly":
   - Three imatrix sources at 2 bits (v6, our capture with 137 conversations, bartowski) moved reasoning traces by under 0.002 of 0.065 (u10:318-321) and WikiText by nothing (u10:27).
   - UD's gate_up codes beat m0rk-A's by 14-20% on our own calibration Gram and by 18-24% on held-out chat (heldout.md:9-10, 16-17). Inference: about four fifths of that edge is domain-general.
   - UD's codes in four layers give 0.975 on documents, 0.944 on written tokens (a33.md:28, mt-tokens.md:8).
   - m0rk-A is already 1.19 of UD on documents (a33.md:26), half the log chat gap.

4. The "3 bits" clause is wrong. Measured against UD, the step from documents to plain chat (M) is 1.095 for v1.3 (0.937 to 1.026), 1.106 for c1-A and 1.111 for m0rk-A (a33.md:24-30, 63-72). The tilt is the same at 3 bits; v1.3 hides it behind a 6% document lead.

5. Decisive test, about 4 h GPU and 30 min CPU (guess from log times). Three gate_up sets from stock llama-quantize at UD's type map (u10 `scripts/pool-map.sh`, 509-601 s each, measured), differing only in `--imatrix`, spliced into m0rk-A:
   - A: ggml-org imatrix (control).
   - B: Unsloth's published `imatrix_unsloth.gguf_file`, 45 MB (measured: `results/a23/audience/tree-unsloth_Inkling-2-Mini-GGUF.json`; guess: UD's own).
   - C: an imatrix captured on calib-gen-A with `--parse-special`.

   Score each on Mt written tokens and DV; finish udgu's DV (queued). Free control: requantize the non-expert tensors with B and byte-compare with UD's (33 of 178 already match, u10:121); identical bytes prove B is UD's imatrix. Risk: B is half our imatrix's size, so check first that it loads and is expert-indexed.

6. Reading, fixed now. R = ln(A/B) / ln(A/udgu) on written tokens; tilt D = ln(B/A) on written tokens minus ln(B/A) on DV; the same for C.
   - Domain predicts R at or above 0.5 and D at or below -0.05.
   - Encoder deficit predicts R at or below 0.15 and |D| under 0.03.
   - Kill line: R below 0.25 for both B and C. Calibration domain is then not the main cause; the Gram mix stays a side option worth a few percent.

7. If it holds: rebuild the starting codes of c1-A's map (8.93 GB) with our own conversation imatrix (v6 conversations plus calib-gen, about 2,700 chunks like UD's), then refine every gate_up layer on document plus chat Grams. Mixed objective (inference): codes minimising (1-λ) document error + λ chat error lose cλ² on documents and gain c(2λ-λ²) on chat, so a small chat share is nearly free. The held-out point (λ about 1/3, chat -11%, documents +3.5% in-sample; heldout.md:19) gives c about 0.20 and a true document cost near 2.3% in Gram error. In KL, from four layers (43% Gram error bought 4%, a33.md:27), that is 4-6% on chat for about 1% on documents over all gate_up layers (guess). The mix cannot cover c1-A's 1.19 against Ora; refining every layer must carry most of it. Forecast (guess): 0.92-1.02 of Ora on chat, about 0.78 on documents. That is level; beating Ora on chat needs the low end.

8. Drop the line if the kill line fires and udgu's DV shows UD's gate_up helping documents at least half as much as chat (forecast from four layers: 0.91 against 0.81, inference). The gap is then encoder quality; in downs and non-experts GPTQ, the refiner (about 1%) and least-squares gain all failed (u10:25, CL:1393, CL:1437). I would stop the 8.5-8.7 GB target and price one arm that needs no hypothesis: the refiner on four gate_up layers of c1-A's map, read on written tokens against Ora. If that falls short, stop the tier or take Ora's route (output-KL scale tuning, days).
