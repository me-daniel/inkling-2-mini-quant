**Bottom line:** From projected `c1-b4 / Ora ≈ 0.99–1.00`, getting to `≤ 0.95` needs ~5% more on `Mt` written tokens. Neither extra `gate_up` sweeps nor `c1-b4` Grams alone will get there cheaply. Run a 12-min diagnostic splice of UD's non-experts onto `c1-b4` first, then combine **Rank 1 (our own dense full-Gram non-expert refiner)** + **Rank 2 (64 MB looped `gate_up` promotion)** for a projected `~0.93–0.95×` Ora in ~5 compute-h (+ ~3–4 eng-h), keeping DV well below Ora (`c1-b1` is already `0.776`; [a33.md](results/a33/a33.md#L50-L52)).

---

### 1. Dense full-Gram refinement of non-experts (`output.weight` + sub-`Q8_0` `attn_*`) on mixed `c1-b4` Grams
- **Expected gain / ROI:** **~3–5%** (`0.95–0.97×`) on `Mt` written tokens, **~1–2%** on DV, **0 B** added *(inferred/guess)*; **~1.5–2.0% per compute-h**.
- **Evidence:**
  - *Measured:* On clean `gate_up` (`m0rk-A-udgu`), UD's non-experts cut `Mt` written tokens by **`0.954`** (`1.096 / 1.149`; [CHANGELOG.md](CHANGELOG.md#L1430-L1432)), larger than `0.969` on the unrefined base—non-experts grow as a share once experts are cleaned.
  - *Measured:* Re-quantizing non-experts with stock `llama-quantize` + `imatrix-gen` gave **`0.999`** (`udgu-negen / udgu`; [CHANGELOG.md](CHANGELOG.md#L1458)). The `-4.6%` non-expert edge is output-aware (full-Gram) encoding, not diagonal imatrix domain.
  - *Measured:* In `c1-A` ([ud-map.tensor-types](configs/ud-map.tensor-types#L1-L178)), `output.weight` is `IQ4_XS` (246 MB) and `L18–23` attention drops to `IQ3_XXS`/`Q4_K`/`Q5_K` (plus `Q5_K`/`Q6_K` in `L0–17`).
  - *Inferred:* With no 128-expert fan-out, all ~40 sub-`Q8_0` dense Grams total `<1 GB` and refine in `<1` wall-h CPU. On `output.weight`, optionally using GPTAQ's asymmetric target $W + \alpha W(G_{qr}^T - G_{qq})H_{qq}^{-1}$ (`c1-b4` vs `Q8_0` pre-head states) also absorbs upstream drift at zero extra bytes.
- **Cost:** **~2–3 compute-h** (~1.5–2 GPU-h single `mixc`+`gen` capture on `c1-b4`, `<1` wall-h CPU) + ~3–4 eng-h (`MUL_MAT` hook in [patch 0008](patches/llama.cpp-pending/0008-imatrix-optional-full-per-expert-input-Gram-capture-.patch#L110-L128) + dense scalar LDLQ in [refine-codes.py](scripts/refine-codes.py#L96-L103)).
- **Test & pass line:** Gate with Rank 4's 12-min splice (`≤ 0.965`); then refine `output.weight` + `L18–23` sub-`Q8_0` `attn_*` on mixed `c1-b4` Grams — **pass if `Mt` written `≤ 0.970` and `DV ≤ 1.005` vs `c1-b4`**.

### 2. Small type promotion inside the 68 MB headroom (`3×` looped `gate_up` `IQ2_XXS → IQ2_XS`)
- **Expected gain / ROI:** **~2.0–3.0%** (`0.97–0.98×`) on `Mt` written tokens and **~1.5–2.5%** on DV *(inferred/guess)*; **~0.8–1.2% per compute-h**, zero code risk.
- **Evidence:**
  - *Measured:* One `0.5 bpw` `gate_up` step is `42.47 MB` ([CHANGELOG.md](CHANGELOG.md#L950)), so `IQ2_XXS → IQ2_XS` (`+0.25 bpw`) is **`21.23 MB`**. Promoting 3 of `c1-A`'s 5 looped `IQ2_XXS` layers (`L6, L7, L8, L12, L14`, 9 visits; [weights.tsv](results/ora/weights.tsv#L53-L117)) uses **`63.70 MB`** (8.996 GB total; `output.weight` `IQ4_XS → Q5_K` is `+72 MB`, just over cap).
  - *Measured:* `m0rk-A-p46` (`+84.9 MB`, `L4+L6` `IQ1_S → IQ2_XXS`) gave `0.968 [0.951, 0.986]` on `Mt` written ([CHANGELOG.md](CHANGELOG.md#L1438)); `U67`/`U812` (`+84.9 MB`, 2 looped layers) gave `0.971`/`0.965` on DV ([prices.md](results/a25/prices.md#L27-L28)).
  - *Inferred:* Scaling ~`-3.2%` per 85 MB to 64 MB yields ~`-2.4%` on both sets (verify 16K Mac fit after). As a free side check, splicing `L18–23` `attn_*` from our existing `Q8_0` (`~45 MB`, 0 CPU-h) tests whether late attention bytes beat a `gate_up` promotion per MB.
- **Cost:** **~2.5 compute-h** (~1.1 GPU-h mixed Grams for 3 layers + ~1.5 wall-h CPU, 0 eng-h).
- **Test & pass line:** Splice `L18–23` `attn_*` from `Q8_0` first (12 GPU-min; keep only if `≤ 0.985` `Mt` written); otherwise promote and refine `L6, L7, L8` `gate_up` to `IQ2_XS` — **pass if `Mt` written `≤ 0.980` and `DV ≤ 0.990`**.

### 3. `c1-b4` activation Grams (sequential) + `--sweeps 1` on the 12 looped `gate_up` layers (bundled)
- **Expected gain / ROI:** **~1.5–2.5%** combined (`~0.5–1.0%` sweep 1 + `~0.5–1.5%` `c1-b4` Grams) on `Mt` written, `~0.5–1%` on DV *(inferred/guess)*; **~0.2–0.3% per compute-h**.
- **Evidence:**
  - *Measured:* [a33-scale.sh](scripts/a33-scale.sh#L55) deletes Grams after batches 1–4, so `--sweeps 1` on batches 1–2 already forces a Gram recapture. Switching `-m` from `cand.gguf` ([gram-gu.sh](scripts/gram-gu.sh#L22)) to `c1-b4` therefore costs 0 extra GPU-h—never run them separately.
  - *Measured:* `--init ldlq` (`--sweeps 0`) already gets **92.3%** of 4-sweep $J_H$ drop; sweep 1 adds only **+4.7%** ([pnf.md](results/a33/pnf.md#L18)). On ~`-11%` looped `gate_up` chat gain, +5% relative drop projects **~0.6–1.2%** *(inferred)*.
  - *Inferred:* `c1-b2` lagging Ora more `beyond 256` (`1.030`) than `first 64` (`1.003`) hints at upstream drift through `IQ1_S` `L0–3` and 3 loop passes, but symmetric `c1-b4` Grams ($G_{qq}$) only fix input covariance/routing shift, not linear bias.
- **Cost:** **~8–9 compute-h** (~4.5 GPU-h recapture of 12 looped layers + ~3.5–4.5 wall-h CPU for `--init quant --sweeps 1` on `gate_up` and 6 `Q2_0` downs, 0 eng-h).
- **Test & pass line:** Run `--sweeps 1` on Batch 0's **on-disk** `cand` Grams (`L7,10,12,15`, 0 GPU-h, ~1.2 wall-h CPU) and recapture Batch 0 on `c1-b4` (~1.5 GPU-h) to separate both — **pass to scale all 12 layers only if combined 4-layer gain `≤ 0.990` `Mt` written and `DV ≤ 1.000`**.

### 4. UD's non-experts (`c1-b4-udne`) — diagnostic gate only, not shippable
- **Expected gain / Cost:** **~3.5–4.6%** (`0.954–0.965×`) on `Mt` written *(measured `0.954` on `m0rk-A-udgu`, inferred on `c1-b4`)*; **0.2 GPU-h**, 0 CPU-h, 0 B.
- **Constraint:** *Measured* repo policy ([a33-udne.sh](scripts/a33-udne.sh#L4), [CHANGELOG.md](CHANGELOG.md#L986)): donor tensors are diagnostic, never shipped.
- **Test & pass line:** Splice UD's non-experts into `c1-b4` immediately — **if `≤ 0.965` on `Mt` written, build Rank 1; if `> 0.980`, skip Rank 1 and prioritize Ranks 2 + 3**.

---

### Ruled out: Refining downs in NVFP4 layers
- **Expected gain:** **~0.0%** *(measured + inferred)*.
- **Evidence:** *Measured* in [weights.tsv](results/ora/weights.tsv#L47-L161) and [CHANGELOG.md](CHANGELOG.md#L922-L941): `c1-A`'s 8 NVFP4 downs (`L5,8,9,11,13,17,18,19`) are a lossless native repack of the checkpoint (`rel = 0.0015–0.0017` vs BF16, `gain ≈ 1.000`). Only `L21` is `IQ4_NL` (1 single-pass layer, `rel = 0.076`, `<0.1%` *guess*).
- **Cost / Test:** **0 h — skip.**

