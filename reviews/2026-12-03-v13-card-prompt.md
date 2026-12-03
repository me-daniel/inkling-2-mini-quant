ROLE: final pre-publication review of a Hugging Face model card and its file changes for a quantized GGUF (Inkling 2 Mini, a looped mixture-of-experts model). The owner wants to know if everything is now as it should be before merging. Reply in at most 10 numbered points, most important first. Label each: error (wrong or unsupported by the sources below), unclear (a normal reader would not get it), or fine. Say exactly what to change, with replacement wording where useful. "Fine as is" is a valid answer. No more than 2 questions at the end, only if needed.

Checks wanted:
1. Every number and claim in the card against the sources below. Flag anything not backed by them.
2. Clarity for a normal reader who downloads GGUFs: jargon, confusing sentences, figures that need explaining.
3. Consistency: file names, sizes, which file is recommended, sidebar and -hf behaviour, old-version text.
4. Anything that would embarrass the release if a reader checked it, including fairness to Unsloth and DASLab.
5. Tone: short, plain, human; not advertising competitors, not overclaiming.

## Facts about the change (pull request on the HF repo, not yet merged)
- New file under an existing name: Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf, 11,658,506,368 bytes (11.66 GB), sha256 e4cd4125...f1c1, checked on the Hub. Until now that name held a byte copy of the older "refined2" file (11,566,703,648 bytes). The owner chose to keep the 11.6G name (rounding 11.66 down) so that `-hf` without a tag and existing links pick up the new file.
- llama.cpp `-hf repo` without a tag: looks for Q4_K_M, then Q8_0, then takes the first GGUF in the repo's (alphabetical) file list. The repo's GGUFs after the change: Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf, Inkling-2-Mini-Metal-8.9G-IQ2_XXS.gguf, Inkling-2-Mini-Metal-8.9G.gguf, Inkling-2-Mini-Metal-refined.gguf, Inkling-2-Mini-Metal-refined2.gguf, Inkling-2-Mini-Metal.gguf (v1, 11,514,054,944 bytes).
- Deleted in the PR: Inkling-2-Mini-Metal-IQ3_XXS.gguf and Inkling-2-Mini-Metal-refined2-IQ3_XXS.gguf (byte copies of v1 and refined2 that existed only so the HF sidebar, which reads the quant label from the file name, listed them). Goal: the sidebar lists only the two recommended files.
- Unsloth UD-IQ3_XXS: 11,663,310,784 bytes. It also keeps the layer 0-19 expert down projections in native NVFP4.
- Our NVFP4 down projections were repacked from the original checkpoint; a check decoded every value and found them bit-identical to the original weights.
- llama.cpp runs NVFP4 on Metal from build b12672 (merged 23 Nov 2026). Before that, NVFP4 tensors fell back to CPU on Macs; the v1 speed claims (3.3x prompt, 1.75x generation vs Unsloth; depth-speed figure) were measured on 21 Nov on a build without it.
- Calibration text of the refiner: WikiText-2 train, prose, chat conversations, Python and Rust code. Layers 0 and 4 gate_up are not refined (refiner doesn't support those types); 22 gate_up tensors are refined. The refiner's start is a GPTQ-style error-feedback pass. The bit layout was chosen by adding up measured per-block costs (additivity, in the spirit of the linearity theorem, arXiv 2411.17525).
- Test design (registered before the test text was collected): five areas x 12 documents x 4 chunks of 1,024 tokens. Python/JavaScript: files from popular GitHub repos by star order (first six at their last commit before 2023, last six from files added since 2025), repos not used before. English: newly created Wikipedia articles. German: 12 established long Wikipedia articles chosen by a seeded hash order. Maths: recent arXiv papers. KL against the Q8_0 of the original, 3 loop passes. Statistic: exp of weighted mean over areas of mean per-chunk log KL ratio (ours/Unsloth); German weight 1/2, others 1; paired bootstrap over documents, 10,000 resamples. Pass rule: ratio <= 0.97 and upper 95% bound < 1.
- DASLab comparison (27 Nov, earlier test set, 5 areas): their largest file ISTA IQ3_S 11.425 GB, mean KL per area python 0.02133, javascript 0.02400, german 0.04549, english 0.03713, math 0.02823; our previous file refined2 (11.567 GB): 0.01474, 0.01788, 0.03028, 0.02545, 0.02147. The new file was not run against DASLab's files.
- Stability check of the new file: GSM8K 30/30 (reference Q8_0 30/30), tool calls 5/5 valid, needle found at 16K, 10 long generations with no repetition loops (min distinct-4-gram 0.9875).
- Figures in the card: hero.svg (architecture banner, unchanged); v13-comparison.png (new: horizontal bars "% less drift than Unsloth" per area with 95% whiskers, an "All five areas" bar 6.9% less, maths bar "1.3% more, a tie"; title "Ours drifts 6.9% less from the original than Unsloth's UD-IQ3_XXS"; footer: "Both files are 11.66 GB; ours is 5 MB smaller. 'All five areas' counts German at half weight, as fixed before the test. Measured against the original's exact weights instead of Q8_0: 7.9% less (95% interval 5.5 to 10.2)." Per-area intervals: python 0.876 [0.829, 0.927], english 0.895 [0.859, 0.937], german 0.938 [0.907, 0.971], javascript 0.940 [0.882, 0.999], maths 1.013 [0.972, 1.048]); depth-speed.png (v1 vs Unsloth vs AtomicChat speed by context depth, 21 Nov); per-pass.png (KL of 2-bit on pass 1 only 0.0189, pass 2 only 0.0198, pass 3 only 0.0159, sum 0.0546, all three in one run 0.0620; title "All three passes at 2-bit cost 1.14 times the sum of the single passes").

## Source: results/a31/a31.md (registered result)
# Amendment 31: a30-r vs UD-IQ3_XXS on A5 (confirmatory)

Built by `analysis/a31.py` from `logs/ppl-a5-*-P3.log` (`scripts/a31-a5-score.sh`). KL against Q8_0 logits, P = 3, -c 1024, 5 domains x 12 documents x 4 chunks; weights german 1/2, others 1 (amendment 31 note 3).

- G(a30-r / UD), registered weights: 0.931 [0.909, 0.952]
- Rule (G <= 0.97 and upper bound < 1): met (a30-r closer)
- G at German weight 1: 0.931 [0.911, 0.951]
- Chunks dropped (non-positive or non-finite KL): 0

| domain | weight | a30-r / UD | mean KL a30-r | mean KL UD |
|---|---|---|---|---|
| python | 1 | 0.876 | 0.01283 | 0.01415 |
| javascript | 1 | 0.940 | 0.01016 | 0.01076 |
| german | 0.5 | 0.938 | 0.02436 | 0.02599 |
| english | 1 | 0.895 | 0.02068 | 0.02328 |
| math | 1 | 1.013 | 0.01774 | 0.01764 |

## Source: results/a32/a32.md (against the exact original weights)
# Amendment 32: A5 against the exact reference (descriptive)

Built by `analysis/a32.py` from `logs/ppl-a5x-*-P3.log` (`scripts/a32-exact.sh`). Reference: `models/ref-exact.gguf`, the release's own weights (NVFP4 experts 0-19 repacked bit for bit, the rest BF16), on vendor/llama.cpp-nvfp4, Metal, P = 3.

- G(a30-r / UD) against the exact reference, registered weights: 0.921 [0.898, 0.945] (dropped chunks: 0)
- same at German weight 1: 0.922 [0.900, 0.944]
- the registered A5 result against Q8_0, for comparison: 0.931 [0.909, 0.952]

Mean KL to the exact reference per domain:

| domain | Q8_0 | a30-r | UD | a30-r / UD (exact ref) | a30-r / UD (Q8_0 ref) |
|---|---|---|---|---|---|
| python | 0.00313 | 0.01271 | 0.01381 | 0.888 | 0.876 |
| javascript | 0.00264 | 0.01012 | 0.01076 | 0.920 | 0.940 |
| german | 0.00226 | 0.02430 | 0.02623 | 0.930 | 0.938 |
| english | 0.00230 | 0.02031 | 0.02317 | 0.885 | 0.895 |
| math | 0.00288 | 0.01761 | 0.01769 | 0.990 | 1.013 |

Q8_0's mean KL to the exact reference is 15.5% of a30-r's and 14.4% of UD's (unweighted means over the five domains).

## The card (README.md in the PR), verbatim

---
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: quantized
license: apache-2.0
tags:
- gguf
- llama.cpp
- inkling2_loop
- apple-silicon
---

# Inkling 2 Mini, Metal GGUF (11.6 GB)

![Inkling 2 Mini runs layers 6 to 17 three times on the same expert weights](figures/hero.svg)

Inkling 2 Mini is a mixture-of-experts model with a loop: layers 6 to 17 run three times on the same weights. This is an 11.66 GB GGUF of it, built and tested on a Mac.

It is closer to the original model than Unsloth's UD-IQ3_XXS, and a little smaller. We fixed the test and its pass mark before we collected the test text. On new text in five areas it drifts 6.9% less from the original than Unsloth's file.

Download `Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf`.

## Results

KL measures how far a file's answers drift from the original model. Lower is better. The test text was never used for any of our choices: code from popular GitHub repos, Wikipedia articles and arXiv papers, 12 documents per area.

| KL on test text | This file | Unsloth | Difference |
|---|---|---|---|
| Python code | 0.01283 | 0.01415 | 12% lower |
| JavaScript code | 0.01016 | 0.01076 | 6% lower |
| German Wikipedia | 0.02436 | 0.02599 | 6% lower |
| English Wikipedia | 0.02068 | 0.02328 | 10% lower |
| Maths papers (arXiv) | 0.01774 | 0.01764 | about the same |

![Ours against Unsloth's UD-IQ3_XXS on new text in five areas](figures/v13-comparison.png)

- Overall: 6.9% less drift (95% CI 4.8% to 9.1%). The pass mark, set before testing, was at least 3% less with the whole CI above zero.
- The differences are averaged chunk by chunk, so they differ a little from the ratio of the two averages in the table.
- German counts half because most users don't use it. At full weight the result is the same: 6.9% less.
- The reference is the 8-bit version of the original. Against the original's exact weights the gap is a bit larger: 7.9% less drift (95% CI 5.5% to 10.2%).
- Maths is a tie. That's where we'd improve next.
- Sanity checks passed: 30 of 30 grade-school maths problems, 5 of 5 tool calls, a fact found 16K tokens deep, and no repetition loops in 10 long answers.
- The expert down projections of layers 0 to 19 stay in NVFP4, the format the original model ships in, taken bit for bit from the original weights (Unsloth's file does the same). They run on the Mac GPU with llama.cpp b12672 or newer.

## How we made it

1. Bits where they matter: we measured what shrinking each part of the model costs, the looped core included, and spent the bits where the loss was biggest.
2. Better rounding: for most expert tensors, a refiner picks the codes that keep the layer's output closest to the original on real text (Wikipedia, chats, prose, Python and Rust).
3. We want to credit IST Austria's [DASLab](https://huggingface.co/ISTA-DASLab), since both steps build on their work: the layout assumes errors from different layers add up, following their [linearity theorem](https://arxiv.org/abs/2411.17525), and the refiner starts from their [GPTQ](https://arxiv.org/abs/2210.17323) error-feedback rounding. DASLab also published their own [Inkling 2 Mini GGUFs](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF). Their largest is 11.4 GB. On 27 Nov our previous file was already closer than it on all five text areas.

## Earlier versions

v1 (`Inkling-2-Mini-Metal.gguf`, 21 Nov) ran fully on the Mac GPU with stock llama.cpp. At the time it read prompts 3.3x and generated 1.75x as fast as Unsloth's UD-IQ3_XXS, whose NVFP4 tensors fell back to the CPU. llama.cpp has run NVFP4 on the Mac GPU since b12672, so that speed gap is gone. The figure below is from 21 Nov and shows v1's speed at that time.

![Speed as the context fills up](figures/depth-speed.png)

The other older files (`refined`, `refined2`) stay in the repo. Their tests are in the [changelog](https://github.com/me-daniel/inkling-2-mini-quant/blob/main/CHANGELOG.md).

## Use

Use a llama.cpp build with Inkling 2 support, b12672 or newer for full GPU speed.

```sh
llama-cli -m Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf -ngl 99 --jinja -c 32768 --temp 1.0 --reasoning-budget 16384
```

Temperature 1.0 is the release default. The base model card warns about long reasoning loops, so the command caps thinking at 16K tokens. `llama-server -hf Me-Daniel/Inkling-2-Mini-Metal-GGUF` without a tag loads this file. The sidebar lists only the two recommended files: this one and the 8.9 GB file for 16 GB Macs (`Inkling-2-Mini-Metal-8.9G-IQ2_XXS.gguf` is a byte-identical copy of `Inkling-2-Mini-Metal-8.9G.gguf`). The older files are under Files.

## Which Mac

- 24 GB or more: fits comfortably, with room for a 16K context and other apps.
- 16 GB: use [Inkling-2-Mini-Metal-8.9G.gguf](https://huggingface.co/Me-Daniel/Inkling-2-Mini-Metal-GGUF/blob/main/Inkling-2-Mini-Metal-8.9G.gguf) (see below). The larger files are possible after raising the GPU memory limit, with a short context and little RAM left for other apps. macOS lets the GPU use only about two thirds of RAM by default, which is less than they need:

```sh
sudo sysctl iogpu.wired_limit_mb=13000   # resets on reboot
```

Measured on our Mac with the 11.5 GB v1 file, the whole process peaked at 13.9 GB with the context filled to 16K tokens.

### For 16 GB Macs: Inkling-2-Mini-Metal-8.9G.gguf

- The files above need more than the 11.45 GB a 16 GB Mac gives the GPU by default. This one is 8.93 GB and leaves room for 8K context (16K is projected, untested on 16 GB hardware).
- Use it only if the files above don't fit: its KL on held-out WikiText is 0.0703, against 0.0285 for the 11.5 GB v1 file.
- It is the closest to the original among the all-Metal files we tested at or under 9 GB. Unsloth's UD-IQ2_XXS is closer per byte; with llama.cpp as of 21 Nov 2026 it runs 7 expert tensors off the GPU, and this file reads prompts 1.67x and generates 1.51x as fast. Newer llama.cpp versions run those tensors on Metal, and the difference does not hold there.
- Own encoding with a different recipe from the files above. Method, tests and numbers: [inkling-2-mini-under10](https://github.com/me-daniel/inkling-2-mini-under10).
- sha256 `a01a915627faad63ffef439fbdaf12cce189dcb864952c00150e073d859bbca9`

```
llama-server -m Inkling-2-Mini-Metal-8.9G.gguf -ngl 99 --jinja -c 8192 --port 8080
```

## Research background

We made these files alongside a research pilot on looped models: we put quantization error on one pass at a time to see how errors add up across the three passes. Each pass costs about the same, and all three together cost more than the sum of the single passes. Write-up: [REPORT.md](REPORT.md).

![Each pass alone at 2 bits, their sum, and all three passes at once](figures/per-pass.png)

## Limits

- KL measures how closely a file matches the reference model's outputs. Task quality needs its own test.
- One machine and one llama.cpp build.
- The comparisons cover the files we tested, on the dates given.

## Provenance

- Base model: `thinkingmachines/Inkling-2-Mini` at revision `ed40e7d`, importance matrix from `ggml-org/Inkling-2-Mini-GGUF`.
- sha256 of this file: `e4cd4125f91afbbfdbb8bde92cb70bde89258ebb32bceaa3e84548c8dba9f1c1`.
- Every number comes from the run logs via scripts. Code, the pre-registration and its dated changes are on [GitHub](https://github.com/me-daniel/inkling-2-mini-quant).
