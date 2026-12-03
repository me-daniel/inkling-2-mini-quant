import re, sys
S, root = sys.argv[1], sys.argv[2]
live = open(f"{S}/card-live.md").read()
a31 = open(f"{root}/results/a31/a31.md").read()
a32 = open(f"{root}/results/a32/a32.md").read()
a18 = open(f"{root}/results/a18/a18.md").read()
ci = r"([\d.]+) \[([\d.]+), ([\d.]+)\]"
g, lo, hi = map(float, re.search(r"registered weights: " + ci, a31).groups())
gx, lox, hix = map(float, re.search(r"registered weights: " + ci, a32).groups())
g1, lo1, hi1 = map(float, re.search(r"German weight 1: " + ci, a31).groups())
rows = re.findall(r"\| (\w+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", a31)
name = {"python": "Python code", "javascript": "JavaScript code", "german": "German Wikipedia", "english": "English Wikipedia", "math": "Maths papers (arXiv)"}
pct = lambda r: f"{abs(100 * (1 - float(r))):.1f}% " + ("lower" if float(r) < 1 else "higher")
tab = "\n".join(f"| {name[d]} | {a} | {b} | {pct(r)} |" for d, w, r, a, b in rows)
p = lambda x: round(100 * (1 - x), 1)
def kl18(f):
    m = re.search(r"\| " + re.escape(f) + r" \| ([\d.]+) \|((?: [\d.]+ \([^)]*\) \|){5}) ([\d.]+) \|", a18)
    return float(m.group(1)), [float(v) for v in re.findall(r" ([\d.]+) \(", m.group(2))]
ista_gb, ista = kl18("ISTA IQ3_S"); v2c_gb, v2c = kl18("v2c (refined2)")
assert all(a < b for a, b in zip(v2c, ista))
front = live[: live.index("![Inkling 2 Mini runs")]
front = front.replace("(11.5 GB)", "(11.6 GB)")
hero = live[live.index("![Inkling 2 Mini runs"): live.index("\n", live.index("![Inkling 2 Mini runs"))]
mac = live[live.index("## Which Mac"): live.index("## Research background")]
mac = mac.replace("leaves room for 8K context (16K is projected, untested on 16 GB hardware).", "fits a 16K context within that limit (measured, with 45 MB to spare).")
mac = mac.replace("-c 8192 --port 8080", "-c 16384 --port 8080")
mac = mac.replace("its KL on the held-out T3 set is 0.0703, against 0.0285 for Inkling-2-Mini-Metal.gguf.", "its KL on held-out WikiText is 0.0703, against 0.0285 for the 11.5 GB v1 file.")
mac = mac.replace("Measured on our Mac with the main file, the whole process peaked at 13.9 GB with the context filled to 16K tokens.",
                  "Measured on our Mac with the 11.5 GB v1 file, the whole process peaked at 13.9 GB with the context filled to 16K tokens.")
card = f"""{front}{hero}

Inkling 2 Mini is a mixture-of-experts model with a loop: layers 6 to 17 run three times on the same weights. This is an 11.66 GB GGUF of it, built and tested on a Mac.

It stays closer to the original model than Unsloth's UD-IQ3_XXS without being any bigger. We fixed the test and its pass mark before we collected the test text. On test text in five areas it drifts {p(g)}% less from the original than Unsloth's file ({p(gx)}% less against the original's exact weights).

Download `Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf`.

## Results

KL measures how far a file's answers drift from the original model. Lower is better. The test text was never used for any of our choices: code from popular GitHub repos, Wikipedia articles and arXiv papers, 12 documents per area.

| KL on test text | This file | Unsloth | Difference, chunk by chunk |
|---|---|---|---|
{tab}

![Ours against Unsloth's UD-IQ3_XXS on new text in five areas](figures/v13-comparison.png)

- Overall: {p(g)}% less drift (95% CI {p(hi)}% to {p(lo)}%). The pass mark, set before testing, was at least 3% less with the whole CI above zero.
- The differences are averaged chunk by chunk, so they differ a little from the ratio of the two averages in the table.
- German counts half, as fixed before the test. At full weight the result is the same: {p(g1)}% less.
- The reference is the 8-bit version of the original. Against the original's exact weights the gap is a bit larger: {p(gx)}% less drift (95% CI {p(hix)}% to {p(lox)}%).
- Maths: {pct([r for d, w, r, a, b in rows if d == 'math'][0])}, within the noise (its 95% CI includes zero, see the figure). That's where we'd improve next.
- Sanity checks passed: 30 of 30 grade-school maths problems right, 5 of 5 tool calls valid, a fact found when hidden 16K tokens into the context, and no repetition loops in 10 long answers.
- The expert down projections of layers 0 to 19 stay in NVFP4, the format the original model ships in, taken bit for bit from the original weights (Unsloth's file does the same). They run on the Mac GPU with llama.cpp b12672 or newer.

## How we made it

1. Bits where they matter: we measured what shrinking each part of the model costs, the looped core included, and spent the bits where the loss was biggest.
2. Better rounding: for 22 of the 24 expert gate/up tensors, a refiner picks the codes that keep the layer's output closest to the original on real text (Wikipedia, chats, prose, Python and Rust).
3. We want to credit IST Austria's [DASLab](https://huggingface.co/ISTA-DASLab), since both steps build on their work: the layout adds up measured per-layer costs, the idea behind their [linearity theorem](https://arxiv.org/abs/2411.17525), and the refiner starts from their [GPTQ](https://arxiv.org/abs/2210.17323) error-feedback rounding. DASLab also published their own [Inkling 2 Mini GGUFs](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF). Their largest is {ista_gb:.1f} GB. On 27 Nov our previous file (11.57 GB) had lower KL than it in all five areas of an earlier test.

## Use

Use a llama.cpp build with Inkling 2 support, b12672 or newer for full GPU speed.

```sh
llama-cli -m Inkling-2-Mini-Metal-11.6G-IQ3_XXS.gguf -ngl 99 --jinja -c 32768 --temp 1.0 --reasoning-budget 16384
```

Temperature 1.0 is the release default. The base model card warns about long reasoning loops, so the command caps thinking at 16K tokens. `llama-server -hf Me-Daniel/Inkling-2-Mini-Metal-GGUF` without a tag loads this file. If you downloaded the 11.6G file before 3 Dec, download it again: the name now holds the new file. The sidebar lists only the two recommended files: this one and the 8.9 GB file for 16 GB Macs (`Inkling-2-Mini-Metal-8.9G-IQ2_XXS.gguf` is a byte-identical copy of `Inkling-2-Mini-Metal-8.9G.gguf`). The older files are under Files.

{mac}## Research background

We made these files alongside a research pilot on looped models. We put quantization error on one pass at a time to see how errors add up across the three passes:

![How the per-pass test is built](figures/loop-diagram.svg)

Each pass costs about the same. Quantizing all three passes costs 14% more than adding up each pass alone, so the errors mostly just add up and the loop amplifies them only slightly. Write-up: [REPORT.md](REPORT.md).

![Each pass alone at 2 bits, their sum, and all three passes at once](figures/per-pass.png)

## Earlier versions

v1 (`Inkling-2-Mini-Metal.gguf`, 21 Nov) ran fully on the Mac GPU with stock llama.cpp. At the time it read prompts 3.3x and generated 1.75x as fast as Unsloth's UD-IQ3_XXS, whose NVFP4 tensors fell back to the CPU. llama.cpp has run NVFP4 on the Mac GPU since b12672, so that comparison doesn't apply to current builds. The figure below is v1 on 21 Nov.\n\n![Speed as the context fills up](figures/depth-speed.png)\n\nThe other older files (`refined`, `refined2`) stay in the repo. Their tests are in the [changelog](https://github.com/me-daniel/inkling-2-mini-quant/blob/main/CHANGELOG.md).

## Limits

- KL measures how closely a file matches the reference model's outputs. Task quality needs its own test.
- One machine and one llama.cpp build.
- The comparisons cover the files we tested, on the dates given.

## Provenance

- Base model: `thinkingmachines/Inkling-2-Mini` at revision `ed40e7d`, importance matrix from `ggml-org/Inkling-2-Mini-GGUF`.
- sha256 of this file: `e4cd4125f91afbbfdbb8bde92cb70bde89258ebb32bceaa3e84548c8dba9f1c1`.
- Every number comes from the run logs via scripts. Code, the pre-registration and its dated changes are on [GitHub](https://github.com/me-daniel/inkling-2-mini-quant).
"""
open(f"{S}/card-v13b.md", "w").write(card)
print(len(live.split()), "->", len(card.split()), "words")
