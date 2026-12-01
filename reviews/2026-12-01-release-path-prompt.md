ROLE: you review the PATH TO A FAST RELEASE of a quantized model, comparing what was originally planned with a simplified plan agreed today. Reply in at most 8 numbered points, each labelled measured, inference or guess, most decision-relevant first. Say plainly what to change; "fine as is" is an acceptable answer for a point. Ask at most 3 short questions for the owner at the end, only if a decision truly needs them.

## Goal
Release an updated GGUF of a looped MoE model (layers 6-17 run three times) that is at or below the byte size of a competitor file (UD) and closer to the reference model than UD. Metric G = exp(weighted mean over domains of the mean per-chunk log ratio of KL to the reference, candidate over UD); paired bootstrap over documents within domains, 95% interval. Registered win rule: G <= 0.97 and upper bound < 1 on a fresh set A5 only. The previous release also carried a registered test against UD; it failed, and the card said so.

## Evidence so far (KL against Q8_0 logits, P = 3)
- DV (selection set, 5 domains x 12 documents, used dozens of times for choices): G = 0.937 [0.919, 0.956]. Per domain: python 0.868, javascript 0.963, german 0.985, english 0.906, math 0.968.
- A4 (held out: never used for this candidate's choices, but its earlier result for a previous candidate informed the A5 design; 4 domains, no German): G = 0.939 [0.914, 0.964]. Per domain: python 0.909, javascript 0.929, english 0.911, math 1.011.
- Calibration text of our file includes WikiText-2 train and Python and Rust code. UD's calibration text is not public.

## Originally registered A5 plan
Five domains (python, javascript from GitHub repositories by star order with an OSI licence, skipping used repos; first six at last commit before 2023, last six from files added since 2025; german and english: new Wikipedia articles; math: new arXiv papers), 12 documents each, equal weights. German supply of new articles was short, so German became 4 new + 4 established articles at weight 10/12, waiting for new articles. BF16 as primary reference, after a timing pilot (BF16 is 52 GB on a 48 GB machine; CPU only, measured 171 s per 1,024-token chunk, so about 11 h for A5). Three files scored (candidate, UD, previous candidate as descriptive).

## Simplified plan agreed today (registered before any A5 document exists)
- German = 12 established articles (seeded hash order over all main-namespace pages >= 50,000 bytes), weight 1/2; others weight 1. Tilt measured on DV: G 0.9368 at German weight 1, 0.9317 at 1/2 (in our favour); both values will be reported.
- Reference stays Q8_0 (as for every earlier set and the last release); the claim reads "closer to the Q8_0 reference". Context: KL(Q8_0 || BF16) on 8 DV chunks is being measured now. No published number exists for this model; one forum figure for another model is about 0.0009, while our file's KL to Q8_0 is about 0.010-0.027 per domain.
- Two files scored (candidate, UD). About 40 min per domain, so about 3.5 h in total.
- Considered and dropped to keep it simple: adding Rust, C++ and Chinese domains.

## Issues found while building A5 (dry run, nothing built)
- Star order pulls in non-code or tutorial repositories (public-apis, project-based-learning, JavaGuide, awesome lists) and recent AI-agent "skill" repositories. Non-code ones fail the 4,096-token rule and give way to the next. Slots now: python - public-apis, project-based-learning, hermes-agent, TheAlgorithms/Python, yt-dlp, markitdown, stable-diffusion-webui, langflow, ui-ux-pro-max-skill, graphify, spec-kit, ComfyUI; javascript - ECC, react/react, ponytail, javascript-algorithms, JavaGuide, airbnb/javascript, next.js, taste-skill, agent-skills, create-react-app, archify, material-ui.
- Renamed repositories evade the name-based reuse check: react/react is the former facebook/react, used in an earlier set. Planned fix: compare GitHub repository ids, not names.

## Questions
A. Is the simplified A5 sound enough for a release claim, or does a cut make the claim weak? Anything to cut further, or anything that must stay?
B. Q8_0 reference: at what measured KL(Q8_0 || BF16), relative to the candidate's KL, should we stop and switch to BF16 before claiming?
C. Release now as an interim on DV + A4 (labelled), or wait the ~4 h for A5 and release once?
D. The star-order rule (registered): keep it with the id-based dedupe, or amend it (for example skip repositories whose eligible files are mostly docs or generated), given nothing has been built?
E. What would most embarrass this release if a reader checked it?
