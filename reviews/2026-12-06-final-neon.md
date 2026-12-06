### 1. Release Candidate, DV Guard, and Pre-F3 Rule

**Candidate:** **`c1-F2`** (`8,879,042,272` B, *measured*, [CHANGELOG.md](CHANGELOG.md#L1555)).

**Replace `DV <=1.010 vs c1-b4`.** A fixed-byte refinement guard is wrong for a size cut. Paying `+3.5%` DV to cut `53.1 MB` and `-1.5%` `Mt` written leaves `F2` `23.1%` ahead of Ora (`0.769`), `31.4%` ahead of ISTA (`0.686`), and `6.1%` ahead of UD (`0.939 [0.917, 0.961]`, [a33.md](results/a33/a33.md#L74-L76)), while turning `c1-b4`'s `1.003` Ora chat into `0.986` Ora / `0.982` UD (all *measured*).

**Fixed rule (before F3's data) for `F2`, `F3`, `c1-b4`:**
- **DV guards (*rule*):** `DV/Ora <=0.80`, `DV/ISTA <=0.72`, `DV/UD` 95% CI upper `<1.00`, `DV/c1-b4 <=1.05` (max domain `<=1.08`). `F2` passes all (max domain `1.065`, *measured*).
- **Pick (`<8.90e9` B):** lowest `Mt` written among eligible `<8.90e9` B arms; tie within `0.005` (*rule*) goes to lower `DV`.
- **`c1-b4` (`8.932 GB`, *measured*):** only if no `<8.90e9` B arm passes the guards or reaches `<=1.005` vs Ora on `Mt` written (`F2` already rules `c1-b4` out; even at `8.932 GB`, `c1-b4−L20+L6/8` dominates `c1-b4` at `~0.982` Mt / `~0.995` DV from `F2/F1`, *inferred*).

### 2. `<8.90e9` B Maps Keeping `L21 down` (`IQ4_NL`) From On-Disk Parts

All `8,889,659,104` B (`10.3 MB` under `8.90e9` B, *inferred* from `42.47/21.23 MB` steps, *measured*).

**Pieces vs `c1-b4` (`Mt`-written / `DV`):**
- `−L20` refined `IQ2_S`: `~1.006/~1.014` (*inferred*: stock `d20=1.009`, `F2/F1=0.982/0.995`, *measured*).
- `−L4` stock `IQ1_S`: `~1.013/~1.018` (*inferred*: `p46=0.968` Mt over 1+3 visits + lost b2 `0.973/0.967`, *measured*).
- `−L23` stock `IQ2_S`: `~1.019/~1.020` (*inferred*: stock `d23=1.015` Mt, `b-d23=1.046` DV at 11.6 GB [b.md](results/a24/b.md#L13), + lost b4 `0.982` Mt, *measured*).
- `+2 promos` (`L6/8` or `L7/12` refined `IQ2_XS`): `~0.976/~0.981` (`7/12` Mt *measured*; DV & `6/8` *inferred*).

**Maps vs `c1-b4` (`Mt` vs Ora in parens, *inferred*):**
- **`c1-F3`** (`−L20`): `~1.006` (`~1.009`) Mt, `~1.014` DV.
- **`S1`** (`−L20−L4+2 promos`): `~0.995` (`~0.998`) Mt, `~1.013` DV.
- **`S2`** (`−L20−L23+2 promos`): `~1.001` (`~1.004`) Mt, `~1.015` DV (`c1-b3-swap=1.002` Mt, *measured*).
- **`S3`** (`−L20−L4−L23+L6/7/8/12`): `~0.990` (`~0.993`) Mt, `~1.015` DV (`~0.754` Ora).

**Verdict:** None beats `F2` (`0.985` Mt, `1.035` DV, *measured*) on chat because `L4`/`L23` are unrefined stock tensors. At most splice `S3` (`0` CPU) for `Mt` only (`~15` min, *guess*); run DV under Rule 1 only if `S3/F2 <=1.005`, else freeze **`c1-F2`**.

### 3. Triggers for the `8.975 GB` Fallback (`c1-b4+L7/12`, `~0.979` Ora Mt *inferred*)

- **Task blocker:** `F2` drops `>5` pts vs `Q8_0` on any Battery B suite (*registered rule*) or trails Ora by `>5` pts Battery B / `>10` pts BFCL-MT (*guess*) due to `L21 down`.
- **Fresh chat miss:** `F2` fails "level" (`90%` CI upper `>1.05`, *rule*) on the `720`-chat set or trails Ora (`>1.01`, *rule*) where `8.975 GB`'s `~0.7%` (*inferred*) flips it.
- **Fresh DV slip:** `L21`'s prose loss (`de/en +6.3–6.4%`, `en 1.006` vs UD, *measured*) loses overall UD DV (`95%` CI upper `>=1.00`, *rule*) on A4, or beating UD in all `5` domains becomes required.

