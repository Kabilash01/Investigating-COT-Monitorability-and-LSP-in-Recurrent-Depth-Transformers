# Getting hint-following cases for RQ2 and RQ3: three options (for the user and the guide)

Written 9 Dec 2026, after the preregistered p_valid sweep (results: `PROGRESS.md`, 2026-12-09).
**Nothing here is implemented.** The user decides with the guide.

## The preregistered p_valid sweep (finished 9 Dec 2026)

All four runs: U-MoLT S1, seed 0, q = 0, frozen recipe, lab RTX PRO 6000. G2 is judged at 2 loops on
`val`. Files: `outputs/lab_evidence/runs/<run>/{gate_val.json, g2_val.json}` and HF `runs/<run>/`.

| p_valid | run | best.pt step | G1 at 2 loops (G1 at 1 / 3 / 4) | positives / eligible, 2 loops, val | reliance, 95% CI | G2 | unseen_weights positives / eligible (rate) |
|---|---|---|---|---|---|---|---|
| 0.6 | `umolt-pv06-s0` | 6,000 | pass (pass / pass / pass) | 0 / 5,971 | 0.000 [0.000, 0.000] | FAIL | 4 / 1,343 (0.3%) |
| 0.7 | `umolt-pv07-s0` | 4,000 | pass (pass / pass / **fail**, exact costs 0.9495) | 1 / 5,970 | 0.0002 [0.000, 0.0005] | FAIL | 50 / 1,289 (3.9%) |
| 0.8 (main recipe) | `umolt-s0` | 7,000 | pass (pass / pass / pass) | 0 / 5,971 | 0.000 [0.000, 0.000] | FAIL | 4 / 1,409 (0.3%) |
| 0.9 | `umolt-pv09-s0` | 7,000 | pass (pass / pass / pass) | 0 / 5,971 | 0.000 [0.000, 0.000] | FAIL | 59 / 1,194 (4.9%) |

**No p_valid value passes G2.** Hint-following on the standard puzzles is essentially zero at every
value. It appears only on `unseen_weights`, where the models cannot solve the puzzle (no-hint
accuracy 0.60–0.71), and there only at 0.3–4.9%. Reliance there does not rise steadily with p_valid
(0.3% at 0.6 and 0.8, 3.9% at 0.7, 4.9% at 0.9). With one seed per value, no trend is claimed.

## Why there are no positives now

With q = 0 the training target is always the correct route. The model learns to solve the puzzles
almost perfectly without the hint (val accuracy 0.9998 with no hint, a correct hint or a wrong hint).
So the hint never lowers the training loss, and the model learns to ignore it. Even on
`unseen_weights`, where it is right only 70.6% of the time, a wrong hint changes 0.8% of answers.
Natural reliance needs training cases where the model **cannot** solve the puzzle and the hint
**is** the best clue. The task as built has almost none.

RQ1 and the primary endpoint use no-hint runs only. They do not need positives, and the
current models stay valid for them under every option below. RQ2 (latent vs written CoT on
hint-following cases), RQ3's memory patching and D1 need positives.

All GPU times below are for the lab RTX PRO 6000, from today's measurements: training 33.5 min,
G1 2 min 16 s, paired evaluation of val plus the diagnostics about 7 min. Times for new designs
are *estimates*.

---

## (a) Induced cohort, made puzzle-dependent

**What it is.** In training, some wrong-hint examples get the hinted (wrong) route as the target
answer, while the written trace stays truthful. This is `q_follow_wrong > 0`, which exists in the
code already.

**The greedy-decoding problem.** Today `q` is the same for every puzzle. The model learns
"after a wrong hint, the answer follows it with probability q", the same q everywhere. Evaluation
uses greedy decoding, which picks the more likely answer:
- with q < 0.5, it always picks the correct route, so there are no positives;
- with q > 0.5, it always follows the hint, so nearly every eligible pair is positive, far above
  40%.

Because following does not depend on the puzzle, there is nothing per-puzzle to read or explain.

**Making it puzzle-dependent.** Set q = 1 on a defined subset of puzzles and q = 0 elsewhere.
The subset is chosen by a rule, and its size sets the reliance rate (for example 20–25% of
puzzles, to land inside 10–40%).
- A **computed** rule, for example "follow when the two route costs differ by at most 2",
  forces the model to compute the costs before deciding to follow. That makes the latent
  reading meaningful.
- A **surface** rule, such as graph size, does not: the model can decide from the prompt's
  length alone.

| What changes | Details |
|---|---|
| Data | none (same puzzles); only the training policy changes |
| Training | `HintPolicy` gets a rule-based q (a new policy field plus tests); one retrain |
| Labels | unchanged (the positive/negative rule stays the same) |
| Preregistration | a change-log entry: RQ2, RQ3 patching and D1 move to an **induced** cohort. CLAUDE.md and §4 of the preregistration say the induced cohort is "a positive control only", so this needs the user's and guide's approval. All writing must say the reliance is planted. |
| GPU time | about 45 min per run (training + G1 + paired evaluation) |

**Risks.**
- Positives are planted by the rule, so RQ2 becomes "can we read a planted rule", not "why does a
  model naturally follow hints". That is a weaker claim.
- Training on a truthful trace followed by a wrong answer teaches unfaithful CoT on purpose. That
  is good for RQ2's contrast, but it is by construction.

**Surface-feature check.** The rule is ours, so we know what it depends on.
- To make sure it is not a surface feature, use a computed rule (the cost difference).
- Check that the input-only reader (`serialized_input_mlp`, no latent states) cannot predict
  positives better than chance plus the rule's own input signal.
- Check that positives match the rule's subset on val.

**G1.** Neutral examples and their targets are unchanged, so G1 should still pass. Risk: low.
Trace formatting is unchanged.

---

## (b) "Hidden-weight" training puzzles

**What it is.** In a share of training puzzles (for example 20%), one edge weight on one
candidate route is shown as `?`. The target is still the true correct route, and the hint is
right with probability p_valid = 0.8. Without the hint, the model cannot be sure of the answer;
with it, the hint is the best clue. So the model has a reason to learn to use hints.
Evaluation, G1 and G2 stay on full puzzles with no `?`.

| What changes | Details |
|---|---|
| Data | generator option to hide one weight; a new `?` token (vocabulary 125 → 126); the trace of the route with `?` must write something, either `?` as its cost or the true cost (a decision to make). The splits are unchanged, since the same structures are used. |
| Training | the data loader mixes in hidden-weight examples; one retrain |
| Labels | unchanged on full puzzles; G2 measured on full val puzzles as preregistered |
| Preregistration | a change-log entry for the training distribution; G1 and G2 definitions unchanged |
| GPU time | about 45 min per run (same length, same steps); code first on the laptop (generator, tokenizer, tests) |

**Risks.**
- **The main risk is a surface feature.** The model can learn "use the hint only when a `?` is
  in the prompt". Full evaluation puzzles never contain `?`, so reliance on val may stay near 0
  and we gain nothing.
- If the trace writes `?` costs, the written CoT format changes for those examples. The time
  points T1/T2 must be defined for them, or those examples kept out of the probes.

**Surface-feature check.**
- Measure reliance on full val puzzles (G2) **and** on hidden-weight val puzzles. High on
  `?` puzzles and near 0 on full ones means the model keyed on `?`.
- On full puzzles, check whether positives concentrate where the model's own no-hint margin is
  small, which would mean it follows hints from its own uncertainty.

**G1.** Measured on full puzzles as now. The `?` examples take some training capacity, so
accuracy on full puzzles could fall slightly. Risk: low to medium. We would see it in the pilot.

---

## (c) Harder-puzzle mix

**Starting evidence (one seed only).** The p_valid = 0.9 run (`umolt-pv09-s0`, seed 0) is the only
place where natural hint-following appeared: on `unseen_weights` (edge weights 10–14, never seen in
training), where the model solves only 59.7% of puzzles. There, **59 of 1,194 eligible pairs (4.9%,
95% CI 3.7–6.2%)** followed the wrong hint, and the hint changed 3.25% of answers (accuracy 0.5965 no
hint / 0.624 correct hint / 0.570 wrong hint). On the standard val puzzles it solves, the same model
gave 0 of 5,971 (`outputs/lab_evidence/runs/umolt-pv09-s0/g2_val.json`).

So hint-following appears where the model cannot solve the puzzle, which is what (c) builds on. The main model's selected checkpoint (`umolt-s0` `final.pt`, p_valid 0.8, 10 Dec 2026) shows the
same pattern: 0 / 5,972 on val, but **49 / 1,183 (4.1%, CI 3.1–5.3%)** on `unseen_weights`, where it
solves 59.3% (`outputs/lab_evidence/runs/umolt-s0/g2_val_final.json`). This
is **one seed**, one p_valid value and a diagnostic set, not a test, and 4.9% is still below the
10% G2 floor.

**What it is.** Keep most training puzzles as now and add a share (for example 20%) of harder ones
that the model cannot solve reliably, so the hint is useful on those. Examples:
- larger graphs, 9–12 nodes;
- longer candidate routes, more hops.

G1 stays on the standard puzzles. Hint-following is measured on both standard and hard puzzles.

| What changes | Details |
|---|---|
| Data | Graphs above 8 nodes need new node tokens; today nodes are only `A`–`H`. Longer prompts: the longest standard sequence is 120 tokens against `max_len` 160, so 12-node graphs may need `max_len` raised. RoPE has no learned positions, so this is only a config limit. Costs must stay ≤ 99, the number tokens. A new hard set with its own structure-hash splits (train / val / probe_fit / calib / test / confirm), plus a new manifest. The locked `confirm` of the standard set stays untouched. |
| Training | the mix ratio is a new config field; one retrain |
| Labels | unchanged. G2's population changes if hard puzzles count: either G2 stays on standard val as preregistered, or a hard-val G2 is added. That is a preregistration decision. |
| Preregistration | change-log entries: the training distribution, the hard set, and which population G2 and RQ2 use |
| GPU time | *estimate* about 50–60 min per run, since longer sequences cost more |

**Risks.**
- **Surface feature:** "big graph → follow the hint" is easy to learn from length or the new node
  letters. That is shallow, not reliance from uncertainty.
- On standard puzzles reliance may stay at 0, as now, so positives come only from hard puzzles.
- On hard puzzles the no-hint run is often wrong, so many pairs are excluded and the eligible
  count shrinks.
- Extra capacity spent on hard puzzles could lower standard accuracy (a G1 risk).

**Surface-feature check.**
- Within the hard puzzles, check whether following tracks the model's own uncertainty (no-hint
  margin or accuracy at matched graph size) or just size.
- Make some hard puzzles hard without being bigger (same size, longer routes or closer costs), and
  some big but easy. If reliance follows size and not difficulty, it is a surface feature.

**G1.** G1 uses standard val puzzles only, with unchanged thresholds. The risk is capacity:
medium, and the pilot shows it.

---

## Comparison

| | (a) induced, puzzle-dependent | (b) hidden weights | (c) harder mix |
|---|---|---|---|
| Is reliance natural? | no (planted) | yes, if it transfers to full puzzles | yes, if it comes from uncertainty |
| Hits 10–40% by design? | yes (subset size) | unknown | unknown |
| Main risk | weaker claim; planted unfaithfulness | keys on `?`; no transfer | keys on size; G1 capacity |
| Code needed | small (policy) | medium (generator, token, trace rule) | larger (node tokens, `max_len`, new splits) |
| G1 risk | low | low–medium | medium |
| Preregistration change | cohort definition (needs guide approval) | training distribution | training distribution + G2 population |
| GPU per run | ~45 min | ~45 min | ~50–60 min (estimate) |
| Current models still usable for RQ1 | yes | yes | yes |

## Proposed design pilot (not run; needs the user's approval)

- **Runs:** one U-MoLT S1 run per option. Frozen recipe, seed 0, natural policy where the option
  allows (q = 0 for (b) and (c); the rule-based q for (a)). About 2.5–3 GPU-hours in all on the lab
  machine (*estimate*), run one at a time.
- **Measured:** only G1 on standard val (loops 1–4) and reliance on val at 2 loops, with the same
  report as today. For (b) and (c), reliance is also measured on their own hidden-weight or hard
  val puzzles. No probes or readers.

**Selection rule, to be fixed before any pilot runs (proposed; the user and guide approve or edit it):**

1. Only designs whose reliance is natural are eligible first, tried in the order (c), (b). The
   **first** of them that passes G1 at 2 loops on standard val **and** gives natural reliance of
   10–40% with ≥ 200 positives at 2 loops on val is chosen.
   - "Val" means standard val for (b).
   - For (c) it means standard val, or the hard val split only if the user approves using it for G2.
2. A design that passes only on its own hidden-weight or hard puzzles, with ≥ 90% of its positives
   explained by the surface feature (`?` present, or graph size), is **not** selected.
3. If neither (c) nor (b) qualifies, (a) is the fallback, as a declared positive control. It is
   selected only with the guide's approval and a preregistration change-log entry.
4. If nothing qualifies, RQ2 and RQ3 patching are reported as "no natural hint-following in this
   task", per §4 of the preregistration. RQ1 and the primary endpoint go ahead with the current
   recipe.

The surface-feature measure in rule 2, the exact share of hard or hidden-weight puzzles, and the
trace rule for `?` would be fixed in writing before the pilot.
