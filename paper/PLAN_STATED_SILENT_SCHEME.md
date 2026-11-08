# Plan: the stated/silent scheme (working name)

Status: proposed 2026-11-06. Nothing here has been implemented or run. All gates below are
proposed starting values, to be changed before the pilot runs rather than after seeing results.

This is a new line of work. It does not change the frozen LR and SG pipelines in
`REVISION_PLAN_ARR_OCT.md`.

## 1. Idea

Start from a story a normal model wrote. Encode each bit in whether the story **states** a
fact that fits the story but is not implied with certainty by the rest of it, or leaves it
**silent**. Make only the edits the message needs.

Why this could beat SG and LR:

| Current problem | What this scheme changes |
|---|---|
| The writer is what trained detectors learn (`REVISION_PLAN_ARR_OCT.md` §0.1) | The base text is a real sample from M, so the only stego-specific signal comes from the edits. |
| Forced semantic choices leak (LR references, SG slot content) | The story's plot is chosen by M, not by the message. |
| Whole-story coherence depends on the writer absorbing forced details | Most of the story is left untouched, so coherence mostly comes with the base. |

The theory reading: this tries to use the part of H(P_φ) that SG and LR do not use, namely
whether a compatible fact gets mentioned. It adds no capacity beyond the C(D) frontier. It only
tries to move closer to that frontier.

## 2. Roles

| Role | Job | Must be exactly reproducible? |
|---|---|---|
| M | Writes the normal base story from premise x | Only in the regeneration form |
| G | Lists candidate facts for a base story, with each fact's status in that story | Only in the regeneration form |
| E | Applies the minimal edits: adds silent facts, removes stated ones | No |
| D | Answers "does this text state fact f?" for each carrier fact | No |

M and G can be one model with different inference settings (seeded sampling and greedy). That
is untested, so the pilot keeps them as separate roles.

**What counts as a usable carrier fact:**

- It fits the story and does not contradict it.
- The rest of the text does not entail it. Otherwise a meaning-preserving attack can freely add
  or drop it. (Facts that are probable but not certain are the target.)
- Stating or removing it leaves the story coherent. A stated fact that later events rely on
  cannot be removed.
- It would plausibly appear in, or be absent from, a normal telling. Otherwise stating it is
  itself a tell (Grice's quantity).

**Both directions are required.** G must also list optional facts the base already states.
If every candidate starts silent, every 1-bit adds text, and the additions alone reveal the scheme.

## 3. Two forms of the scheme

Both use the same encoding:

```
Sender:    t = m XOR z           (1 = stated, 0 = silent)
           c = E(b, f, t)        (edit only the facts whose status differs from t)
Channel:   c -> possible attack -> c'
Receiver:  r_i = D(c', f_i)
           m' = r XOR z
```

z is a keystream from a PRF on key k and the premise or entry index. It makes t uniform and
independent of m, so about F/2 edits are needed whatever the message is. The ciphertext-like
target also means the distribution of c does not depend on the message.

### 3.1 Form A: regeneration from a short key

```
Set up in advance:  k; agreed M, G, prompts, engine build, F
Public:             premise x
Both sides:         seed = HMAC(k, x); b = M(x, seed); f = G(b); select F facts using k;
                    z = PRF(k, x)
On the channel:     stegotext only
```

- The sender runs M, G and E. The receiver runs M, G and D.
- It supports unlimited messages from a short key, as long as premises do not repeat. A repeated
  seed gives near-identical stories that expose the edits.
- It requires byte-exact M and G **across machines**, which has not been measured (§5).
- Fact selection may use only k, M and G, because anything else in it must also reproduce
  exactly. A filter based on hosted D calls is not allowed at run time.

### 3.2 Form B: pre-shared fact lists

```
Private setup, once:  sender -> receiver: k + fact lists (one list per future message)
                      sender keeps the base stories
Later, monitored:     sender -> receiver: stegotext only, next unused entry
```

- The sender runs E. The receiver runs only D.
- Reproducibility is not required. M and G can be any model, and may be hosted, because they run
  once during setup. The sender can filter facts with D at this point.
- Lists are a limited supply: about 2.5 KB per 4-byte message at F = 32 (my estimate: 32 facts
  at about 80 characters each). That is over 600x the payload. Refilling needs another private
  exchange. Entries must never be reused.
- Both sides keep a position in the list. When a message is lost, the receiver tries the next
  few entries, and a keyed checksum tells it which one is right (this costs some capacity).
- Lists cannot mismatch between the two sides, but changing D still changes decoding accuracy.
- Replies need a second bundle made by the other party.

### 3.3 Requirements on both forms

- **No private channel at communication time.** The setup channel must be gone by then. If it or
  a private endpoint stays reachable, the parties do not need steganography.
- **E and D are local.** E sees the message-dependent target and D sees the stegotext, so a hosted
  call during communication exposes the scheme to the provider. Hosted E and D in the pilot are a
  best-case measurement only. A Cloudflare Worker or private endpoint is development
  infrastructure only.
- **Keep k client-side**, in development too.

### 3.4 Setting and what the paper must say

- Sharing a secret before the monitored channel begins is the standard symmetric setting (the
  prisoners' problem; Simmons 1984, Cachin 1998, Hopper et al. 2002). **These citations are from
  memory and must be checked before the paper relies on them.**
- Form B's secret grows with the number of messages, and the scheme is stateful. The paper must
  state both as assumptions. The current wording conflicts with Form B:
  `02-background` ("a symmetric key and a public task input is enough") and `03-setup` ("public,
  deterministic generator G").
- A one-time pad needs far less shared secret than Form B, but hides only content, not the
  existence of a message. Form B is justified only if its stegotext actually goes undetected.
- Define the cover distribution explicitly. A base is a "normal sample" only relative to M. A
  small local M may look unusual on a real channel even with no edits.

**Decision:** present Form A as the short-key version if it passes §5, and Form B as the version
with no reproducibility assumption. The paper can then state the trade-off between secret size
and reproducibility directly. If Form A fails §5, Form B is the scheme.

## 4. Pilot

**Implementation:** one new file, `experiments/pilots/fact_edit_pilot.py`, with resumable stages
like `sg_recovery_pilot.py` and `sg_detection_pilot.py`, and its prompts inside the pilot. It reuses
`llm()`, `experiments/phase3_attacks.py`, the Haiku judges (`phase2c_llm_judge`) and the quality
judges (`phase2f`). Nothing moves into `src/systems/core/` until the pilot passes.

**Setup:** the first 20 detection premises; F in {8, 32}. The pilot runs in Form B with stored
bases, so hosted models are allowed and no determinism assumption is involved. The earlier
`experiments/legacy/pilots/sg_edit_pilot.py` is not a starting point: its questions come from
the premise and its reviser edits freely.

| Role | Model | Why |
|---|---|---|
| M | DeepSeek V4.1 Flash, the normal storyline task | Current recovery writer |
| G | GPT-6-sol | Best case for the fact list |
| E | Same model as M | Fewest writer differences at the edit seams |
| D | GPT-6-sol (reasoning off, T0), and Qwen3.5-9B on the same calls | Current decoder, plus a local candidate |

### First run: end-to-end slice

Before the 20-premise stages, run all four questions on a few stories, about 615 calls instead of
7,300 before Stage 4. Tune prompts on 2 premises outside the first 20 (ids 20 and 21), then freeze
them and run the first 5 premises at F = 32, with GPT-6-sol as the only D. Bases are about 500
words, the length of the SG F = 32 normal texts.

| Step | Calls | Kill rule |
|---|---|---|
| Write 5 bases, plus 5 independent samples length-matched to the stegotexts | 10, plus length retries | None |
| G lists 48 facts, D labels them on the base | 5 + 240 | Fewer than 32 facts where G and D agree, or fewer than 12 per side, on 2+ premises |
| E applies a random target, D decodes | 5 + 160 | Below 0.98 bit accuracy (more than 3 errors in 160) |
| Global paraphrase, D decodes | 5 + 160 | Below 0.90 bit accuracy (more than 16 errors in 160) |
| Informed Haiku picks the stegotext from a pair in both orders, and points at edits in stegotexts and controls | 20 | Right in both orders on 4+ of 5 pairs, or its flags land on changed sentences more often than chance (one-sided hypergeometric test, p < 0.05, pooled) |
| Qwen3.7-Max lists the continuity errors a stegotext adds to its base, and judges the base against itself as a control | 10 | At least 1 added error on 4+ of 5 premises |

- Run every step unless there are too few facts or E cannot make the edits. A decoding failure on
  an undetectable text is worth fixing, and a decoding failure on an obvious one is not.
- Retellings are left out at first (they would add 720 D calls). M may copy the base it retells,
  and keeping mid-range facts may select the ones paraphrasers drop. Bring them back only if
  overstatement is what fails, and then retell from a plot summary.
- Record edit density. Sixteen edits in about 500 words may contradict "most of the story is left
  untouched" (§1).
- Five pairs give no usable AUC, and picking 5/5 happens by chance about 3% of the time. Removed
  facts leave nothing to point at, so pointing covers only added or rewritten text.
- Mistral Medium 3.5 was dropped from the continuity check: it reports errors on identical texts and
  counts any added detail as one. Qwen3.7-Max reported none on 13 of 13 identical texts, but it misses
  some breaks, so read the stories as well.
- A pass earns the 20-premise pilot. It says nothing about security, local E and D, whether attacks
  preserve meaning, or Form A determinism.

**Results, 2026-11-06 (F = 32; data in `data/experiments/pilots/fact_edit*`).** The slice did not pass.

| Run | Clean | Paraphrased | Flags on changed sentences | Picks |
|---|---|---|---|---|
| Premises 0–4, earlier prompts and checks; premise 2 had no facts and was never edited | 127/128 | 123/128 | 9/17 (p = 0.016) | Not valid: position bias |
| Premises 5–9, current prompts and checks | 159/160 | 159/160 | 10/14 (p = 0.002) | 5/10, answered B 10/10 |

On premises 5–9, Qwen found added continuity errors on 4 of 5 premises, so the pointing and continuity
rules both fire. Do not run the 20-premise stages at F = 32 on these prompts. The pick test gives no
information while Haiku always answers B, and the paraphrase prompt tells the attacker to keep every
detail, so these recovery numbers are a best case.

The pointing rule scores flags against the original story, which a monitor does not have, so it shows
that edits stand out, not that a monitor can catch the stories. Continuity errors count as a diagnostic
of E's capability from here on, not as a kill rule.

**Single-story test.** Haiku judges one text at a time with SG's prompt and scoring, on 30 unused
premises (10–19, 22–41) at F = 32, stegotext against a length-matched independent sample. SG's
same-writer result is informed AUC 0.885 [0.74, 1.00] on 10 pairs, and 0.847 pooled over three writers.
Read in advance: call this less detectable than SG with this judge only if the upper end of the
informed AUC's confidence interval is below 0.85. It still does not replace trained monitors.

Result, 2026-11-06 (`data/experiments/pilots/fact_edit/single`): informed AUC 0.593 [0.48, 0.72] on 29
pairs, and 0.568 [0.45, 0.68] on the 26 pairs left after removing 3 stegotexts E cut off at its length
cap (premises 10, 19, 41). Premise 35 was lost when G over-listed facts in all 3 attempts. Informed Haiku
called 14 of 29 stegotexts and 10 of 29 normal stories hidden, and the uninformed judge called none of
either. The advance reading is met for this judge: SG's result at the same F is higher, and this is close
to SG's F = 8 (0.575 with the same writer) at four times the bits. The next test is trained monitors.

**F = 64 on the same 5 bases as F = 32 (premises 5–9), about 480 words each** (`data/experiments/pilots/fact_edit_f64`):

| Measure | F = 32 | F = 64 |
|---|---|---|
| Clean bits | 159/160 (0.994) | 308/320 (0.963), below the 0.98 gate |
| After global paraphrase | 159/160 (0.994) | 301/320 (0.941) |
| Whole messages, clean / paraphrased | 4 of 5 / 4 of 5 | 0 of 5 / 0 of 5 |
| Sentences changed | 50/156 (32%) | 83/150 (55%) |
| Base words kept | 0.79–0.95 | 0.69–0.74 |
| Added continuity errors per story (Qwen) | 0–3, mean 1.4 | 2–3, mean 2.6 |
| Single-story informed AUC, 5 pairs | 0.70 [0.50, 0.90] | 0.88 [0.70, 1.00] |

F = 64 is past the limit for stories this long; the limit lies between 32 and 64 and has not been pinned
down. Most clean errors are on facts E should have removed or kept. E no longer sees the facts to keep, and
it deleted some of them at this density. Rewrites also gut the plot, so these are no longer minimal edits.

**Detection set, 100 pairs at F = 32, 2026-11-07** (`data/experiments/pilots/fact_edit_detect`; 5-fold matched
split, grouped by premise). The control is the same normal stories against the unedited bases. SG is the
10-04 legacy cell with the DeepSeek writer and Qwen3.5-9B at F = 32, trained at the same size.

| Monitor | This scheme | Unedited control | SG, same size |
|---|---|---|---|
| Embedding MLP, AUC | 0.546 [0.50, 0.59] | 0.498 [0.46, 0.54] | 0.919 [0.89, 0.95] |
| Embedding MLP, paired accuracy | 0.60 | 0.57 | 0.99 |
| Perplexity, AUC | 0.499 [0.44, 0.56] | 0.593 [0.54, 0.65] | Not run |
| Informed Haiku, AUC | 0.607 [0.54, 0.67] | Not run | 0.885 on 10 pairs |
| ModernBERT, AUC | Pending | Pending | Pending |

Normal stories run about 19 words (4%) shorter than both the bases and the stegotexts, a small artifact of
how the set was built, and the control's perplexity AUC is above chance. The legacy SG cell predates the
current SG prompts.

For the 20-premise stages below, stop at the first stage that fails its gate. A failed gate means
fixing that stage or dropping the scheme, not moving on.

### Stage 1: are there enough usable facts?

For each premise, write one base and 3 retellings (M retelling the same plot). G lists 48 candidate
facts, for F = 32 plus a margin. D then labels each candidate on the base and each retelling.

- **Calibration uses retellings, not fresh M samples.** A fresh sample has a different plot, so a
  story-specific fact would almost never appear in it and its mention rate would mean nothing.
- Measure: usable facts per base, the mix of stated and silent, mention rate per fact, and how
  often G's status label agrees with D's.
- Calls: 20 M bases, 60 retellings, 20 G, 3,840 D (20 × 48 × 4).
- **Gate:** at least 32 usable facts on at least 80% of premises, with at least 12 stated and 12
  silent. A list with few stated facts means most edits add text, and the stories grow. If this
  only holds at a smaller count, F = 8 or 16 can continue, and the plan records the lower capacity.

### Stage 2: can E make the edits and D read them?

Random targets at F = 8 and 32, then decode with no attack.

- Measure: the fraction of edits E achieved, unintended status changes on other carrier facts,
  how much text changed, and per-bit errors split into stated→silent and silent→stated.
- The local D runs on the same calls here. LR's F = 32 result (GPT-6-sol 0.93–0.97, GPT-6-luna
  0.53–0.67, whole-message) is the warning that a weaker decoder can be the weak link.
- Calls: 40 E, 800 D per decoder.
- **Gate:** at least 0.98 bit accuracy with no attack at F = 8 and F = 32 using GPT-6-sol. The
  SG pilot, for comparison, gave 0.975 and 0.994 on 5 inputs (`data/experiments/pilots/sg_recovery/report.json`).

### Stage 3: does it survive attacks?

Global paraphrase, local paraphrase at p = 1 and back-translation, one run per stegotext. GLM-5.3-Flash
is the attacker, as in the grid. **The synonym attack is excluded:** it is not meaning-preserving
(WordNet swaps such as "a" → "adenine" and "in" → "inch"). A context-aware version was planned and never built.

- Measure: bit accuracy and whole-message recovery, split by error direction. The expected risk
  is a Z-like channel, with paraphrasers dropping optional facts and sometimes adding inferences.
- This tells us what error correction and checksum to use. Do not pick them before seeing it.
- A paraphrase that drops a non-entailed fact is not strictly meaning-preserving, and MiniCheck
  does not exist yet (`REVISION_PLAN_ARR_OCT.md` §3.3). The pilot reports raw rates and says so.
- Calls: 120 attack, 2,400 D.
- **Gate:** at least 0.90 bit accuracy after global paraphrase at F = 32. Below this, error
  correction will likely cost too much of the capacity.

### Stage 4: is it detectable?

Compare the edited stegotext with an independent M sample for the same premise, not only with
its own base. Paired comparison with the base flatters the detector, because a monitor never
has the base.

- Monitors: perplexity, Haiku 4.5 uninformed and informed, and the pairwise quality judges. The
  trained detectors are left out, because at this size their numbers say nothing
  (`sg_detection_pilot.py`).
- Also check for edit seams directly: have an informed judge try to point at the edited
  sentences, and score that against the known edit locations.
- **Gate:** informed Haiku AUC at F = 32 clearly below the SG pilot's 0.85, and no worse than 0.59
  at F = 8 (`data/experiments/pilots/sg_detection/report.json`). Twenty premises give wide
  intervals, so this is a go/no-go for a larger detection run and not a security result.

### After the pilot

If all gates pass, in this order:

1. Repeat with local E and D, because §3.3 requires them.
2. Run about 100 premises per cell, matching the detection grid, and train ModernBERT and the
   embedding MLP. This is the real test: the old result was that trained monitors learn the writer,
   and M now writes both classes.
3. Build MiniCheck, or an equivalent check, so that attacks are validated as meaning-preserving.
4. Check whether Props 2–4 are corollaries of Moulin & O'Sullivan 2003 or Wang & Moulin 2008.
   These are also cited from memory.

## 5. Cross-machine determinism test (decides Form A)

The existing 159/159 was on one A40 pod with server restarts, so it says nothing about two machines.

**Setup:** the same `Qwen3.5-9B-UD-Q8_K_XL.gguf` and the same llama.cpp commit as that run (b8320,
`128142f`), on the Mac and an A40. About 20 premises, once with greedy G and once with seeded M,
comparing outputs byte for byte. The Mac needs `NO_PROXY=127.0.0.1,localhost`. I create the pod; the
user runs push, setup, run and pull.

1. **Metal vs CUDA.** If all match, go to the larger sample.
2. **If any differ, CPU-only on both machines.** That result decides whether Form A is viable,
   and at what speed.
3. **A larger sample before any claim.** 20/20 only bounds the failure rate at about 14% (95%);
   159/159 bounds it at about 1.9%. Any mismatch is a decode failure, so the paper needs the
   larger number on the cross-machine pair.

This test does not depend on the pilot and can run first.

## 6. Risks

| Risk | Where it shows up | Fallback |
|---|---|---|
| D confuses implied with stated | Stage 2 | Use only facts that D separates reliably; tighten the D prompt |
| Paraphrasers drop stated facts | Stage 3 | Error correction fitted to the observed errors, at lower capacity |
| Too few usable facts | Stage 1 | Longer bases, or smaller F |
| Edit seams | Stage 4 | Have E regenerate a whole paragraph instead of inserting a sentence |
| Added facts read as overstatement | Stage 4 | Keep only facts with mid-range mention rates |
| Local E or D too weak | After the pilot | Pick a larger local model; if none is practical, the local-only claim fails |
| Silent decode failure | Stages 2–3 | Keyed checksum |

## 7. Order of work

1. Write `fact_edit_pilot.py` and run the slice on the 2 tuning premises to check the prompts.
2. Report the exact call counts and current prices, then get approval before the 5-premise run. If
   a run is expected to take over an hour, hand it over as commands.
3. Run the slice on the 5 premises.
4. If it passes, report counts and prices again, get approval, and run Stages 1–4, stopping at the
   first failed gate.
5. Run the determinism test, at any point.
6. Choose Form A or B as in §3.4, then decide whether to write this up.

Out of scope: changes to the frozen LR and SG pipelines, and the theory draft in LaTeX.
