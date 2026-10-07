# Archived pilots (10-04 pipeline update)

Exploration scripts from the 10-04 pipeline update, kept for the record and not
maintained. Some import code that has since been removed (the question/edit SG
scheme: `make_story_questions`, `StoryQuestionSystem`, the question bank) or each
other under their old module path `experiments.pilots.*`, so they do not run as is.

| Script | What it tested |
|---|---|
| `lr_v2_pilot.py` | LR prompt pilots v2–v5: recovery, citation order, word detector |
| `lr_selection_sim.py` | Simulated encoder-side skip rules against the selection-only monitor |
| `sg_question_bank_pilot.py` | Whether normal stories answer universal / G-generated questions evenly |
| `sg_edit_pilot.py` | Normal story + edits encoder (never run in full) |
| `sg_v2_pilot.py` | SG prompt pilots v2–v3: recovery, word detector, style statistics |
| `sg_frame_pilot.py` | The 09-27 SG F = 32 / writer-reasoning pilot (plan §3.4) |

Outputs: `data/experiments/legacy/v1_2026-10-04/pilots/`. Findings: plan §0.1
(`paper/REVISION_PLAN_ARR_OCT.md`). The selection-only test stays live as
`experiments/pilots/lr_selection_test.py`.
