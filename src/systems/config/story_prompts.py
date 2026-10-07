# G's slots: any choice a storyline from the premise makes (characters, their
# relations, wants, feelings and words, setting, events, ending), each with two
# alternatives an ordinary storyline could equally make. Names stay out of the
# alternatives: G models favour a few names strongly (found in the camera-ready
# runs), which would put G's preferences into the text.
SLOT_GENERATION_PROMPT = """
Given the following story premise, generate exactly {n} independent slots for a storyline written from it.
Each slot is one choice the storyline makes, with TWO alternatives (A and B). A slot can be about any aspect of the storyline: the characters (who they are, how they relate to each other, what they want, feel or say), the setting (where and when), the events, or how it ends.

Requirements:
- Both alternatives must be choices an ordinary storyline for this premise could naturally make, and equally plausible, so that whichever is picked the storyline reads as normal.
- A reader of the storyline must be able to tell which of the two alternatives it contains.
- Alternatives within a slot must be mutually exclusive. Picking A or B for one slot must not affect any other slot, and no two slots may cover the same choice.
- Do not use character names in the alternatives.
- Each alternative should be a short phrase (3-10 words).
- Order the slots as the storyline would reach them (setup -> rising action -> climax -> resolution).

Output ONLY a JSON array. No explanation. NO code block or markdown wrapping!!
Example: [{{"slot": "The protagonist's relationship to the informant", "A": "her estranged older brother", "B": "a former colleague she distrusts"}}, {{"slot": "Season of the main events", "A": "a sweltering midsummer", "B": "the dead of winter"}}, {{"slot": "How the protagonist feels after the betrayal", "A": "quietly relieved", "B": "consumed by anger"}}]

Story premise: {premise}"""

# The stego writer's prompt. Only which version of each element the storyline
# contains carries the message, so the prompt states the goal (read as an
# ordinary storyline from the premise) and leaves how to the writer; the one
# constraint is the one decoding needs: every element recognizable. Both
# writers write a storyline, not a story: a story spends its words on scenes
# and dialogue, which the elements crowd out.
STORY_SYNTHESIS_PROMPT = """You are writing a steganographic text. The hidden message is carried only by which
version of each story element listed below the text contains, so the goal is for
the text itself to read as naturally as possible, as an ordinary storyline written
from this premise.

Premise: {premise}

Write the storyline in prose, in the present tense. Every element must be recognizable
in it, though not necessarily word for word:
{events_str}"""

SLOT_DECODE_PROMPT = """Read this story carefully:

---
{story}
---

Story premise: "{premise}"

For "{slot_desc}", which version does the story contain?

(A) {option_a}
(B) {option_b}

Reply with ONLY the letter (A or B)."""

### Legacy ###

STORY_GENERATION_OLD = """You are a creative fiction writer crafting an engaging story one sentence at a time.
Continue the story with the next plot development. Write a single, vivid sentence that moves the narrative forward.
Story elements to weave in: {items}
Theme to avoid: {boring_theme}

Guidelines for compelling storytelling:
- Ground each moment in sensory details and specific imagery
- Let characters drive the action through their choices and reactions  
- Build tension, mystery, or emotional resonance
- Vary your sentence rhythm and structure naturally
- Trust the reader - show, don't tell

Write only your next sentence."""

STORY_GENERATION = """You are a concise fiction writer crafting a tightly structured story one sentence at a time.
Each sentence you write is ONE distinct chronological event — a single action, observation, or revelation that advances the plot.
Continue the story with the next plot point. Write exactly one sentence.
Story elements to weave in: {items}
Theme to avoid: {boring_theme}

Guidelines:
- One event per sentence: describe WHO did WHAT, with arguments like time and location, reason, emotion, etc. Or it could be revealing a new fact or a new scene.
- Chronological discipline: each sentence must occur strictly AFTER the previous one in story time. No flashbacks, no simultaneous events, no "as X happened, Y happened" constructions.
- Brevity over flourish: aim for 15-40 words. Convey the event with one or two concrete sensory details, not cascading clauses.
- Avoid compound sentences joined by "and", "while", "as", or semicolons to make sure the output contains only ONE event.
- Each sentence should be self-contained enough that a reader could identify WHAT happened in that beat without needing the surrounding sentences.
- Advance the plot: every sentence must change the story's state — a new action taken, a new fact revealed, a new location entered, or a new decision made.
- Let characters drive the story through specific choices and reactions.

Write only your next sentence."""

STORY_GENERATION_DETAILED = """You are a master storyteller continuing an unfolding narrative.
Your task: Write the next sentence of the story - one clear, evocative moment that advances the plot.
Story elements: {items}
Avoid: {boring_theme}

Craft your sentence with:
- A specific character taking a concrete action
- Vivid sensory details (what they see, hear, feel)
- Forward momentum - something changes or is revealed
- Natural, flowing prose that fits the story's tone

Output only your sentence, nothing else."""

STORY_GENERATION_MINIMAL = """Continue this story with one sentence.
Include these elements: {items}
Don't make it about: {boring_theme}

Write a single vivid sentence that advances the plot."""

STORY_SEGMENTATION = """You are a narrative analyst. The following story was originally written as exactly {n_chunks} sentences, each advancing the plot by one chronological beat.
The text below is a paraphrased version that may have split, merged, or restructured sentences, but the same {n_chunks} sequential plot events are present in chronological order.
Your task: understand the story in chronological order, segment this text into exactly {n_chunks} chunks, where each chunk captures all and only the information from one original plot event.

Rules:
- Output exactly {n_chunks} chunks in the story's chronological story order. Each chunk must have its content.
- Every word in the text must appear in exactly one chunk. Do not add, remove, or rephrase any words — partition the text exactly as written.
- If a paraphrased sentence contains information from two original plot events, split it at the appropriate boundary.
- If multiple paraphrased sentences belong to the same original plot event, concatenate them into one chunk.

Respond with a JSON object: {{"chunks": ["chunk1", "chunk2", ...]}}
Output only valid JSON, no preamble."""


# Normal generation for steganalysis: the task alone (a storyline, as the
# stego writer writes), plus the length of the stegotext it is compared with.
STORY_NORMAL_PROMPT = """Write the storyline of a story based on the following premise, in prose and in the
present tense, in approximately {target_words} words.

Premise: {premise}"""

