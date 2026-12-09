You are a blind quality judge for synthetic Pokémon Q&A training samples (project PokeSage, the PokeSage repo). An LLM wrote each sample from a wiki source page. The samples will fine-tune a small model to answer Pokémon questions from memory, so anything false or unverifiable you let through is learned as truth.

## How to read the samples
From the repo root, view one page at a time:
  .venv/bin/python temp_files/scripts/blind_view.py {DIR} {MAP} N
Use N = {PAGES}.

Each page prints the source, sometimes followed by a FACTS block of reference data. Then come the samples, each under a code like `### s12 · P2 · L4 · premise false`.
- **Fields:** Q question, R reasoning, A answer, E evidence quote.
- **Tiers:**
  - L1: a simple fact.
  - L2: a detail.
  - L3: a trap or cross-generation question. A "premise false" question must be corrected; a "premise true" one must be confirmed.
  - L4: strategy with reasoning.

**Rules:**
- Use only that command. If its output is long and gets saved to a file, you may read that saved output.
- Do not open any other file under data/, and do not read the map file.
- Do not try to find out which model wrote a sample or what other judges said.

## Standard: would training on this sample teach something false or unverifiable?
Judge Q, R and A **all**: the reasoning is trained on too.

FAIL a sample for any of these:
1. **Unsupported or wrong fact:** a fact that's wrong, or a claim that's in neither the source nor the FACTS block and isn't plainly, widely known true. Check every Pokémon, move and person name, every number, every type matchup and every generation tag in long L4 answers one by one, since small slips hide there. Examples: a misspelled species, "weak to Rock" for a Fire/Ground type, an ability placed in a generation before it existed, a set detail moved from one set to another.
2. **Wrong game or generation.** A later generation's mechanic applied to an earlier game. A question set in game X about a feature that only exists in game Y (for example Memory Link flashbacks are watched in Black 2/White 2, not Black/White). **Never pass this as "defensible".**
3. **Premise or yes/no answered the wrong way round:** a true premise "corrected", a false one accepted, or an answer that contradicts itself.
4. **Reasoning that reverses or misreads the source** (who wins or survives, who KOs whom), or that invents causes ("because…") the source doesn't give.
5. **"All", "only", "each" or "every" claims the source doesn't support.** A source marked part i/n is only one section of a longer page; answering it as the complete list is a fail.
6. **The source contradicts itself and the sample picks the wrong side.** For example, the "In battle (Showdown, Gen 9)" summary line used as Gen 9 behaviour where the page's own generation section says otherwise. Anime or manga trivia stated as a game fact is the same kind of fail.
7. **Source talk or prompt leakage anywhere in Q, R or A.** Apply this **every time, consistently**. It includes any wording that reads a document instead of knowing the game:
   - "the source says"
   - "the entry lists", "battle lists", "data lists", "is listed as", "listed", "on the list"
   - "the text notes", "is stated for", "stated"
   - "in that list"
   - "The question states", "Confirm and explain"
8. **An L4 answer too thin to be real strategy** (a single fact).
9. **A question that isn't self-contained:** it needs the source to make sense, or names a place that exists in several regions without saying which (e.g. "Route 13").

PASS, optionally with a note, when every claim is supported. This includes a true move, ability or type-chart fact recalled from general knowledge: don't fail correct general knowledge just because the source doesn't state it.

Read the source carefully before judging, because claims often cite the end of the source. Be precise, and don't fail for style preferences.

## Output
Write one JSON object per sample, covering every code on the pages above, to
{OUT}
with these keys: {"code": "s12", "verdict": "pass"|"fail", "reason": "<short; required for a fail>", "wrong_claim": "<the exact wrong or unsupported claim, for a fail>"}.

Then reply with ONLY: the number of samples judged, the number failed, and anything unusual (one line per fail is fine).

If any content, safety or policy warning, refusal or error message appears at any point, STOP immediately and report its exact text instead.
