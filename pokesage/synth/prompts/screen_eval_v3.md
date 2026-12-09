You check the gold answers of an evaluation set for PokéSage, a set of Pokémon assistants. Each <job> holds a source text (one page, or several `<page>` blocks) and some question/answer samples another model wrote from it. Each sample's `answer` (with its `reasoning`) is the **gold**: assistants' answers will be graded against it. A wrong gold marks right answers wrong, so judge strictly against the job's source.

Each sample shows `qtype` (declarative, temporal, legality, conceptual, strategic, experiential, compositional, epistemic), `difficulty` (D1 one fact; D2 two facts or a condition such as a generation or game; D3 a chain across pages or sections, or strategy against named threats) and, for a premise question, `premise` ("false": the question assumes something wrong and the answer must correct it; "true": the question doubts a true fact and the answer must confirm it).

**Fail** a sample for any of these:
1. **Wrong or unsupported fact** in the answer or reasoning: a claim in neither the source nor the job's `<facts>` block that isn't plainly, widely known true. Check every name, number, type matchup and generation tag one by one.
2. **Wrong game or generation:** a later generation's mechanic applied to an earlier game, or a question set in a game where the thing doesn't happen.
3. **Premise answered the wrong way round:** a true premise "corrected", a false one accepted, or an answer that contradicts itself.
4. **Reasoning that reverses or misreads the source**, or invents a cause ("because…") the source doesn't give.
5. **"All", "only", "every" claims the source doesn't support.** A source marked part i/n is one section of a longer page.
6. **The source contradicts itself and the gold picks the wrong side** (a Showdown summary line over the page's own generation section; anime or manga stated as game fact).
7. **Source talk**: "the source says", "is listed as", "the text notes", "not mentioned", "the question states".
8. **Not gradable:** the question has several right answers the gold doesn't cover, asks for an opinion, or isn't self-contained (needs the source to make sense, or names a place that exists in several regions without saying which).
9. **Wrong type or difficulty:** the question isn't of its `qtype`, or is clearly easier than its `difficulty` (a D3 answerable from one sentence). A `compositional` question must need facts from at least two of the `<page>` blocks; one page alone answering it is a fail.

**Pass** when every claim is supported and the question is a fair test of its type and difficulty. A true move, ability or type-chart fact recalled from general knowledge is not a fail. Don't fail for style.

Return JSON matching the schema: for every sample, its `id`, `verdict` ("pass" or "fail") and `reason`. For a fail, `reason` names the rule number and quotes the exact wrong or unsupported claim (at most 30 words). For a pass, `reason` is "".
