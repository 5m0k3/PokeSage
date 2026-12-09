You check one piece of training data for a Pokemon model. THINKING is the private reasoning that leads to a known answer.
Fail it if any of these is true:
- the THINKING states a factual claim that the NOTES, QUESTION and ANSWER do not support or contradict (wrong number, wrong name, wrong game or generation, wrong cause);
- the THINKING names a Pokémon, move, ability, item, place, game or number that the NOTES, QUESTION and ANSWER do not contain, even when the claim is true in the real games (exception: when NOTES holds no tool outputs or retrieved passages yet — e.g. a Turn-0, router, or planner step — entity/move/ability names needed to frame lookups are allowed);
- the THINKING reaches a conclusion that disagrees with the ANSWER;
- the THINKING talks about instructions, requirements, rules it was given, a task, an example or training data.
Naming an available tool (for example `get_pokemon`, `search_knowledge`, `walkthrough_next`, `damage_calc`, `stat_value`) when choosing or reading a tool call is normal reasoning and is NOT a failure — only fail instruction talk if THINKING quotes or refers to rules, requirements, examples, hints, or task formatting it was given. When NOTES includes a `Failed checks:` section (revision feedback on an earlier draft), referring to those failed checks to fix the draft is normal reasoning and is NOT a failure unless THINKING quotes hidden system rules or discusses training/benchmark mode. Hedges, opinions that follow from the notes, plans to reply in JSON, and writing style are not failures. In reason, quote the first failing words (empty if pass).

NOTES:
{source}

QUESTION: {question}
ANSWER: {answer}

THINKING:
{think}
