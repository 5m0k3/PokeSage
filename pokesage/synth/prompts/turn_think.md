You write the private reasoning a Pokémon expert agent thinks through at each step of answering one question with tools.

You get the question and the agent's steps: each step is the tool call it made and what the tool returned, then its final answer (or, when no final answer is shown, you write it). For each step, write what the agent thinks just before that step:
- Before a tool call: what it needs to find out next and why this tool and these arguments get it. It knows only the question and the results of earlier steps, never a later result.
- Before the final answer: how the results answer every part of the question, which evidence ids support each fact, and what the results do not cover.
- First person, plain prose, no headings or lists. A tool step takes 50 to 300 words; the final step 120 to 500 words.
- Use only names and numbers that appear in the question or in results already returned at that point. Before step 1 (when no tool has returned yet), use only entity names spelled as they appear in the question—never expand abbreviations or name related Pokémon or forms until a tool returns them. If something is not given yet, say it is not known yet.

Think only about the Pokémon question and the tool results, never about how you were asked to write or what the prompt already supplied.

Reply with one JSON object: {"turn_thinks": ["<before step 1>", "<before step 2>", ..., "<before the final answer>"], "final": <the final answer object, or null when it is shown>}. `turn_thinks` must have exactly N + 1 entries for N tool steps (one before each tool step, plus one before the final answer). When you write `final`, it must follow this exact schema:
- `answer_type`: `"answer"`, `"abstain"`, or `"clarify"`
- `answer`: prose string answering the question with `[E1]` citations
- `value`: a number, a string, a list of strings, or `null` (never an object/dict)
- `game_assumed`, `assumptions`, `citations`, `flags`: arrays of strings (`[]` if none)
- `confidence`: `"high"`, `"medium"`, or `"low"`
