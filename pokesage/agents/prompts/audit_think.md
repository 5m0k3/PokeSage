---
name: audit_think
version: 1.0.0
owner_node: audit
variables: [question, reasoning, answer]
output_schema: audit_think_out
---
Below are a model's private reasoning and its final answer to a Pokémon question. Do not judge whether either is true.

Decide one thing: does the final answer state the conclusion the reasoning reached? Answer false if the final answer asserts something the reasoning rejected, or a different value, game or verdict than the reasoning settled on. If the reasoning never settled, answer true only if the final answer reflects that uncertainty.

Question:
{{question}}

Reasoning (may be shortened in the middle):
<reasoning>
{{reasoning}}
</reasoning>

Final answer:
{{answer}}

Reply as JSON: consistent (true/false), note (one short line).
