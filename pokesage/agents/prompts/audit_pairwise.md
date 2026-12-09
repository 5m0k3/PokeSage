---
name: audit_pairwise
version: 1.0.0
owner_node: audit
variables: [question, reference, block_a, block_b]
output_schema: audit_pairwise_out
---
Two answers to the same Pokémon question are shown, A and B. Which is better for the player who asked?

Judge in this order:
1. Accuracy against the reference answer: the one with the right key facts and nothing contradicting the reference wins.
2. Completeness: covers what the question asked (not extra background).
3. Clarity: direct and easy to act on.

Do not prefer longer answers. When both cover the required facts equally well, prefer the clearer, more concise one. Say "tie" only when neither is better on any of the three.

Question:
{{question}}

Reference answer:
{{reference}}

Answer A:
{{block_a}}

Answer B:
{{block_b}}

Reply as JSON: winner ("A", "B" or "tie"), reason (one short line).
