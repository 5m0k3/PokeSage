# Fine-tuning a 9B model to use tools: what it bought, and what it didn't

PokéSage write-up, round R8 + R10 (2026-12-04). One LoRA fine-tune of Qwen3.5-9B, compared with the base model on four Pokémon question-answering systems, from a closed-book model up to a multi-agent graph. The successes and the failures are both reported, with numbers.

## TL;DR

- **Accuracy barely moved, except for one system.** With thinking on, the finetuned model is at or above base on all four systems. Only the single-agent **S2 ReAct Agent** gains clearly: 75.7% → 84.0% (+8.3 points, p = 0.005). After correcting for the 30 comparisons we made on the same dev set, that p is 0.12, so treat it as strong but unconfirmed.
- **Cost fell a lot.** The finetuned model writes 2–10× fewer output tokens (median reasoning 5,400 → 450 on closed book, 11,000 → 2,200 in the multi-agent graph). It makes a third fewer tool calls, and agent prompts get 30–40% shorter. Estimated GPU cost per 1,000 questions falls by 50–84%, depending on the system.
- **Answers arrive sooner.** For one user on an idle GPU, the estimated median wait with thinking on falls from 140 s to 15 s on S0, 87 s to 20 s on S1, 30 s to 16 s on S2 and 299 s to 73 s on S3. That is 1.6–7× sooner even at the slowest adapter speed we assume. These are estimated from each question's tokens, not timed (§3).
- **The agent got tidier.** S2 ran out of turns on 11.3% of questions before and 0.7% after. Its JSON was valid on the first try 62.3% → 92.7% of the time.
- **The fine-tune did not pass our own pre-registered bar,** so the shipped default stays the base model. With thinking off it answers instead of declining, and the multi-agent graph then hallucinates more (4.7% → 11.7%).
- **An LLM judge's second look is mixed.** The finetuned model stops early far less often and wins most questions where only one model was right. But its final answers got 2.7–3× longer, carry more claims the evidence doesn't back, and the judge prefers base's tighter answers on S1 and S2 overall (exploratory, §6).
- **Fine-tuning on plain Q&A first (Phase 2) broke tool use:** the agent fell from 64.5% to 15.4%. What fixed it was training on each system's real request shapes (Dataset C).

![Accuracy vs tokens](figures/r10/1_pareto.png)

## 1. Setup

**Systems.** The model behind each system is either base Qwen3.5-9B or the finetuned adapter on top of it. Nothing else changes.

| System | What it does |
|---|---|
| **S0 Closed-Book** | The model answers from memory: no search, no tools. The floor. |
| **S1 RAG** | One hybrid search (dense + BM25) over 70k wiki chunks; the top 7 sections go into the prompt. |
| **S2 ReAct Agent** | One model in a loop with 16 tools (database lookups, damage and stat calculators, wiki search), up to 8 tool calls and 6 turns. |
| **S3 Multi-Agent Graph** | A router, a planner, specialist agents with their own tools, a composer and a critic (LangGraph). |

**The fine-tune.** LoRA rank 32 on all layers, trained on Dataset C: 12,449 rows and 43.1M tokens. Each row is rendered in the exact request shape a system sends. That covers closed-book answers, answers from given sources, code-built rows, and full agent traces written by a teacher model. The candidates were scored on a fixed probe set and then on the dev set. The chosen one, called **finetuned** here, is step 325 of 390 with the LoRA scale halved (α 16 of r 32). Halving the update's strength helped every time we measured it.

**Evaluation.** Eval v3 dev has 300 questions: 120 graded by code (damage ranges, stats, legality, walkthrough steps) and 180 graded by an LLM judge (GLM 5.3 Flash) against a reference answer. Accuracy is strict ("correct" only). Base and finetuned answer the same 300 questions, so comparisons are paired, with an exact McNemar test. Serving was vLLM on a rented L40S, and grading ran on a laptop.

## 2. Accuracy

| System | Thinking | Base | Finetuned | Δ (95% CI) | p | p, Holm over 30 |
|---|---|---|---|---|---|---|
| S0 Closed-Book | on | 18.0% | 19.3% | +1.3 (−3.0 … +5.7) | 0.66 | 1.0 |
| S1 RAG | on | 70.3% | 72.0% | +1.7 (−3.3 … +6.7) | 0.60 | 1.0 |
| S2 ReAct Agent | on | 75.7% | **84.0%** | **+8.3 (+2.7 … +14.0)** | **0.005** | 0.12 |
| S3 Multi-Agent Graph | on | 85.3% | 86.0% | +0.7 (−4.0 … +5.3) | 0.89 | 1.0 |
| S0 Closed-Book | off | 13.7% | 20.3% | +6.7 (+2.3 … +11.3) | 0.007 | 0.17 |
| S1 RAG | off | 56.3% | **69.7%** | **+13.3 (+8.7 … +18.3)** | **< 0.001** | **< 0.001** |
| S2 ReAct Agent | off | 82.0% | 82.3% | +0.3 (−5.0 … +5.7) | 1.0 | 1.0 |
| S3 Multi-Agent Graph | off | 81.0% | 77.0% | −4.0 (−9.7 … +1.7) | 0.21 | 1.0 |

- **Where S2's +8.3 comes from:** almost all of it is judge-graded knowledge questions (65.6% → 77.8%; 40 questions fixed, 18 broken), and mostly the hardest tier (D3: 26 fixed, 12 broken). On the 32 questions about games held out of training (Legends: Z-A, Champions), 8 were fixed and 4 broken: the right direction, but too few to prove anything.
- **Base S2 got worse with thinking on** (82.0% off → 75.7% on, judge rows 76.1% → 65.6%). The finetuned S2 with thinking on is ahead of base S2 in either mode (vs base thinking off: 84.0% vs 82.0%, not significant, p = 0.52).
- **A one-loop agent nearly matches the graph.** Finetuned S2 (84.0%) is not measurably different from base S3 (85.3%, p = 0.69), at about a fifth of S3's output tokens.
- **Thinking-off S1 RAG is the only gain that survives the correction.** Finetuned RAG with thinking off (69.7%) matches base RAG with thinking on (70.3%, p = 0.89) using 144 instead of 3,457 output tokens per question.

![Where each question went](figures/r10/3_transitions_on.png)

## 3. Efficiency

![Tokens per correct answer](figures/r10/2_tokens_per_correct_on.png)

| System (thinking on) | Median output tokens, base → finetuned | Median input tokens | Est. GPU $ / 1k questions* |
|---|---|---|---|
| S0 Closed-Book | 5,599 → 565 | 274 → 274 | 1.05 → 0.17 |
| S1 RAG | 3,457 → 711 | 5,948 → 5,948 | 0.71 → 0.22 |
| S2 ReAct Agent | 1,122 → 538 | 34,467 → 20,268 | 0.70 → 0.35 |
| S3 Multi-Agent Graph | 11,878 → 2,781 | 33,446 → 23,647 | 2.71 → 0.96 |

\* An estimate, not a per-question measurement. GPU seconds = input tokens × 4.7e-5 s + output tokens × 1.0e-3 s. Those two rates come from a least-squares fit on the serving box's own telemetry (15-second windows with ≥ 40 requests in flight). The fit predicts the measured length of the base benchmark run to within about 18%, on the low side. Price: $0.634 per L40S hour. The runs' own wall-clock times are not compared: base and finetuned ran on different machines under different loads. §3's time-to-answer estimate uses token counts only.

**Where the multi-agent graph spent its tokens.** Base S3 spends about 2,300 output tokens per question in the router, 4,200 in the composer and 4,200 in the critic: mostly reasoning about decisions that the code around them already constrains. The finetuned model cuts these to 200, 1,200 and 1,000.

![S3 nodes](figures/r10/4_s3_nodes_on.png)

**Does long thinking help? Not here.** In every system, base reasoning is longer on the questions it gets wrong than on the ones it gets right (S3: median 18,800 vs 10,300 tokens; S1: 4,300 vs 3,000). Repeated phrasing also drops sharply: "wait", "hmm" and "let me double-check" go from 54 per question to 6 on S0, and from 51 to 11 on S3.

### Time to answer (estimated, then validated on the GPU)

![Time to answer](figures/r10/10_time_to_answer_on.png)

| System (thinking on) | Full answer, median | First answer word, median | Full answer, p95 | Finetuned sooner by (central / slowest adapter) |
|---|---|---|---|---|
| S0 Closed-Book | 140 s → 15 s | 135 s → 12 s | 273 s → 87 s | 9.2× / 7.4× |
| S1 RAG | 87 s → 20 s | 82 s → 13 s | 224 s → 63 s | 4.4× / 3.6× |
| S2 ReAct Agent | 30 s → 16 s | 26 s → 11 s | 88 s → 52 s | 1.9× / 1.6× |
| S3 Multi-Agent Graph | 299 s → 73 s | 299 s → 73 s | 696 s → 257 s | 4.1× / 3.3× |

With thinking off the gap is small: S1 4.4 s vs 4.5 s (no gain), S0 4.5 s → 2.3 s, S2 13 s → 7.7 s, S3 20 s → 16 s.

**How it is estimated.** The recorded times measure mostly waiting in the serving queue: about 48 requests shared the GPU. So we rebuild each question's call graph from its trace and time it as one user on an idle GPU would see it.
- Model calls inside one agent branch run one after another, so their times add.
- S3's parallel specialists cost only the slowest branch of each wave.
- One call takes (new prompt tokens ÷ 10,000 tok/s) + (output tokens, reasoning included ÷ 40 tok/s). The prompt part counts only what the conversation hadn't already sent, because the rest is reused from the prefix cache.
- 40 tok/s is a single-stream decode speed we measured on the base model on this GPU. The finetuned adapter is assumed to decode at 0.93× that, range 0.75–1.0. Tool and retrieval time is taken from the trace.
- "First answer word" is when thinking ends and the answer starts streaming. On S3 it equals the full time, because the Critic checks the answer before it is shown.

**How far to trust it.**
- The speed constants are uncertain: decode 36–44 tok/s, prefill 5k–15k tok/s, adapter 0.75–1.0. The whiskers on the chart and the range in `data/eval/v3/r10/tables.md` show their effect.
- The base-vs-finetuned *ratio* is robust, because with thinking on the decode speed cancels out. Only the adapter's speed moves it, and the "slowest adapter" column shows that worst case.
- No network time is included.

**Checked by measurement (R12, 2026-12-07, one L40S).** Every model call now records vLLM's own timings. A sample of 10 questions per system was then run with one user at a time, for base and the finetuned adapter.
- **The estimate holds.** With the speed constants measured on the same GPU, the method above predicts each one-user question's wall time with a median error of 0.2–2.9% per system (the bar was 15%).
- **The constants, measured.** Base decode 43.7 tok/s (8k context), finetuned adapter 38.8 tok/s: 0.89× base, inside the assumed 0.75–1.0 and close to the 0.93 used above. Prefill 11.6k and 9.9k tok/s.
- **Measured one-user medians on that 10-question sample (base → finetuned):** S0 116 s → 11 s; S2 ReAct 17 s → 11 s; S3 Multi-Agent 218 s → 58 s; S1 RAG with thinking off 2.9 s → 3.4 s. These are a smaller, different sample than the 300-question table above, so the medians differ; the ratios agree with it.
- **Serving the finetune merged into the weights** (instead of as an adapter) removes the adapter's slowdown: 44.4 tok/s, the same as base, at unchanged accuracy (`docs/benchmark_results.md`, R12).

## 4. Agent hygiene

![Agent hygiene](figures/r10/5_agent_hygiene_on.png)

- **S2 ReAct Agent:** turn budget exhausted 11.3% → 0.7%; JSON valid on the first try 62.3% → 92.7%; tool calls that failed 11.4% → 7.0%; failed calls fixed on the very next call 44% → 85%.
- **Fewer searches, slightly less coverage.** Tool calls per question fell from 3.14 to 1.91 (S2) and from 3.93 to 3.12 (S3). S2's first search finds the question's source page a bit more often (65.0% → 68.9%), but across all its searches it finds it less often (75.0% → 71.1%; S3 87.8% → 78.3%). The fine-tune made the agents more decisive, not better searchers. More accuracy on fewer searches comes from better use of what they retrieve.

## 5. Reliability

![Reliability](figures/r10/6_reliability.png)

- **Thinking on, the mode we would ship:** hallucination (a committed answer graded fully wrong) falls on S0 (67.7% → 60.7%, p = 0.02) and S2 (8.7% → 5.0%, p = 0.07), and is flat elsewhere. Abstention barely moves. Length cut-offs fall from 12 rows to 1 across all runs.
- **Thinking off, a trade:** base declines a lot without thinking (S0 22.7%, S1 20.7%), while the finetuned model almost never does (3.0%, 7.7%). It answers more and gets many more right, but also more wrong. S1-off hallucinations go 8.7% → 13.7% (p = 0.02) and S3-off 4.7% → 11.7% (p = 0.0003). That is the clearest harm we found.
- **Selective accuracy** (correct ÷ answered) rises in six of eight cells. The two drops are S2 off (83.1% → 82.6%) and S3 off (83.8% → 79.1%).

## 6. A second look by an LLM judge (exploratory)

Accuracy says *whether* an answer was right. To see *how* the answers changed, GLM 5.3 Flash ran four more audits over the saved answers: 6,643 calls for $1.30, with no GPU needed. A blind hand check of two of the rubrics agreed with the judge on 13 of 20 pairwise items (κ 0.47) and 9 of 12 failure causes (κ 0.67). That is below the bar we set before running (κ ≥ 0.6 **and** ≥ 80% agreement). The two other audits were not hand-checked. **Read this section as direction, not proof.**

**Blind head-to-head.** The judge saw each pair of answers twice, in both orders, without model names. A model wins a question only if it wins one order and does not lose the other.

![Pairwise](figures/r10/7_pairwise_on.png)

- Where exactly one answer was graded correct, the judge sides with the finetuned model on S0, S1 and S2 (S2 41 to 26), and the two tie on S3 (22 to 22). That is consistent with the accuracy results.
- Over all 300 questions, the judge prefers finetuned on S0 (154 to 82) and S3 (149 to 83), but **base on S1 RAG (143 to 102) and S2 ReAct Agent (124 to 101)**. Two things drive that:
  - On code-graded questions the judge had no reference text, and it preferred base there (S2 58 to 24).
  - When both answers are correct, the rubric prefers the more concise one, and **finetuned final answers are 2.7–3× longer** on S1 and S2 (median 183 → 490 and 115 → 348 characters). The model learned the teacher's fuller answer style even as its reasoning got shorter.

**Why wrong answers failed.** A search miss (no search returned the question's source page) is decided by code. The judge then names the main cause of every other wrong or partial answer.

![Failure causes](figures/r10/8_failure_causes_on.png)

- **"Stopped too early" nearly disappears:** S1 28 → 6, S2 17 → 3, S3 12 → 5. That matches the drop in turn-budget hits.
- **"Ignored the evidence" rises:** S1 14 → 20, S2 9 → 12, S3 5 → 10. So do search misses on S1 and S3 (4 → 8, 6 → 9), because it searches less.
- **Fewer failures, but harsher ones:** S2's wrong or partial answers fall from 67 to 45, while their mean severity (0–3) rises from 1.48 to 1.82. The finetuned model makes fewer half-answers and more confident misses.

**Faithfulness.** The judge split each answer into its atomic claims and labelled each as backed by the evidence, not in it, or contradicting it.

![Faithfulness](figures/r10/9_faithfulness_on.png)

- Finetuned answers make more claims (S1 4.0 → 6.5 per answer, S2 4.4 → 6.5), and a smaller share of them is backed by the evidence (S1 79.1% → 72.4%, S2 61.0% → 57.1%, S3 91.2% → 88.5%). It adds detail from memory. Outright contradictions of the evidence stay rare in both models (1–3% of claims).
- When an answer cites a source, the source supports the claim 85–92% of the time on S1 and S3 for both models. On S2 the rate is lower: 66.9% for base, 60.9% for finetuned.

**Reasoning consistency.** In 91–100% of a 100-question sample per system, the final answer states the conclusion the reasoning reached, with no difference between the models. Shorter reasoning did not make answers drift from their reasoning.


## 7. What failed, and what it cost

- **Phase 2: knowledge fine-tuning broke the agents.** The first fine-tune used plain question/answer pairs (Dataset A). Closed-book accuracy rose (5.4% → 14.0% on the older eval), but the agent stopped searching and fell from 64.5% to 15.4%. None of 13 variants (adapter strength, MLP-only, rank 16, checkpoints, a hybrid writer) recovered both. The fix was a different dataset, not a different setting: every training row now uses the request shape of the system that will see it.
- **The pre-registered pass rule failed.** We fixed the rule before training: a significant closed-book gain on judge rows, plus significant gains on two of the three retrieval systems, plus no harm anywhere. The finetuned model passes every no-harm check but has one significant gain, not two, and no closed-book gain. So base stays the default.
- **We chose the winner on the same rows we report.** Four adapter candidates were compared on the dev set, so the winner's dev numbers are optimistic (§2's Holm column). The untouched 700-question test split would settle it, but has not been run.
- **The probe was not a reliable filter.** The 200-question synthetic probe used to shortlist candidates picked the right winner, but it scored plain step 195 at +1.0 points over base; on dev, pooled over the same three systems, that checkpoint was −2.2. Synthetic questions written from the training pages flatter the fine-tune.
- **A training tripwire raised a false alarm.** Both candidate adapters tripped the "agent stopped calling tools" alarm early in training (step 65): 1.5 calls per question against a bar of 1.7. The cause was the training data's own agent rows, which average 1–2 calls. Overriding it was right, but it cost a 50-minute decision wait on the paid box.
- **Operations.** Four GPU rentals took about 49 box hours and about $28 (Phase 1: 8.3 h; Phase 2: 17 h; base benchmark: 5.3 h; fine-tune and selection: 18.2 h). 82 failure modes were catalogued, each with its test, after incidents: thermal throttling on one host, a broken SSH host, a guard that started tearing down the box during a decision wait, and a decision script that crashed on the laptop.

## 8. Caveats

- **Dev set only, and the winner was picked on it.** Treat §2 as "strong but unconfirmed" until the test split is run.
- **Different hosts and samplers.** The base runs (2026-12-01) and the finetuned runs (2026-12-03/04) were on different L40S hosts. Base used vLLM's native sampler and the finetuned runs used FlashInfer's. Both draw from the same distribution, but this was not proven per row.
- **One judge family.** GLM 5.3 Flash grades the knowledge rows (validated against hand labels: 55/60) and runs the §6 audits. The audit rubrics agreed with a blind hand check on 13/20 and 9/12 items, below the bar we set, so §6 is exploratory. On code-graded rows the audit prompts had no reference text.
- **Small slices.** Per-stratum and per-difficulty numbers (32–120 questions each) show direction only.

## 9. Reproduce

```bash
pip install -e ".[dev,report]"
scripts/r10/fetch_traces.sh                         # the model traces from the serving box (Drive), next to each run
python -m pokesage.eval r10                         # every metric here -> data/eval/v3/r10/{metrics.json,tables.md}
python -m pokesage.eval audit --ramp 16,32,64,128   # the judge audits (paid: about $1 at GLM 5.3 Flash prices)
python scripts/r10/plots.py                         # the charts in docs/figures/r10/
python scripts/r10/readme_plots.py                  # the 14 README charts in docs/figures/readme/
```

Code: [`pokesage/eval/r10.py`](../pokesage/eval/r10.py), [`pokesage/eval/audit.py`](../pokesage/eval/audit.py), the judge prompts in [`pokesage/agents/prompts/`](../pokesage/agents/prompts/) (`audit_*.md`). Every chart also exists in a thinking-on-only version (`*_on.png`) and a both-modes version.

## Appendix: metric definitions

| Metric | Definition |
|---|---|
| Accuracy | Share of the 300 dev questions graded fully correct (code grader or judge) |
| Hallucination | A committed (not declined) answer graded fully incorrect, as a share of all 300 |
| Selective accuracy | Correct ÷ answered (not declined) |
| Tokens per correct | All output (or input) tokens over the run ÷ number of correct answers |
| Turn budget hit | The agent used up its 8 tool calls / 6 turns and was forced to answer |
| Source page found | Some search result came from the page the question was written from (judge rows only) |
| Time to answer | Estimated seconds for one user on an idle L40S, rebuilt from the trace's call graph and token counts (§3); median over the 300 questions |
| Holm | Holm–Bonferroni correction over all 30 base-vs-candidate comparisons made on dev |
