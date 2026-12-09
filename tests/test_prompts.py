"""Plan 38 Task 3: the prompt rules added against the failure catalog (base 9B runs) stay in the pinned prompts."""
from pathlib import Path

from pokesage.agents import prompts
from pokesage.synth import validate

SYNTH = Path(__file__).resolve().parents[1] / "pokesage" / "synth" / "prompts"


def test_tool_prompts_forbid_pseudo_tools_and_stringified_args():
    for name in ("react_agent", "data_agent", "calc_agent", "knowledge_agent", "strategist"):
        text = prompts.load(name).render()
        assert "by their exact names" in text and 'never a list or a number written inside a string' in text, name
    assert "There is no answer tool" in prompts.load("react_agent").render()
    assert "there is no SpecialistReport, findings or final_answer tool" in prompts.load("calc_agent").render()


def test_teacher_prompts_carry_no_words_a_think_would_leak():
    """DeepSeek narrated grounded.md's 'requirements'/'example' framing in 42/200 thinks: the new prompt must not trip the filter."""
    for f in ("grounded.md", "rationale.md"):
        text = (SYNTH / f).read_text()
        assert "requirement" not in text.lower() and "this is an example" not in text.lower(), f


def test_screen_prompt_fails_instruction_talk_and_true_but_unshown_facts():
    text = (SYNTH / "screen_think.md").read_text()
    assert "talks about instructions" in text and "even when the claim is true in the real games" in text
    assert "get_pokemon" in text and "walkthrough_next" in text
    assert validate.META_TALK.pattern   # the code filter runs before the screen
    assert validate.META_TALK.search("As stated in the instructions, choose fact.")
    assert validate.META_TALK.search("The rules say each goal is one sentence.")
    assert "Flag" not in prompts.load("critic").render()
    assert "out_of_scope" in prompts.load("router").body
