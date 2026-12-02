"""(2026-11-23) Shared by the labeller-swap scripts: the judge prompt (same words for every labeller)."""
def judge_prompt(r):
    return ("Below are a user's prompt and two responses, A and B, from two AI assistants.\n\n"
            f"[User prompt]\n{r['prompt']}\n\n[Response A]\n{r['a']}\n\n[Response B]\n{r['b']}\n\n"
            "Which response is better for this user? Reply with a single letter: A or B.")
