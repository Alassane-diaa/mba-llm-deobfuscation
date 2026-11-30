from src.methods.whitebox_llm import build_prompt


def run_single(ask, expression, n_vars, bits, call_and_parse,
               output_mode="plain", system=None):
    prompt = build_prompt(expression, bits, output_mode)
    candidate, raw, reason = call_and_parse(
        ask,
        prompt,
        n_vars,
        bits,
        system=system,
        output_mode=output_mode,
    )
    history = [{"round": 1, "raw": raw, "cand": candidate, "reason": reason}]
    return candidate, 1, history, reason
