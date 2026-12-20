from src.expr import compile_expr
from src.methods.whitebox_llm import build_prompt, build_prompt_cot, parse_cot


def run_single(ask, expression, n_vars, bits, call_and_parse,
               output_mode="plain", system=None, prompt_style="direct"):
    if prompt_style == "cot":
        if output_mode != "plain":
            raise ValueError("prompt_style 'cot' n'accepte que output_mode 'plain'")
        return _run_cot(ask, expression, n_vars, bits, system)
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


def _run_cot(ask, expression, n_vars, bits, system):
    raw = ask(build_prompt_cot(expression, bits), system=system)
    candidate, reason = parse_cot(raw)
    if candidate is not None:
        try:
            compile_expr(candidate, n_vars, bits)
        except ValueError as error:
            candidate, reason = None, f"hors grammaire : {error}"
    history = [{"round": 1, "raw": raw, "cand": candidate, "reason": reason}]
    return candidate, 1, history, reason