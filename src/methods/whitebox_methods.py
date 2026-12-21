from src.expr import compile_expr
from src.methods.whitebox_llm import build_prompt, build_prompt_cot

_RESULT_PREFIX = "RESULT:"
_UNICODE_OPERATORS = {
    "\u2212": "-", "\u00d7": "*", "\u2227": "&",
    "\u2228": "|", "\u2295": "^", "\u00ac": "~",
}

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
        except (ValueError, SyntaxError) as error:
            candidate, reason = None, f"hors grammaire : {error}"
    history = [{"round": 1, "raw": raw, "cand": candidate, "reason": reason}]
    return candidate, 1, history, reason

def _normalize_operators(text):
    for symbol, ascii_op in _UNICODE_OPERATORS.items():
        text = text.replace(symbol, ascii_op)
    return text


def parse_cot(raw):
    """Retourne (expression ou None, raison). Prend la dernière ligne RESULT: de la réponse."""
    if not raw or not raw.strip():
        return None, "réponse vide"
    results = [line.strip() for line in raw.splitlines()
               if line.strip().startswith(_RESULT_PREFIX)]
    if not results:
        return None, "RESULT absent (réponse tronquée ou format non respecté)"
    expression = _normalize_operators(results[-1][len(_RESULT_PREFIX):]).strip().strip("`").strip()
    if not expression:
        return None, "RESULT vide"
    reason = "ok" if len(results) == 1 else f"ok ({len(results)} lignes RESULT, dernière retenue)"
    return expression, reason