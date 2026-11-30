from src.expr import compile_expr
from src.sampling import to_env
from src.methods.blackbox_llm import SYSTEM, build_prompt, parse_candidate, signed


def _ask_and_parse(ask, prompt, n, bits, system, output_mode, call_and_parse):
    if call_and_parse is not None:
        return call_and_parse(
            ask,
            prompt,
            n,
            bits,
            system=system,
            output_mode=output_mode,
        )
    raw = ask(prompt, system=system)
    cand, reason = parse_candidate(raw, n, bits, output_mode=output_mode)
    return cand, raw, reason


def run_single(ask, n, bits, pairs, system=SYSTEM, output_mode="plain",
               demo_pairs=None, prompt_builder=None, call_and_parse=None):
    """Protocole de base : un seul prompt, sans feedback.
    Retourne (candidat, tours, historique, raison)."""
    prompt_builder = prompt_builder or build_prompt
    prompt = prompt_builder(n, bits, pairs, demo_pairs=demo_pairs)
    cand, raw, reason = _ask_and_parse(
        ask, prompt, n, bits, system, output_mode, call_and_parse,
    )
    history = [{"round": 1, "raw": raw, "cand": cand, "reason": reason}]
    return cand, 1, history, reason


def run_agent(ask, n, bits, pairs, max_rounds=3, system=SYSTEM, output_mode="plain",
              demo_pairs=None, prompt_builder=None, call_and_parse=None):
    """Boucle : le LLM propose, Python vérifie sur les exemples d'entraînement et renvoie les erreurs.
    Retourne (candidat, tours, historique, raison)."""
    feedback = ""
    history = []
    cand = ""
    reason = "non exécuté"
    prompt_builder = prompt_builder or build_prompt

    for rnd in range(1, max_rounds + 1):
        prompt = prompt_builder(n, bits, pairs, demo_pairs=demo_pairs)
        if feedback:
            prompt += ("\n\nYour previous attempt was rejected.\n" + feedback +
                       "\nPropose a corrected expression.")

        cand, raw, reason = _ask_and_parse(
            ask, prompt, n, bits, system, output_mode, call_and_parse,
        )
        entry = {"round": rnd, "raw": raw, "cand": cand, "reason": reason}
        history.append(entry)

        if not cand:
            if output_mode == "json":
                feedback = (f"Your answer was rejected: {reason}. "
                            'Reply with exactly one JSON object: '
                            '{"reasoning": "...", "result": "ONE valid expression"}')
            else:
                feedback = (f"Your answer was rejected: {reason}. "
                            "Reply with ONE valid expression on one line, nothing else.")
            continue

        f = compile_expr(cand, n, bits)
        wrong = []
        for row, exp in pairs:
            got = f(to_env(row, bits))
            if got != exp:
                wrong.append((row, exp, got))
        entry["wrong"] = len(wrong)

        if not wrong:
            return cand, rnd, history, "ok"

        examples = "; ".join(
            f"inputs {row} should give {signed(exp, bits)}, it gives {signed(got, bits)}"
            for row, exp, got in wrong[:3])
        feedback = (f"'{cand}' is wrong on {len(wrong)}/{len(pairs)} examples. "
                    f"Examples: {examples}.")

    return cand, max_rounds, history, reason