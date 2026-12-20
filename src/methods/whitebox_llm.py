RESULT_PREFIX = "RESULT:"

def build_prompt(expression, bits=32, output_mode="plain"):
    prompt = (
        "You are an expert in binary code deobfuscation and mixed "
        "Boolean-arithmetic expressions.\n"
        f"Find the simplest expression equivalent to the expression below. "
        f"All variables are unsigned {bits}-bit bit-vectors; arithmetic wraps "
        f"modulo 2^{bits}.\n"
        "Use only variables v0, v1, ..., operators + - * & | ^ ~ << >>, "
        "decimal integer literals, and parentheses.\n"
        "Output only the equivalent expression on one line, without explanation.\n\n"
        "Obfuscated expression:\n"
        f"{expression}"
    )
    if output_mode == "json":
        prompt += (
            '\n\nReply with exactly one JSON object and nothing else:\n'
            '{"reasoning": "...", "result": "..."}\n'
            "The result field must contain only the final expression."
        )
    return prompt


def build_prompt_cot(expression, bits=32):
    return (
        "You are an expert in binary code deobfuscation and mixed "
        "Boolean-arithmetic expressions.\n"
        f"Find the simplest expression equivalent to the expression below. "
        f"All variables are unsigned {bits}-bit bit-vectors; arithmetic wraps "
        f"modulo 2^{bits}.\n"
        "Use only variables v0, v1, ..., operators + - * & | ^ ~ << >>, "
        "decimal integer literals, and parentheses.\n\n"
        "Work step by step and reason however you find useful.\n"
        "Finish with one line of the form:\n"
        "RESULT: <expression>\n\n"
        "Obfuscated expression:\n"
        f"{expression}"
    )


def parse_cot(raw):
    """Retourne (expression ou None, raison). Prend la dernière ligne RESULT: de la réponse."""
    if not raw or not raw.strip():
        return None, "réponse vide"
    results = [line.strip() for line in raw.splitlines()
               if line.strip().startswith(RESULT_PREFIX)]
    if not results:
        return None, "RESULT absent (réponse tronquée ou format non respecté)"
    expression = results[-1][len(RESULT_PREFIX):].strip().strip("`").strip()
    if not expression:
        return None, "RESULT vide"
    reason = "ok" if len(results) == 1 else f"ok ({len(results)} lignes RESULT, dernière retenue)"
    return expression, reason