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