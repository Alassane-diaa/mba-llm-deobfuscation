import argparse
import ast
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


_VARIABLE_RE = re.compile(r"v[0-9]+\Z")
_INTEGER_RE = re.compile(
    r"(?:0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)(?:[uU](?:ll|l)?|(?:ll|l)[uU]?)?\Z",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(
    r"\s+|//[^\r\n]*|/\*.*?\*/|"
    r"0[xX][0-9a-fA-F]+(?:[uU](?:ll|l)?|(?:ll|l)[uU]?)?|"
    r"0[bB][01]+(?:[uU](?:ll|l)?|(?:ll|l)[uU]?)?|"
    r"[0-9]+(?:[uU](?:ll|l)?|(?:ll|l)[uU]?)?|"
    r"[A-Za-z_][A-Za-z_0-9]*|<<|>>|[()+\-*&|^~]",
    re.IGNORECASE | re.DOTALL,
)
_TYPE_WORDS = {
    "unsigned", "signed", "long", "short", "int", "char", "const",
    "volatile", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "size_t", "uintptr_t",
}
_BINARY_OPERATORS = {
    ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor,
    ast.LShift, ast.RShift,
}


def get_variables(expression):
    """Return referenced vN variables in numeric order."""
    tree = ast.parse(expression, mode="eval")
    variables = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not _VARIABLE_RE.fullmatch(node.id):
                raise ValueError(f"nom de variable non pris en charge : {node.id}")
            variables.add(node.id)
    return sorted(variables, key=lambda name: int(name[1:]))


def _validate_expression(expression, allowed_variables=None):
    tree = ast.parse(expression, mode="eval")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not _VARIABLE_RE.fullmatch(node.id):
                raise ValueError(f"nom de variable non pris en charge : {node.id}")
            names.add(node.id)
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                raise ValueError("seuls les entiers sont pris en charge")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY_OPERATORS:
                raise ValueError(f"opérateur non pris en charge : {type(node.op).__name__}")
            if isinstance(node.op, (ast.LShift, ast.RShift)):
                if not (isinstance(node.right, ast.Constant)
                        and isinstance(node.right.value, int)
                        and 0 <= node.right.value < 32):
                    raise ValueError("décalage sans constante entre 0 et 31")            
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.Invert, ast.USub)):
                raise ValueError(f"opérateur unaire non pris en charge : {type(node.op).__name__}")
        elif not isinstance(
            node,
            (
                ast.Expression,
                ast.Load,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.BitAnd,
                ast.BitOr,
                ast.BitXor,
                ast.Invert,
                ast.USub,
                ast.LShift,
                ast.RShift,
            ),
        ):
            raise ValueError(f"syntaxe non prise en charge : {type(node).__name__}")
    if allowed_variables is not None and not names.issubset(allowed_variables):
        raise ValueError("la sortie C utilise une variable absente de l'expression")
    return tree


def normalize_tigress_output(c_source):
    """Extract and normalize the single returned C expression."""
    source = re.sub(r"/\*.*?\*/|//[^\r\n]*", " ", c_source, flags=re.DOTALL)
    function = re.search(
        r"\bobfuscate\s*\([^;{}]*\)\s*\{",
        source,
        flags=re.DOTALL,
    )
    if function is None:
        raise ValueError("fonction C obfuscate introuvable")
    body_start = function.end()
    depth = 1
    body_end = body_start
    while body_end < len(source) and depth:
        if source[body_end] == "{":
            depth += 1
        elif source[body_end] == "}":
            depth -= 1
        body_end += 1
    if depth:
        raise ValueError("corps C obfuscate incomplet")
    function_body = source[body_start:body_end - 1]
    returns = re.findall(r"\breturn\b(.*?)\s*;", function_body, flags=re.DOTALL)
    if len(returns) != 1:
        raise ValueError(f"un seul return C était attendu, {len(returns)} trouvé(s)")

    text = returns[0].strip()
    tokens = []
    position = 0
    for match in _TOKEN_RE.finditer(text):
        if match.start() != position and text[position:match.start()].strip():
            raise ValueError(f"jeton C non pris en charge : {text[position:match.start()]!r}")
        token = match.group()
        position = match.end()
        if token.isspace() or token.startswith("//") or token.startswith("/*"):
            continue
        tokens.append(token)
    if text[position:].strip():
        raise ValueError(f"jeton C non pris en charge : {text[position:]!r}")

    stripped = []
    index = 0
    while index < len(tokens):
        if tokens[index] == "(":
            end = index + 1
            while end < len(tokens) and tokens[end] not in {")", "(", "+", "-", "*", "&", "|", "^", "~"}:
                end += 1
            cast_words = tokens[index + 1:end]
            if (
                end < len(tokens)
                and tokens[end] == ")"
                and cast_words
                and all(word.lower() in _TYPE_WORDS for word in cast_words)
            ):
                index = end + 1
                continue
        stripped.append(tokens[index])
        index += 1

    normalized = []
    for token in stripped:
        if _INTEGER_RE.fullmatch(token):
            suffixless = re.sub(r"[uUlL]+$", "", token)
            if suffixless.lower().startswith("0x"):
                value = int(suffixless, 16)
            elif suffixless.lower().startswith("0b"):
                value = int(suffixless, 2)
            elif len(suffixless) > 1 and suffixless.startswith("0"):
                value = int(suffixless, 8)
            else:
                value = int(suffixless, 10)
            normalized.append(str(value))
        else:
            normalized.append(token)

    expression = ast.unparse(ast.parse(" ".join(normalized), mode="eval"))
    _validate_expression(expression)
    return expression


def _make_c_source(expression, variables):
    parameters = ", ".join(f"unsigned int {name}" for name in variables) or "void"
    return (
        f"unsigned int obfuscate({parameters}) {{\n"
        f"  return (unsigned int)({expression});\n"
        "}\n"
        "int main(void) { return 0; }\n"
    )


def _run_tigress(executable, expression, variables, repeat=1):
    with tempfile.TemporaryDirectory(prefix="obfuscate-") as directory:
        source_path = Path(directory) / "input.c"
        output_path = Path(directory) / "output.c"
        source_path.write_text(_make_c_source(expression, variables), encoding="utf-8")
        result = subprocess.run(
            [
                executable,
                "--Transform=EncodeArithmetic",
                "--Functions=obfuscate",
                f"--EncodeArithmeticRepeatTimes={repeat}",
                str(source_path),
                f"--out={output_path}",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"Tigress a échoué (code {result.returncode})"
                + (f" : {detail}" if detail else "")
            )
        try:
            return output_path.read_text(encoding="utf-8")
        except OSError as error:
            raise RuntimeError(f"sortie Tigress introuvable : {error}") from error


def _find_tigress():
    executable = shutil.which("tigress")
    install_help = (
        "Installez Tigress depuis son site officiel et ajoutez son exécutable "
        "au PATH avant de relancer ce script."
    )
    if executable is None:
        raise RuntimeError(f"Tigress est introuvable. {install_help}")
    try:
        result = subprocess.run(
            [executable, "--Version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Impossible d'exécuter tigress --Version. {install_help}") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            "tigress --Version a échoué"
            + (f" : {detail}" if detail else "")
            + f". {install_help}"
        )
    return executable


def _write_output(path, content, force):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)
        if force:
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)
            temporary_path.unlink()
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_pass(lines, tigress, repeat):
    """Apply one Tigress pass. A failed line becomes an empty line."""
    results = []
    succeeded = 0
    failed = 0
    for line_number, target in enumerate(lines, start=1):
        if not target.strip():
            print(f"Ligne {line_number} : entrée vide (échec d'une passe précédente)", file=sys.stderr)
            results.append("")
            failed += 1
            continue
        try:
            variables = get_variables(target)
            _validate_expression(target)
        except (SyntaxError, ValueError) as error:
            print(f"Ligne {line_number} : expression d'entrée invalide : {error}", file=sys.stderr)
            results.append("")
            failed += 1
            continue
        try:
            c_source = _run_tigress(tigress, target, variables, repeat)
            candidate = normalize_tigress_output(c_source)
            _validate_expression(candidate, set(variables))
            results.append(candidate)
            succeeded += 1
        except (OSError, RuntimeError, subprocess.TimeoutExpired, SyntaxError, ValueError) as error:
            print(f"Ligne {line_number} : {error}", file=sys.stderr)
            results.append("")
            failed += 1
    return results, succeeded, failed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Obfuscation Tigress EncodeArithmetic d'expressions Python."
    )
    parser.add_argument("input", type=Path, help="fichier d'expressions, une par ligne")
    parser.add_argument("-o", "--output", type=Path, help="fichier de sortie")
    parser.add_argument("--repeat", type=int, default=1, help="nombre de répétitions natives de EncodeArithmetic (défaut 1)")
    parser.add_argument("--force", action="store_true", help="autoriser l'écrasement")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat doit être au moins 1")

    input_path = args.input
    output_path = args.output or input_path.with_name(
        f"{input_path.stem}.obfuscated{input_path.suffix}"
    )
    try:
        contents = input_path.read_text(encoding="utf-8")
    except OSError as error:
        parser.error(f"impossible de lire {input_path} : {error}")
    if output_path.exists() and not args.force:
        parser.error(f"{output_path} existe déjà ; utilisez --force pour l'écraser")
    try:
        tigress = _find_tigress()
    except RuntimeError as error:
        parser.error(str(error))

    trailing_newline = contents.endswith(("\n", "\r"))
    results, succeeded, failed = run_pass(contents.splitlines(), tigress, args.repeat)
    text = "\n".join(results) + ("\n" if results and trailing_newline else "")
    try:
        _write_output(output_path, text, args.force)
    except OSError as error:
        parser.error(f"impossible d'écrire {output_path} : {error}")
    print(f"Répétitions {args.repeat} : réussies {succeeded} ; échouées {failed} -> {output_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main())