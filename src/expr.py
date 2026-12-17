import ast
import re

ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Load,
           ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor,
           ast.Invert, ast.USub, ast.LShift, ast.RShift)


def nvars(src):
    idx = [int(m) for m in re.findall(r"\bv(\d+)\b", src)]
    return max(idx) + 1 if idx else 0


def nodes(src):
    """Nombre de noeuds de l'AST (opérateurs, variables, constantes), comme dans les papiers."""
    tree = ast.parse(src, mode="eval")
    return sum(isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant))
               for n in ast.walk(tree))


def ops(src):
    """Nombre d'opérateurs de l'AST, sans compter les variables ni les constantes."""
    tree = ast.parse(src, mode="eval")
    return sum(isinstance(n, (ast.BinOp, ast.UnaryOp)) for n in ast.walk(tree))


def compile_expr(src, n_vars, bits):
    """Retourne f(env) -> entier non signé sur `bits` bits. Lève ValueError si l'expression est invalide."""
    tree = ast.parse(src.strip(), mode="eval")
    mask = (1 << bits) - 1
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise ValueError(f"noeud interdit : {type(node).__name__}")
        if isinstance(node, ast.Name):
            if not re.fullmatch(r"v\d+", node.id):
                raise ValueError(f"nom interdit : {node.id}")
            if int(node.id[1:]) >= n_vars:
                raise ValueError(f"variable hors plage : {node.id}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, int):
            raise ValueError("constante non entière")

    def evaluate(node, env):
        if isinstance(node, ast.Expression):
            return evaluate(node.body, env)
        if isinstance(node, ast.Constant):
            return node.value & mask
        if isinstance(node, ast.Name):
            return env[node.id] & mask
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand, env)
            if isinstance(node.op, ast.Invert):
                return (~value) & mask
            if isinstance(node.op, ast.USub):
                return (-value) & mask
            raise ValueError(f"opérateur unaire interdit : {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left, env)
            right = evaluate(node.right, env)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.BitAnd):
                value = left & right
            elif isinstance(node.op, ast.BitOr):
                value = left | right
            elif isinstance(node.op, ast.BitXor):
                value = left ^ right
            elif isinstance(node.op, ast.LShift):
                value = 0 if right >= bits else (left << right)
            elif isinstance(node.op, ast.RShift):
                value = 0 if right >= bits else (left >> right)
            else:
                raise ValueError(f"opérateur interdit : {type(node.op).__name__}")
            return value & mask

    def f(env):
        return evaluate(tree, env)

    return f