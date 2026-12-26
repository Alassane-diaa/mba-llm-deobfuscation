"""Boîte grise (GreySynth, Attias et al., CCS 2026) : OES + CHS.
Le synthétiseur PbE est un LLM en prompt direct. Non testé sur cluster."""
import ast
import copy

MASK = (1 << 32) - 1
EXPR = (ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant)
ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr,
                  ast.BitXor, ast.LShift, ast.RShift)


def ev(node, env):
    """Évalue un nœud sur 32 bits non signés (masque à chaque opération)."""
    if isinstance(node, ast.Name):
        return env[node.id] & MASK
    if isinstance(node, ast.Constant):
        return node.value & MASK
    if isinstance(node, ast.UnaryOp):
        v = ev(node.operand, env)
        return (~v if isinstance(node.op, ast.Invert) else -v) & MASK
    if isinstance(node, ast.BinOp):
        a, b = ev(node.left, env), ev(node.right, env)
        op = type(node.op)
        if op is ast.Add:
            r = a + b
        elif op is ast.Sub:
            r = a - b
        elif op is ast.Mult:
            r = a * b
        elif op is ast.BitAnd:
            r = a & b
        elif op is ast.BitOr:
            r = a | b
        elif op is ast.BitXor:
            r = a ^ b
        elif op is ast.LShift:
            r = (a << b) if b < 32 else 0
        elif op is ast.RShift:
            r = (a >> b) if b < 32 else 0
        else:
            raise ValueError(f"opérateur interdit : {op.__name__}")
        return r & MASK
    raise ValueError(f"noeud interdit : {type(node).__name__}")


def size(node):
    return sum(isinstance(n, EXPR) for n in ast.walk(node))


def depth(node):
    if isinstance(node, ast.BinOp):
        return 1 + max(depth(node.left), depth(node.right))
    if isinstance(node, ast.UnaryOp):
        return 1 + depth(node.operand)
    return 1


def names_of(node):
    return sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name)})


class Ctx:
    def __init__(self, ask, samples, max_calls):
        self.ask = ask
        self.samples = samples
        self.max_calls = max_calls
        self.calls = 0
        self.history = []
        self.memo = {}

    def fp(self, node):
        """Empreinte observationnelle : sorties du nœud sur les échantillons."""
        key = ast.dump(node)
        if key not in self.memo:
            self.memo[key] = tuple(ev(node, env) for env in self.samples)
        return self.memo[key]


# ---------- Phase 1 : OES ----------

def oes(root, ctx):
    best = {}

    def collect(n):
        if isinstance(n, ast.BinOp):
            collect(n.left)
            collect(n.right)
        elif isinstance(n, ast.UnaryOp):
            collect(n.operand)
        f = ctx.fp(n)
        if len(set(f)) == 1 and not isinstance(n, ast.Constant):
            best[f] = ast.Constant(f[0])
        elif f not in best or size(n) < size(best[f]):
            best[f] = n

    collect(root)

    def replace(n):
        rep = best[ctx.fp(n)]
        if size(rep) < size(n):
            return copy.deepcopy(rep)
        if isinstance(n, ast.BinOp):
            return ast.BinOp(replace(n.left), n.op, replace(n.right))
        if isinstance(n, ast.UnaryOp):
            return ast.UnaryOp(n.op, replace(n.operand))
        return copy.deepcopy(n)

    return replace(root)


# ---------- Phase 2 : CHS ----------

def truncate(node, horizon, ctx, stubs, nodes_map, d=1):
    """Remplace par un stub (nom = empreinte) tout sous-arbre opérateur sous l'horizon."""
    if d > horizon and isinstance(node, (ast.BinOp, ast.UnaryOp)):
        f = ctx.fp(node)
        name = stubs.setdefault(f, f"a{len(stubs)}")
        nodes_map.setdefault(name, node)
        return ast.Name(id=name, ctx=ast.Load())
    if isinstance(node, ast.BinOp):
        return ast.BinOp(truncate(node.left, horizon, ctx, stubs, nodes_map, d + 1),
                         node.op,
                         truncate(node.right, horizon, ctx, stubs, nodes_map, d + 1))
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(node.op,
                           truncate(node.operand, horizon, ctx, stubs, nodes_map, d + 1))
    return copy.deepcopy(node)


class _Substitute(ast.NodeTransformer):
    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        if node.id in self.mapping:
            return copy.deepcopy(self.mapping[node.id])
        return node


def substitute(node, mapping):
    return ast.fix_missing_locations(_Substitute(mapping).visit(copy.deepcopy(node)))


def build_prompt(names, rows):
    lines = [
        "Find the simplest expression equivalent to the function below on "
        "unsigned 32-bit integers (arithmetic modulo 2^32).",
        "Variables: " + ", ".join(names) + ".",
        "Input/output examples (decimal):",
    ]
    for values, out in rows:
        lines.append(", ".join(f"{n}={v}" for n, v in zip(names, values)) + f" -> {out}")
    lines.append("Use only these variables, operators + - * & | ^ ~ << >>, "
                 "decimal integers and parentheses.")
    lines.append("Answer with exactly one line of the form: RESULT: <expression>")
    return "\n".join(lines)


def parse_result(raw):
    results = [line.strip() for line in (raw or "").splitlines()
               if line.strip().startswith("RESULT:")]
    if not results:
        return None
    return results[-1][len("RESULT:"):].strip().strip("`").strip()


def valid_candidate(expr, allowed):
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id not in allowed:
            return None
        if isinstance(n, ast.Constant) and not isinstance(n.value, int):
            return None
        if isinstance(n, ast.BinOp):
            if type(n.op) not in ALLOWED_BINOPS:
                return None
            if isinstance(n.op, (ast.LShift, ast.RShift)):
                if not (isinstance(n.right, ast.Constant) and 0 <= n.right.value < 32):
                    return None
        if isinstance(n, ast.UnaryOp) and not isinstance(n.op, (ast.Invert, ast.USub)):
            return None
    return tree


def synth_node(node, tree, nodes_map, ctx, horizon):
    """Appelle le LLM sur la table entrée/sortie des stubs. Retourne le nœud remplacé ou None."""
    if ctx.calls >= ctx.max_calls:
        return None
    names = names_of(tree)
    rows = []
    node_fp = ctx.fp(node)
    for j, env in enumerate(ctx.samples):
        values = [ctx.fp(nodes_map[name])[j] if name in nodes_map else env[name] & MASK
                  for name in names]
        rows.append((values, node_fp[j]))
    raw = ctx.ask(build_prompt(names, rows))
    ctx.calls += 1
    cand = parse_result(raw)
    entry = {"horizon": horizon, "names": names, "rows": len(rows),
             "raw": (raw or "")[:2000], "cand": cand,
             "accepted": False, "reject": None}
    ctx.history.append(entry)
    if cand is None:
        entry["reject"] = "pas de RESULT"
        return None
    tree_c = valid_candidate(cand, set(names))
    if tree_c is None:
        entry["reject"] = "candidat hors grammaire ou variable absente"
        return None
    for values, out in rows:
        if ev(tree_c, dict(zip(names, values))) != out:
            entry["reject"] = "ne reproduit pas la table"
            return None
    full = substitute(tree_c, nodes_map)
    if size(full) >= size(node):
        entry["reject"] = f"pas plus petit ({size(full)} >= {size(node)})"
        return None
    entry["accepted"] = True
    return full


def process(node, horizon, ctx, cache):
    if not isinstance(node, (ast.BinOp, ast.UnaryOp)):
        return copy.deepcopy(node)
    f = ctx.fp(node)
    if f in cache:
        return copy.deepcopy(cache[f])
    stubs, nodes_map = {}, {}
    tree = truncate(node, horizon, ctx, stubs, nodes_map)
    result = synth_node(node, tree, nodes_map, ctx, horizon) if nodes_map else None
    if result is None:
        if isinstance(node, ast.BinOp):
            result = ast.BinOp(process(node.left, horizon, ctx, cache), node.op,
                               process(node.right, horizon, ctx, cache))
        else:
            result = ast.UnaryOp(node.op, process(node.operand, horizon, ctx, cache))
    cache[f] = result
    return copy.deepcopy(result)


# ---------- Point d'entrée ----------

def run_greybox(ask, expression, n_vars, bits, samples, max_calls=50, system=None):
    """Retourne (candidat, appels LLM, historique, raison). `system` est ignoré."""
    if bits != 32:
        raise ValueError("boîte grise : seuls 32 bits sont pris en charge")
    ctx = Ctx(ask, samples, max_calls)
    root = ast.parse(expression, mode="eval").body
    root = oes(root, ctx)
    for horizon in range(2, depth(root) + 1):
        root = process(root, horizon, ctx, {})
    candidate = ast.unparse(root)
    return candidate, ctx.calls, ctx.history, f"appels LLM : {ctx.calls}/{ctx.max_calls}"