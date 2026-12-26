import argparse
import hashlib
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.expr import compile_expr, nvars
from src.metrics import evaluate
from src.providers import get_provider
from src.sampling import test_inputs, to_env, train_inputs
from src.methods import blackbox_methods
from src.methods.blackbox_llm import (
    build_system,
    build_prompt as build_blackbox_prompt,
    demo_examples,
    load_demo_functions,
    parse_candidate,
    select_demo_functions,
)
from src.methods import whitebox_methods, greybox_methods


def parse_vars(text):
    if not text or not text.strip():
        raise argparse.ArgumentTypeError("--vars ne peut pas être vide")

    values = []
    for item in text.split(","):
        item = item.strip()
        if not re.fullmatch(r"[+-]?\d+", item):
            raise argparse.ArgumentTypeError(
                f"valeur invalide dans --vars : {item!r}; entrez des entiers séparés par des virgules"
            )
        try:
            value = int(item)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"valeur invalide dans --vars : {item!r}; entrez des entiers séparés par des virgules"
            )
        if not 1 <= value <= 6:
            raise argparse.ArgumentTypeError(
                f"valeur hors intervalle dans --vars : {value}; les valeurs permises vont de 1 à 6"
            )
        values.append(value)
    return sorted(set(values))


def read_expressions(path, preserve_empty=False):
    with Path(path).open(encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    if preserve_empty:
        for line_number, expression in enumerate(lines, start=1):
            if not expression:
                raise ValueError(f"{path} : expression vide à la ligne {line_number}")
        return lines
    return [expression for expression in lines if expression]


def select_targets(lines, vars_list, start=0, limit=None):
    selected = [(i, target) for i, target in enumerate(lines)
                if nvars(target) in vars_list]
    if limit is None:
        return selected[start:]
    return selected[start:start + limit]


def target_seed(target, salt):
    """Graine propre à chaque cible : deux expressions n'ont pas les mêmes entrées."""
    return int(hashlib.sha256(f"{salt}|{target}".encode("utf-8")).hexdigest()[:8], 16)


def call_llm(ask, prompt, n_vars, bits, system=None, output_mode="plain"):
    raw = ask(prompt, system=system)
    candidate, reason = parse_candidate(raw, n_vars, bits, output_mode=output_mode)
    return candidate, raw, reason


def summary(recs, path):
    n = len(recs)
    if not n:
        print("Aucun résultat.")
        return

    succ = [r for r in recs if r.get("success")]
    proven = [r for r in recs if r.get("proven")]
    timeouts = [r for r in recs if (r.get("proof") or {}).get("status") == "timeout"]
    cex = [r for r in recs if (r.get("proof") or {}).get("status") == "counterexample"]
    tot_c = sum(r.get("correct", 0) for r in recs)
    tot_t = sum(r.get("total", 0) for r in recs)
    quality_ops = [r["quality_ops"] for r in proven
                   if r.get("quality_ops") is not None]

    print(f"\nRésultats : {path}")
    print(f"Réponses valides (parsing) : {sum(bool(r.get('valid')) for r in recs)}/{n}")
    print(f"Réussite par échantillons : {len(succ)}/{n} = {len(succ)/n:.1%}")
    print(f"Prouvées équivalentes (Z3) : {len(proven)}/{n} = {len(proven)/n:.1%}")
    print(f"Contre-exemples Z3 : {len(cex)} | timeouts Z3 : {len(timeouts)}")
    if tot_t:
        print(f"Correspondance moyenne sur les tests : {tot_c/tot_t:.1%}")
    print(f"Tours moyens : {sum(r.get('rounds', 0) for r in recs)/n:.2f}")
    print(f"Temps moyen par expression : {sum(r.get('seconds', 0) for r in recs)/n:.2f}s")
    if quality_ops:
        mean_quality = sum(quality_ops) / len(quality_ops)
        median_quality = statistics.median(quality_ops)
        print(f"Qualité opérateurs (moyenne, sur {len(quality_ops)} prouvées) : "
              f"{mean_quality:.2f}")
        print(f"Qualité opérateurs (médiane, sur {len(quality_ops)} prouvées) : "
              f"{median_quality:.2f}")

    reasons = Counter(r.get("reason") or r.get("error") or "-" for r in recs)
    print("Raisons :")
    for reason, count in reasons.most_common():
        print(f"  {count:3d}  {reason}")

    grouped = defaultdict(list)
    for rec in recs:
        grouped[nvars(rec["target"])].append(rec)

    headers = ("n", "expressions", "valides", "réussites échantillons",
               "prouvées Z3", "qualité moyenne", "qualité médiane", "temps moyen (s)")
    rows = []
    for var_count in sorted(grouped):
        group = grouped[var_count]
        proven_group = [rec for rec in group if rec.get("proven")]
        qualities = [rec["quality_ops"] for rec in proven_group
                     if rec.get("quality_ops") is not None]
        rows.append((
            str(var_count),
            str(len(group)),
            str(sum(bool(rec.get("valid")) for rec in group)),
            str(sum(bool(rec.get("success")) for rec in group)),
            str(len(proven_group)),
            f"{sum(qualities) / len(qualities):.2f}" if qualities else "n/a",
            f"{statistics.median(qualities):.2f}" if qualities else "n/a",
            f"{sum(rec.get('seconds', 0) for rec in group) / len(group):.2f}",
        ))

    widths = [max(len(header), *(len(row[i]) for row in rows))
              for i, header in enumerate(headers)]

    def format_row(row):
        return "  ".join(value.ljust(width) for value, width in zip(row, widths))

    print("\nRésumé par nombre de variables")
    print(format_row(headers))
    print(format_row(tuple("-" * width for width in widths)))
    for row in rows:
        print(format_row(row))


def write_record(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _output_path(args):
    stem = Path(args.file).stem
    variables = "-".join(str(value) for value in args.vars)
    name = f"{args.mode}_{stem}"
    if args.mode == "blackbox":
        name += f"_{args.provider}_{args.method}"
    if args.prompt == "cot":
        name += "_cot"
    name += f"_vars{variables}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    return Path("results/raw") / name


def run_experiment(args):
    if args.mode == "blackbox":
        input_lines = read_expressions(args.file)
        selected_targets = select_targets(
            input_lines, args.vars, start=args.start, limit=args.limit,
        )
        selected = [(index, target, target) for index, target in selected_targets]
        prompt_builder = build_blackbox_prompt
        system = build_system(output_mode=args.output)
        provider_shots = args.shots
    else:
        obfuscated_lines = read_expressions(args.file, preserve_empty=True)
        target_lines = read_expressions(args.target, preserve_empty=True)
        if len(obfuscated_lines) != len(target_lines):
            raise ValueError(
                "les fichiers whitebox doivent contenir le même nombre de lignes "
                f"({len(obfuscated_lines)} expressions obfusquées, "
                f"{len(target_lines)} cibles)"
            )
        selected_targets = select_targets(
            target_lines, args.vars, start=args.start, limit=args.limit,
        )
        selected = [
            (index, obfuscated_lines[index], target)
            for index, target in selected_targets
        ]
        system = None
        provider_shots = 0

    max_output_tokens = args.max_output_tokens if args.output == "json" else None
    ask, tag = get_provider(
        args.provider,
        args.model,
        output_mode=args.output,
        max_output_tokens=max_output_tokens,
        shots=provider_shots,
    )

    demo_functions = []
    if args.mode == "blackbox" and args.shots:
        demo_functions = load_demo_functions()

    output_path = _output_path(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with output_path.open("w", encoding="utf-8") as handle:
        for index, expression, target in selected:
            if args.mode == "blackbox":
                record = {
                    "id": index,
                    "target": target,
                    "provider": tag,
                    "prompt": args.prompt,
                    "method": args.method,
                    "mode": args.mode,
                }
            else:
                record = {
                    "id": index,
                    "target": target,
                    "obfuscated": expression,
                    "provider": tag,
                    "prompt": args.prompt,
                    "method": "whitebox",
                    "mode": "whitebox",
                    "mode": args.mode,
                }
            seconds = 0
            try:
                n = nvars(target)
                function = compile_expr(target, n, args.bits)
                if args.mode == "blackbox":
                    pairs = [
                        (row, function(to_env(row, args.bits)))
                        for row in train_inputs(
                            n,
                            args.bits,
                            total=args.train,
                            seed=target_seed(target, "train"),
                        )
                    ]
                    demo_functions = select_demo_functions(
                        demo_functions, n, args.shots, target,
                    )
                    demos = demo_examples(demo_functions, n, args.bits)
                    record["demo_functions"] = demo_functions

                    started = time.time()
                    try:
                        if args.method == "single":
                            candidate, rounds, history, reason = blackbox_methods.run_single(
                                ask,
                                n,
                                args.bits,
                                pairs,
                                prompt_builder=prompt_builder,
                                call_and_parse=call_llm,
                                system=system,
                                output_mode=args.output,
                                demo_pairs=demos,
                            )
                        else:
                            candidate, rounds, history, reason = blackbox_methods.run_agent(
                                ask,
                                n,
                                args.bits,
                                pairs,
                                prompt_builder=prompt_builder,
                                call_and_parse=call_llm,
                                max_rounds=args.rounds,
                                system=system,
                                output_mode=args.output,
                                demo_pairs=demos,
                            )
                    finally:
                        seconds = time.time() - started
                else:
                    compile_expr(expression, n, args.bits)
                    started = time.time()
                    try:
                        if args.mode == "greybox":
                            samples = [
                                to_env(row, args.bits)
                                for row in train_inputs(
                                    n, args.bits, total=args.train,
                                    seed=target_seed(target, "train"),
                                )
                            ]
                            candidate, rounds, history, reason = greybox_methods.run_greybox(
                                ask, expression, n, args.bits, samples,
                                max_calls=args.max_calls, system=system,
                            )
                        else:
                            candidate, rounds, history, reason = whitebox_methods.run_single(
                                ask, expression, n, args.bits,
                                call_and_parse=call_llm, output_mode=args.output,
                                system=system, prompt_style=args.prompt,
                            )
                    finally:
                        seconds = time.time() - started
                test_rows = test_inputs(
                    n, args.bits, seed=target_seed(target, "test"),
                )
                result = evaluate(
                    candidate, target, n, args.bits, test_rows, reason=reason,
                )
                record.update(
                    result,
                    cand=candidate,
                    rounds=rounds,
                    history=history,
                    reason=reason,
                    seconds=seconds,
                )
            except Exception as error:
                record.update(
                    valid=False,
                    success=False,
                    proven=False,
                    correct=0,
                    total=0,
                    ratio=None,
                    proof=None,
                    cand="",
                    rounds=0,
                    history=[],
                    reason="exception",
                    error=f"{type(error).__name__}: {error}",
                    seconds=seconds,
                )

            write_record(handle, record)
            records.append(record)
            print(f"[{index}] valide={record.get('valid')} succès={record.get('success')} "
                  f"prouvé={record.get('proven')} "
                  f"score={record.get('correct')}/{record.get('total')} "
                  f"tours={record.get('rounds')} raison={record.get('reason')} "
                  f"-> {record.get('cand')}")

    summary(records, output_path)
