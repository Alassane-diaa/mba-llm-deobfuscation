import argparse

from experiments.common import parse_vars, run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "file",
        nargs="?",
        help="fichier d'expressions, une par ligne",
    )
    parser.add_argument("--target", help="fichier des cibles, requis en mode whitebox")
    parser.add_argument("--mode", choices=["blackbox", "whitebox", "greybox"], default="blackbox")    
    parser.add_argument("--provider", default="gemini",
                        help="gemini | groq | openrouter | ollama | custom")
    parser.add_argument("--model", default=None, help="nom du modèle (sauf gemini : voir .env)")
    parser.add_argument("--method", default="single", choices=["single", "agent"])
    parser.add_argument("--rounds", type=int, default=3, help="tours max pour agent")
    parser.add_argument("--train", type=int, default=100, help="exemples visibles par le LLM")
    parser.add_argument("--bits", type=int, default=32)
    parser.add_argument("--vars", type=parse_vars, default=parse_vars("2,3,4,5,6"),
                        help="liste de nombres exacts de variables séparés par des virgules (1 à 6)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", choices=["plain", "json"], default="plain")
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--max-calls", type=int, default=50,
                        help="appels LLM maximum par expression (grey box)")
    parser.add_argument("--prompt", choices=["direct", "cot"], default="direct",
                    help="direct : réponse seule ; cot : raisonnement puis RESULT:")
    args = parser.parse_args(argv)

    if args.mode in ("whitebox", "greybox") and not args.target:
        parser.error(f"--target est obligatoire avec --mode {args.mode}")
    if not args.file:
        parser.error("un fichier d'expressions est requis")
    if args.shots < 0:
        parser.error("--shots doit être positif ou nul")
    if args.mode == "greybox":
        if args.prompt != "direct":
            parser.error("--mode greybox n'utilise que --prompt direct")
        if args.output != "plain":
            parser.error("--mode greybox n'utilise que --output plain")
    if args.prompt == "cot" and args.mode != "whitebox":
        parser.error("--prompt cot n'est disponible qu'en boîte blanche")
    if args.prompt == "cot" and args.output != "plain":
        parser.error("--prompt cot n'accepte que --output plain")

    try:
        run_experiment(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
