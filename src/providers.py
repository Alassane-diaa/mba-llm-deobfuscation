import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "512"))

# nom : (URL de base, variable de clé, clé fixe)
PRESETS = {
    "groq":       ("https://api.groq.com/openai/v1", "GROQ_API_KEY", None),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None),
    "ollama":     ("http://localhost:11434/v1", None, "ollama"),
    "custom":     (None, "LLM_API_KEY", None),  # URL dans LLM_BASE_URL
}


def _gemini(model, output_mode="plain", max_output_tokens=None, shots=0):
    if model:
        raise SystemExit("Pour gemini, le modèle se règle dans .env (GEMINI_MODEL).")
    from src import llm  # module existant, non modifié
    tag = f"gemini|{llm.MODEL}|{llm.THINKING}|output={output_mode}"
    tag += f"|shots={shots}"
    if output_mode == "json":
        tag += f"|max{max_output_tokens}"

    def ask(prompt, system=None, retries=5):
        return llm.ask(prompt, system=system, retries=retries,
                       max_tokens=max_output_tokens if output_mode == "json" else None)

    return ask, tag


def _openai_compat(name, model, output_mode="plain", max_output_tokens=None,
                   shots=0):
    from openai import OpenAI, APIStatusError

    base, key_env, fixed_key = PRESETS[name]
    base = base or os.getenv("LLM_BASE_URL")
    api_key = fixed_key or os.getenv(key_env)
    model = model or os.getenv("LLM_MODEL")
    if not (base and api_key and model):
        raise SystemExit(f"Config incomplète pour {name} : URL, clé ou modèle manquant.")

    client = OpenAI(base_url=base, api_key=api_key, timeout=1800)
    effective_max_tokens = max_output_tokens if output_mode == "json" else MAX_OUTPUT_TOKENS
    tag = f"{name}|{base}|{model}|max{effective_max_tokens}|output={output_mode}"
    tag += f"|shots={shots}"

    def ask(prompt, system=None, retries=5):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})

        for attempt in range(retries):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                    max_tokens=effective_max_tokens,
                )
                return resp.choices[0].message.content or ""
            except APIStatusError as e:
                if e.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    wait = 30 * (attempt + 1)
                    print(f"[llm] erreur {e.status_code}, nouvel essai dans {wait}s",
                          file=sys.stderr)
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError("Trop d'erreurs du fournisseur, arrêt.")

    return ask, tag


def get_provider(name, model=None, output_mode="plain", max_output_tokens=None,
                 shots=0):
    """Retourne (ask, tag). Le tag identifie fournisseur, URL, modèle et limite de sortie."""
    if name == "gemini":
        return _gemini(model, output_mode=output_mode, max_output_tokens=max_output_tokens,
                       shots=shots)
    if name in PRESETS:
        return _openai_compat(name, model, output_mode=output_mode,
                              max_output_tokens=max_output_tokens, shots=shots)
    raise SystemExit(f"Fournisseur inconnu : {name}. Choix : gemini, {', '.join(PRESETS)}")