"""
Valutazione neurocognitiva da terminale, senza interfaccia Streamlit.

Usa la trascrizione (segments) e la timeline visiva già salvate in experiments/<esperimento>/state.json:
non le ricalcola e non le modifica. Per ogni esperimento e ogni configurazione del file di configurazione
genera un report LLM con la stessa logica di app_gui.py (evaluation.py) e lo salva dove lo leggono
annotator.py, aggregate_report.py e track_experiments.py.

Ogni lancio, ogni report e ogni archiviazione vengono registrati in experiments/run_log.jsonl
(una riga JSON per evento, solo aggiunte); il comando status riassume cosa è stato fatto e quando.

Comandi:
  python run_evaluations.py run --config eval_configs.json [--experiments ESP ...] [--include-unannotated] [--dry-run] [--redo-missing | --redo-incomplete] [--force]
  python run_evaluations.py archive [--keep gemini] [--experiments ESP ...] [--drop-csv-columns] [--dry-run]
  python run_evaluations.py status [--experiments ESP ...] [--detail]
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from evaluation import (
    PROVIDER_REMOTE, PROVIDER_OLLAMA, PROVIDER_UNSLOTH, UNSLOTH_DEFAULT_BASE_URL, UNSLOTH_REASONING_EFFORTS, REASONING_EFFORTS, CHUNK_MAX_ITEMS, CHUNK_MAX_TOKENS, MAX_RETRIES,
    is_reasoning_model, get_llm, run_key, load_prompt, assign_segments_to_scenes, evaluate_in_chunks, merge_redo_report
)
from metrics import parse_llm_verdicts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")
DENOM_CSV = "annotazioni_denominazione.csv"
RUN_LOG = os.path.join(EXPERIMENTS_DIR, "run_log.jsonl")
PROGRESS_FILE = os.path.join(EXPERIMENTS_DIR, "run_progress.json")

# ==========================================
# REGISTRO DELLE RUN
# ==========================================
def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")

def log_event(event: str, **fields) -> None:
    """Aggiunge una riga al registro experiments/run_log.jsonl. Il registro non viene mai riscritto né accorciato."""
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now_iso(), "event": event, **fields}, ensure_ascii=False) + "\n")

def read_log() -> list:
    if not os.path.exists(RUN_LOG):
        return []
    with open(RUN_LOG, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def code_version() -> dict:
    """Commit git del codice e se ci sono modifiche non committate a codice o prompt (per la riproducibilità)."""
    def git(*cmd):
        out = subprocess.run(["git", *cmd], cwd=BASE_DIR, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else None
    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        # .claude/ contiene solo impostazioni dell'editor, non codice: non conta come modifica
        "uncommitted_changes": bool(git("status", "--porcelain", "--", "*.py", "prompts", "*.json", ":(exclude).claude")),
    }

# ==========================================
# FILE DEGLI ESPERIMENTI
# ==========================================
def experiment_dirs(names=None) -> list:
    """Cartelle degli esperimenti: tutte, o solo quelle indicate (errore se un nome non esiste)."""
    all_dirs = sorted(d for d in glob.glob(os.path.join(EXPERIMENTS_DIR, "*")) if os.path.isdir(d) and not os.path.basename(d).startswith("."))
    if not names:
        return all_dirs
    by_name = {os.path.basename(d): d for d in all_dirs}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        sys.exit(f"Esperimenti inesistenti: {', '.join(unknown)}")
    return [by_name[n] for n in names]

def load_state(exp_dir: str) -> dict:
    with open(os.path.join(exp_dir, "state.json"), "r", encoding="utf-8") as f:
        return json.load(f)

def write_json_atomic(path: str, data) -> None:
    """Scrive su un file temporaneo e poi lo sostituisce: un'interruzione non lascia mai un JSON a metà."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)

def report_paths(exp_dir: str, key: str):
    eval_dir = os.path.join(exp_dir, "evaluations")
    return os.path.join(eval_dir, f"{key}.txt"), os.path.join(eval_dir, f"{key}.meta.json")

# ==========================================
# CONFIGURAZIONE
# ==========================================
def load_config(path: str) -> dict:
    """Legge e valida il file di configurazione; si ferma con un messaggio chiaro al primo errore."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("provider", PROVIDER_REMOTE)
    cfg.setdefault("max_items_per_chunk", CHUNK_MAX_ITEMS)
    cfg.setdefault("max_tokens_per_chunk", CHUNK_MAX_TOKENS)
    cfg.setdefault("max_retries", MAX_RETRIES)
    providers = (PROVIDER_REMOTE, PROVIDER_OLLAMA, PROVIDER_UNSLOTH)
    if cfg["provider"] not in providers:
        sys.exit(f"provider non valido: {cfg['provider']!r} (ammessi: {', '.join(repr(p) for p in providers)})")
    if not cfg.get("runs"):
        sys.exit("Il file di configurazione non contiene nessuna run (lista 'runs').")

    for i, run in enumerate(cfg["runs"], start=1):
        where = f"run {i} ({run.get('model', '?')})"
        if not run.get("model"):
            sys.exit(f"{where}: manca 'model'.")
        effort = run.get("reasoning_effort")
        name = run.get("name", run["model"])
        if any(c in name for c in '/\\:*?"<>|'):
            sys.exit(f"{where}: il nome del report non può contenere / \\ : * ? \" < > |: aggiungi un campo 'name' (es. \"nanbeige-q8\").")
        if cfg["provider"] == PROVIDER_UNSLOTH:
            # Studio risponde con il modello caricato in quel momento (model "current"): il nome del report
            # deve dire quale modello e quale quantizzazione erano caricati
            if not run.get("name"):
                sys.exit(f"{where}: con Unsloth Studio indica 'name', il nome del modello caricato con la quantizzazione (es. \"nanbeige-q8\").")
            # Su Unsloth Studio il livello è facoltativo e va al template di chat: vale solo se il modello lo prevede
            if effort is not None and effort not in UNSLOTH_REASONING_EFFORTS:
                sys.exit(f"{where}: reasoning_effort {effort!r} non ammesso (ammessi: {', '.join(UNSLOTH_REASONING_EFFORTS)}).")
        elif is_reasoning_model(run["model"]):
            if effort is None:
                sys.exit(f"{where}: per un modello con ragionamento indica 'reasoning_effort' ({', '.join(REASONING_EFFORTS)}).")
            if effort not in REASONING_EFFORTS:
                hint = " Sul server 'high' e 'xhigh' vengono ridotti a 'medium': usa 'medium'." if effort in ("high", "xhigh") else ""
                sys.exit(f"{where}: reasoning_effort {effort!r} non ammesso (ammessi: {', '.join(REASONING_EFFORTS)}).{hint}")
        elif effort is not None:
            sys.exit(f"{where}: il modello non supporta reasoning_effort, togli il campo.")
        if "enable_thinking" in run:
            if cfg["provider"] != PROVIDER_UNSLOTH:
                sys.exit(f"{where}: 'enable_thinking' si può indicare solo con il provider {PROVIDER_UNSLOTH!r}.")
            if not isinstance(run["enable_thinking"], bool):
                sys.exit(f"{where}: 'enable_thinking' deve essere true o false.")
        for field in ("top_p", "top_k", "min_p"):
            if field in run:
                if cfg["provider"] != PROVIDER_UNSLOTH:
                    sys.exit(f"{where}: '{field}' si può indicare solo con il provider {PROVIDER_UNSLOTH!r}.")
                if not isinstance(run[field], (int, float)) or isinstance(run[field], bool) or run[field] < 0:
                    sys.exit(f"{where}: '{field}' deve essere un numero >= 0.")
        if not isinstance(run.get("temperature"), (int, float)):
            sys.exit(f"{where}: indica 'temperature' (numero, es. 0 o 0.7).")
        reps = run.setdefault("repetitions", 1)
        if not isinstance(reps, int) or reps < 1:
            sys.exit(f"{where}: 'repetitions' deve essere un intero >= 1.")
    return cfg

def planned_jobs(cfg: dict, exp_dirs: list, include_unannotated: bool = False) -> list:
    """
    Un job per ogni (esperimento, run, ripetizione). Servono trascrizione e timeline visiva; salvo
    include_unannotated, anche il ground truth di denominazione: senza, il report non entra in nessuna metrica
    (es. i test di conta, che hanno una timeline ma non sono test di denominazione).
    """
    jobs = []
    for exp_dir in exp_dirs:
        state = load_state(exp_dir)
        if not state.get("vision_timeline") or not state.get("segments"):
            continue
        if not include_unannotated and not os.path.exists(os.path.join(exp_dir, DENOM_CSV)):
            continue
        for run in cfg["runs"]:
            for rep in range(1, run["repetitions"] + 1):
                jobs.append({
                    "exp_dir": exp_dir,
                    "n_stimuli": len(state["vision_timeline"]),
                    "run": run,
                    "repetition": rep,
                    "key": run_key(run.get("name", run["model"]), run.get("reasoning_effort"), run["temperature"], rep),
                })
    return jobs

def job_status(job: dict) -> str:
    """'todo' se il report non esiste, 'done' se è completo, 'incomplete' se mancano verdetti."""
    txt_path, meta_path = report_paths(job["exp_dir"], job["key"])
    if not os.path.exists(txt_path):
        return "todo"
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("verdicts_recognized", 0) < meta.get("n_stimuli", 0):
            return "incomplete"
    return "done"

# ==========================================
# AVANZAMENTO E STIMA DEI TEMPI
# ==========================================
def fmt_duration(seconds) -> str:
    """Durata leggibile: '< 1 min', '12 min', '2 h 05 min', '1 g 3 h'."""
    if seconds is None:
        return "?"
    minutes = int(round(seconds / 60))
    if minutes < 1:
        return "< 1 min"
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours} h {minutes:02d} min"
    days, hours = divmod(hours, 24)
    return f"{days} g {hours} h"

def job_calls(job: dict, cfg: dict) -> int:
    """Chiamate all'LLM previste per un report (una per pacchetto); con --redo-missing solo gli stimoli da riprendere."""
    n = len(job["redo_nums"]) if job.get("redo_nums") else job["n_stimuli"]
    return -(-n // cfg["max_items_per_chunk"])

def missing_stimuli(job: dict) -> list:
    """Numeri degli stimoli del report esistente che non hanno un verdetto valido (con la regola attuale)."""
    txt_path, _ = report_paths(job["exp_dir"], job["key"])
    with open(txt_path, "r", encoding="utf-8") as f:
        verdicts = parse_llm_verdicts(f.read())
    return [n for n in range(1, job["n_stimuli"] + 1) if n not in verdicts]

def speed_group(run: dict) -> tuple:
    """Le velocità si stimano per modello e livello di ragionamento: la temperatura incide poco, il ragionamento molto."""
    return (run.get("name", run["model"]), run.get("reasoning_effort"))

def historical_seconds_per_call() -> dict:
    """{(modello, ragionamento): secondi medi per chiamata} dai .meta.json delle run precedenti."""
    totals = {}
    for meta_path in glob.glob(os.path.join(EXPERIMENTS_DIR, "*", "evaluations", "*.meta.json")):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        n_calls = len(meta.get("chunks", []))
        if n_calls:
            t = totals.setdefault((meta.get("model"), meta.get("reasoning_effort")), [0.0, 0])
            t[0] += meta.get("duration_s", 0)
            t[1] += n_calls
    return {group: secs / calls for group, (secs, calls) in totals.items()}

def estimate_seconds(jobs: list, cfg: dict, rates: dict):
    """Durata stimata di una lista di report e gruppi (modello, ragionamento) senza dati per stimarla."""
    total, unknown = 0.0, set()
    for j in jobs:
        rate = rates.get(speed_group(j["run"]))
        if rate is None:
            unknown.add(speed_group(j["run"]))
        else:
            total += rate * job_calls(j, cfg)
    return total, unknown

def process_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False

# Pacchetti falliti di fila oltre i quali si considera il server irraggiungibile e si ferma la run
MAX_CONSECUTIVE_FAILED_CHUNKS = 5
SERVER_HINT = "Controlla di poter raggiungere il server (rete o VPN), poi rilancia lo stesso comando."

class ServerUnreachable(Exception):
    pass

def check_server(cfg: dict) -> None:
    """Verifica, prima di partire, che il server dell'LLM risponda; altrimenti ferma tutto con un messaggio chiaro."""
    if cfg["provider"] == PROVIDER_OLLAMA:
        url, headers = "http://localhost:11434/api/tags", {}
        hint = "Avvia Ollama sul Mac (app Ollama o 'ollama serve') e rilancia."
    elif cfg["provider"] == PROVIDER_UNSLOTH:
        if not os.environ.get("UNSLOTH_API_KEY"):
            sys.exit("Manca UNSLOTH_API_KEY nel file .env (chiave creata in Unsloth Studio: Settings > API).")
        base = os.environ.get("UNSLOTH_BASE_URL", UNSLOTH_DEFAULT_BASE_URL)
        url, headers = base.rstrip("/") + "/models", {"Authorization": f"Bearer {os.environ['UNSLOTH_API_KEY']}"}
        hint = SERVER_HINT + " Controlla anche che su Unsloth Studio ci sia un modello caricato."
    else:
        base = os.environ.get("OPENAI_BASE_URL")
        if not base or not os.environ.get("OPENAI_API_KEY"):
            sys.exit("Mancano OPENAI_BASE_URL o OPENAI_API_KEY nel file .env.")
        url, headers = base.rstrip("/") + "/models", {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        hint = SERVER_HINT
    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except requests.RequestException as e:
        sys.exit(f"Server non raggiungibile ({url.split('/')[2]}): {type(e).__name__}.\n{hint}")
    if resp.status_code in (401, 403):
        key_var = "UNSLOTH_API_KEY" if cfg["provider"] == PROVIDER_UNSLOTH else "OPENAI_API_KEY"
        sys.exit(f"Il server risponde ma rifiuta la chiave (HTTP {resp.status_code}): controlla {key_var} nel file .env.")

class RunProgress:
    """
    Tiene il conto delle chiamate fatte, stima il tempo che manca e lo mostra nel terminale della run;
    a ogni pacchetto scrive experiments/run_progress.json, che il comando status legge da un altro terminale.
    Se troppi pacchetti di fila falliscono, interrompe la run (ServerUnreachable) invece di salvare report vuoti.
    """
    def __init__(self, batch_id: str, jobs: list, cfg: dict):
        self.batch_id, self.jobs, self.cfg = batch_id, jobs, cfg
        self.calls_total = sum(job_calls(j, cfg) for j in jobs)
        self.calls_done = 0
        self.consecutive_failed = 0
        self.started = time.time()
        self.started_iso = now_iso()
        self.history = historical_seconds_per_call()
        self.observed = {}          # (modello, ragionamento) -> [secondi, chiamate] in questo lancio
        self.job_idx = 0
        self.chunk_idx = 0
        self.line_open = False

    def rate(self, group):
        """Secondi per chiamata: misurati in questo lancio se ci sono abbastanza dati, altrimenti dalle run precedenti."""
        secs, calls = self.observed.get(group, (0.0, 0))
        if calls >= 3:
            return secs / calls
        if group in self.history:
            return self.history[group]
        all_secs = sum(s for s, _ in self.observed.values())
        all_calls = sum(c for _, c in self.observed.values())
        return all_secs / all_calls if all_calls else None

    def remaining_seconds(self):
        job = self.jobs[self.job_idx]
        current_left = job_calls(job, self.cfg) - self.chunk_idx
        parts = [(speed_group(job["run"]), current_left)] + [(speed_group(j["run"]), job_calls(j, self.cfg)) for j in self.jobs[self.job_idx + 1:]]
        total = 0.0
        for group, calls in parts:
            rate = self.rate(group)
            if rate is None:
                return None
            total += rate * calls
        return total

    def start_job(self, idx: int):
        self.job_idx, self.chunk_idx = idx, 0
        self.write()

    def on_event(self, event: str, info: dict):
        if event == "attempt_failed":
            self.close_line()
            retry = "riprovo" if info["will_retry"] else "rinuncio"
            print(f"    ! pacchetto {info['chunk_idx']}/{info['num_chunks']}: tentativo {info['attempt']} fallito dopo {info['duration_s']:.0f}s ({info['error']}), {retry}")
        elif event == "chunk_done":
            self.chunk_idx = info["chunk_idx"]
            self.calls_done += 1
            if info["error"]:
                self.consecutive_failed += 1
                if self.consecutive_failed >= MAX_CONSECUTIVE_FAILED_CHUNKS:
                    self.close_line()
                    raise ServerUnreachable(f"{self.consecutive_failed} pacchetti falliti di seguito (ultimo errore: {info['error']})")
            else:
                self.consecutive_failed = 0
                # Solo i pacchetti riusciti entrano nella velocità: un errore immediato abbasserebbe la stima
                obs = self.observed.setdefault(speed_group(self.jobs[self.job_idx]["run"]), [0.0, 0])
                obs[0] += info["duration_s"]
                obs[1] += 1
            remaining = self.remaining_seconds()
            pct = 100 * self.calls_done / self.calls_total if self.calls_total else 100
            print(f"\r    pacchetto {info['chunk_idx']}/{info['num_chunks']} · totale {pct:.0f}% ({self.calls_done}/{self.calls_total} chiamate)"
                  f" · trascorso {fmt_duration(time.time() - self.started)} · mancano {fmt_duration(remaining)}   ", end="", flush=True)
            self.line_open = True
            self.write(remaining)

    def close_line(self):
        if self.line_open:
            print()
            self.line_open = False

    def write(self, remaining=None, outcome=None):
        job = self.jobs[self.job_idx]
        if remaining is None and outcome is None:
            remaining = self.remaining_seconds()
        write_json_atomic(PROGRESS_FILE, {
            "batch_id": self.batch_id,
            "pid": os.getpid(),
            "started_at": self.started_iso,
            "updated_at": now_iso(),
            "outcome": outcome,                      # None finché la run è in corso
            "report_idx": self.job_idx + 1,
            "reports_total": len(self.jobs),
            "experiment": os.path.basename(job["exp_dir"]),
            "key": job["key"],
            "chunk": self.chunk_idx,
            "chunks": job_calls(job, self.cfg),
            "calls_done": self.calls_done,
            "calls_total": self.calls_total,
            "elapsed_s": round(time.time() - self.started),
            "remaining_s": None if remaining is None else round(remaining),
        })

    def finish(self, outcome: str):
        self.close_line()
        self.write(outcome=outcome)

# ==========================================
# COMANDO: run
# ==========================================
def execute_job(job: dict, cfg: dict, batch_id: str, version: dict, progress: RunProgress) -> dict:
    """Valuta un esperimento con una configurazione e salva report, metadati e state.json. Restituisce i metadati."""
    exp_dir, run, key = job["exp_dir"], job["run"], job["key"]
    exp_name = os.path.basename(exp_dir)
    state = load_state(exp_dir)
    paired_items = assign_segments_to_scenes(state["vision_timeline"], state["segments"])
    llm = get_llm(cfg["provider"], run["model"], temperature=run["temperature"], reasoning_effort=run.get("reasoning_effort"),
                  top_p=run.get("top_p"), top_k=run.get("top_k"), min_p=run.get("min_p"),
                  enable_thinking=run.get("enable_thinking"))

    started = datetime.datetime.now()
    t0 = time.time()
    result = evaluate_in_chunks(
        paired_items, llm,
        max_items=cfg["max_items_per_chunk"], max_tokens=cfg["max_tokens_per_chunk"],
        max_retries=cfg["max_retries"], on_event=progress.on_event
    )
    progress.close_line()

    expected = {p["item_number"] for p in paired_items}
    recognized = len(set(parse_llm_verdicts(result["report"])) & expected)
    prompt_template = load_prompt("evaluator_chunk_prompt.txt")
    meta = {
        "key": key,
        "experiment": exp_name,
        "model": run.get("name", run["model"]),
        "api_model": run["model"],
        "provider": cfg["provider"],
        "reasoning_effort": run.get("reasoning_effort"),
        "temperature": run["temperature"],
        "top_p": run.get("top_p"),
        "top_k": run.get("top_k"),
        "min_p": run.get("min_p"),
        "enable_thinking": run.get("enable_thinking"),
        "repetition": job["repetition"],
        "max_items_per_chunk": cfg["max_items_per_chunk"],
        "max_tokens_per_chunk": cfg["max_tokens_per_chunk"],
        "max_retries": cfg["max_retries"],
        "prompt_file": "prompts/evaluator_chunk_prompt.txt",
        "prompt_sha256": hashlib.sha256(prompt_template.encode("utf-8")).hexdigest(),
        "batch_id": batch_id,
        **version,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": now_iso(),
        "duration_s": round(time.time() - t0, 1),
        "n_stimuli": len(expected),
        "verdicts_recognized": recognized,
        "chunks_failed": sum(1 for c in result["chunks"] if c["error"]),
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "chunks": result["chunks"],
    }

    txt_path, meta_path = report_paths(exp_dir, key)
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(result["report"])
    write_json_atomic(meta_path, meta)
    # state.json riletto subito prima di scrivere: si aggiunge solo questo report, il resto resta com'era
    state = load_state(exp_dir)
    if not isinstance(state.get("evaluation_reports"), dict):
        state["evaluation_reports"] = {}
    state["evaluation_reports"][key] = result["report"]
    write_json_atomic(os.path.join(exp_dir, "state.json"), state)
    return meta

def execute_redo_missing(job: dict, cfg: dict, batch_id: str, version: dict, progress: RunProgress) -> dict:
    """
    Richiama l'LLM solo sugli stimoli del report rimasti senza verdetto e li inserisce nel report esistente;
    gli altri verdetti restano quelli della run originale. Ogni ripresa è registrata in meta["redo_missing"].
    Restituisce i metadati aggiornati.
    """
    exp_dir, run, key = job["exp_dir"], job["run"], job["key"]
    redone = set(job["redo_nums"])
    txt_path, meta_path = report_paths(exp_dir, key)
    with open(txt_path, "r", encoding="utf-8") as f:
        old_report = f.read()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    state = load_state(exp_dir)
    items = [p for p in assign_segments_to_scenes(state["vision_timeline"], state["segments"]) if p["item_number"] in redone]
    llm = get_llm(cfg["provider"], run["model"], temperature=run["temperature"], reasoning_effort=run.get("reasoning_effort"),
                  top_p=run.get("top_p"), top_k=run.get("top_k"), min_p=run.get("min_p"),
                  enable_thinking=run.get("enable_thinking"))
    t0 = time.time()
    result = evaluate_in_chunks(
        items, llm,
        max_items=cfg["max_items_per_chunk"], max_tokens=cfg["max_tokens_per_chunk"],
        max_retries=cfg["max_retries"], on_event=progress.on_event
    )
    progress.close_line()

    report = merge_redo_report(old_report, result["report"], redone)
    verdicts = parse_llm_verdicts(report)
    recognized = len(set(verdicts) & set(range(1, meta["n_stimuli"] + 1)))
    meta.setdefault("verdicts_recognized_at_run", meta["verdicts_recognized"])
    meta["verdicts_recognized"] = recognized
    meta.setdefault("redo_missing", []).append({
        "batch_id": batch_id,
        **version,
        "finished_at": now_iso(),
        "stimuli": sorted(redone),
        "recovered": sorted(n for n in redone if n in verdicts),
        "duration_s": round(time.time() - t0, 1),
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "chunks": result["chunks"],
    })
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report)
    write_json_atomic(meta_path, meta)
    state = load_state(exp_dir)
    if not isinstance(state.get("evaluation_reports"), dict):
        state["evaluation_reports"] = {}
    state["evaluation_reports"][key] = report
    write_json_atomic(os.path.join(exp_dir, "state.json"), state)
    return meta

def cmd_run(args) -> None:
    load_dotenv(os.path.join(BASE_DIR, ".env"))
    cfg = load_config(args.config)
    if args.redo_missing and (args.redo_incomplete or args.force):
        sys.exit("--redo-missing non si combina con --redo-incomplete o --force.")
    jobs = planned_jobs(cfg, experiment_dirs(args.experiments), include_unannotated=args.include_unannotated)
    if not jobs:
        sys.exit(f"Nessun esperimento con trascrizione, timeline visiva e {DENOM_CSV} tra quelli selezionati (vedi --include-unannotated).")

    for job in jobs:
        status = job_status(job)
        job["status"] = status
        job["selected"] = args.force or status == "todo" or (args.redo_incomplete and status == "incomplete")
        if args.redo_missing and status == "incomplete":
            job["redo_nums"] = missing_stimuli(job)
            job["selected"] = bool(job["redo_nums"])

    selected = [j for j in jobs if j["selected"]]
    by_status = {s: sum(1 for j in jobs if j["status"] == s) for s in ("todo", "incomplete", "done")}
    print(f"Configurazioni: {len(cfg['runs'])} | esperimenti: {len({j['exp_dir'] for j in jobs})} | report previsti: {len(jobs)}")
    print(f"  da fare: {by_status['todo']}, incompleti: {by_status['incomplete']}, già fatti: {by_status['done']}")
    n_todo = sum(len(j["redo_nums"]) if j.get("redo_nums") else j["n_stimuli"] for j in selected)
    print(f"  da eseguire ora: {len(selected)} report, {n_todo} stimoli "
          f"(pacchetti da {cfg['max_items_per_chunk']}: circa {sum(job_calls(j, cfg) for j in selected)} chiamate all'LLM)")
    if args.redo_missing:
        print("  --redo-missing: si riprendono solo gli stimoli senza verdetto dei report incompleti; gli altri verdetti restano")
    elif by_status["incomplete"] and not (args.redo_incomplete or args.force):
        print("  (i report incompleti non vengono rifatti: usa --redo-missing per riprendere solo gli stimoli senza verdetto)")
    if selected:
        estimate, unknown = estimate_seconds(selected, cfg, historical_seconds_per_call())
        print(f"  durata stimata: {'circa ' + fmt_duration(estimate) if estimate else '?'} (dai tempi delle run precedenti)")
        if unknown:
            groups = ", ".join(f"{m} ({e})" if e else m for m, e in sorted(unknown, key=str))
            print(f"  senza run precedenti, quindi esclusi dalla stima: {groups}. La stima si completa dopo i primi pacchetti.")

    if args.dry_run:
        for j in jobs:
            what = f"riprende stimoli {', '.join(f'#{n}' for n in j['redo_nums'])}" if j.get("redo_nums") else f"{j['n_stimuli']} stimoli"
            print(f"  [{'ESEGUE' if j['selected'] else 'salta '}] {os.path.basename(j['exp_dir'])}: {j['key']} ({j['status']}, {what})")
        return

    if not selected:
        return
    check_server(cfg)

    # Identificativo del lancio: data e ora, con un suffisso se nello stesso secondo è già partito un altro lancio
    batch_id = base_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    used_ids = {e.get("batch_id") for e in read_log()}
    n_same = 1
    while batch_id in used_ids:
        n_same += 1
        batch_id = f"{base_id}-{n_same}"
    version = code_version()
    log_event(
        "batch_start", batch_id=batch_id, command=" ".join(sys.argv[1:]), config_file=args.config, config=cfg, **version,
        planned=[{"experiment": os.path.basename(j["exp_dir"]), "key": j["key"]} for j in selected]
    )
    print(f"Lancio {batch_id} registrato in {os.path.relpath(RUN_LOG, BASE_DIR)}"
          + (" (attenzione: codice o prompt con modifiche non committate)" if version["uncommitted_changes"] else ""))

    print("Avanzamento da un altro terminale: .venv/bin/python run_evaluations.py status --watch")
    progress = RunProgress(batch_id, selected, cfg)
    done = incomplete = 0
    for n, job in enumerate(selected, start=1):
        exp_name = os.path.basename(job["exp_dir"])
        if job.get("redo_nums"):
            print(f"\n[{n}/{len(selected)}] {exp_name}: {job['key']} (riprende {', '.join(f'#{x}' for x in job['redo_nums'])})")
        else:
            print(f"\n[{n}/{len(selected)}] {exp_name}: {job['key']} ({job['n_stimuli']} stimoli)")
        progress.start_job(n - 1)
        try:
            if job.get("redo_nums"):
                meta = execute_redo_missing(job, cfg, batch_id, version, progress)
            else:
                meta = execute_job(job, cfg, batch_id, version, progress)
        except KeyboardInterrupt:
            progress.finish("interrotto")
            log_event("job_interrupted", batch_id=batch_id, experiment=exp_name, key=job["key"])
            log_event("batch_end", batch_id=batch_id, outcome="interrotto", completed=done, incomplete=incomplete)
            sys.exit("\nInterrotto: il report in corso non è stato salvato. Rilancia lo stesso comando per riprendere.")
        except ServerUnreachable as e:
            progress.finish("server non raggiungibile")
            log_event("job_aborted", batch_id=batch_id, experiment=exp_name, key=job["key"], error=str(e))
            log_event("batch_end", batch_id=batch_id, outcome="server non raggiungibile", completed=done, incomplete=incomplete)
            sys.exit(f"\nRun fermata: server non raggiungibile ({e}). Il report in corso non è stato salvato.\n{SERVER_HINT}")
        except Exception as e:
            progress.finish("errore")
            log_event("job_error", batch_id=batch_id, experiment=exp_name, key=job["key"], error=f"{type(e).__name__}: {e}")
            log_event("batch_end", batch_id=batch_id, outcome="errore", completed=done, incomplete=incomplete)
            raise
        complete = meta["verdicts_recognized"] == meta["n_stimuli"]
        done += complete
        incomplete += not complete
        flag = "" if complete else "  <-- INCOMPLETO"
        if job.get("redo_nums"):
            redo = meta["redo_missing"][-1]
            log_event(
                "job_redo_missing", batch_id=batch_id, experiment=exp_name, key=job["key"], outcome="completo" if complete else "incompleto",
                stimuli=redo["stimuli"], recovered=redo["recovered"], verdicts_recognized=meta["verdicts_recognized"],
                n_stimuli=meta["n_stimuli"], duration_s=redo["duration_s"]
            )
            print(f"    ripresi {len(redo['recovered'])}/{len(redo['stimuli'])} stimoli; verdetti riconosciuti "
                  f"{meta['verdicts_recognized']}/{meta['n_stimuli']}, {redo['duration_s']:.0f}s{flag}")
        else:
            log_event(
                "job_done", batch_id=batch_id, experiment=exp_name, key=job["key"], outcome="completo" if complete else "incompleto",
                verdicts_recognized=meta["verdicts_recognized"], n_stimuli=meta["n_stimuli"], duration_s=meta["duration_s"]
            )
            print(f"    verdetti riconosciuti {meta['verdicts_recognized']}/{meta['n_stimuli']}, "
                  f"pacchetti falliti {meta['chunks_failed']}, {meta['duration_s']:.0f}s{flag}")
    progress.finish("completato")
    log_event("batch_end", batch_id=batch_id, outcome="completato", completed=done, incomplete=incomplete)
    print(f"\nFatto in {fmt_duration(time.time() - progress.started)}: {done} report completi, {incomplete} incompleti.")

# ==========================================
# COMANDO: archive
# ==========================================
def cmd_archive(args) -> None:
    keep = [k.lower() for k in args.keep]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    total = 0
    archived = {}
    for exp_dir in experiment_dirs(args.experiments):
        exp_name = os.path.basename(exp_dir)
        state = load_state(exp_dir)
        reports = state.get("evaluation_reports") if isinstance(state.get("evaluation_reports"), dict) else {}
        eval_dir = os.path.join(exp_dir, "evaluations")
        file_keys = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(eval_dir, "*.txt"))]
        keys = sorted(set(reports) | set(file_keys))
        to_archive = [k for k in keys if not any(s in k.lower() for s in keep)]
        if not to_archive:
            continue
        total += len(to_archive)
        print(f"{exp_name}: archivio {', '.join(to_archive)}")
        if args.dry_run:
            continue
        archived[exp_name] = to_archive

        dest = os.path.join(exp_dir, "evaluations_archive", stamp)
        os.makedirs(dest, exist_ok=True)
        # Copie integrali prima di ogni modifica: tutto resta recuperabile da questa cartella
        shutil.copy2(os.path.join(exp_dir, "state.json"), os.path.join(dest, "state.json"))
        for key in to_archive:
            for path in report_paths(exp_dir, key):
                if os.path.exists(path):
                    shutil.move(path, os.path.join(dest, os.path.basename(path)))
            reports.pop(key, None)
        state["evaluation_reports"] = reports
        # Il campo singolo evaluation_report contiene l'ultimo report generato: si toglie se non è più tra quelli tenuti
        if state.get("evaluation_report") and state["evaluation_report"] not in reports.values():
            state.pop("evaluation_report")
        write_json_atomic(os.path.join(exp_dir, "state.json"), state)

        csv_path = os.path.join(exp_dir, DENOM_CSV)
        if args.drop_csv_columns and os.path.exists(csv_path):
            shutil.copy2(csv_path, os.path.join(dest, DENOM_CSV))
            df = pd.read_csv(csv_path)
            cols = [f"Verdetto {k}" for k in to_archive if f"Verdetto {k}" in df.columns]
            if cols:
                df.drop(columns=cols).to_csv(csv_path, index=False)
                print(f"    tolte dal CSV le colonne: {', '.join(cols)}")

    if total == 0:
        print("Nessun report da archiviare.")
    elif args.dry_run:
        print(f"\nProva senza modifiche: {total} report verrebbero archiviati.")
    else:
        log_event("archive", archive_id=stamp, keep=args.keep, drop_csv_columns=args.drop_csv_columns, archived=archived)
        print(f"\nArchiviati {total} report in experiments/<esperimento>/evaluations_archive/{stamp}/")

# ==========================================
# COMANDO: status
# ==========================================
def short_dt(iso: str) -> str:
    """'2026-11-10T18:26:08' -> '10/11 18:26'."""
    try:
        return datetime.datetime.fromisoformat(iso).strftime("%d/%m %H:%M")
    except (TypeError, ValueError):
        return "-"

def report_rows(exp_dirs: list) -> list:
    """Una riga per ogni report presente in evaluations/, con i dati del suo .meta.json se esiste."""
    rows = []
    for exp_dir in exp_dirs:
        for txt_path in sorted(glob.glob(os.path.join(exp_dir, "evaluations", "*.txt"))):
            key = os.path.basename(txt_path)[:-4]
            meta_path = report_paths(exp_dir, key)[1]
            row = {"experiment": os.path.basename(exp_dir), "key": key}
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                row.update({
                    "status": "completo" if meta.get("verdicts_recognized", 0) == meta.get("n_stimuli", 0) else "INCOMPLETO",
                    "verdicts": f"{meta.get('verdicts_recognized')}/{meta.get('n_stimuli')}",
                    "when": meta.get("started_at", ""),
                    "duration": f"{meta.get('duration_s', 0) / 60:.1f} min",
                })
            else:
                # Report importato da chat web o generato dall'app: nessun metadato, data del file come riferimento
                mtime = datetime.datetime.fromtimestamp(os.path.getmtime(txt_path))
                row.update({"status": "senza metadati", "verdicts": "-", "when": mtime.isoformat(timespec="seconds"), "duration": "-"})
            rows.append(row)
    return rows

def progress_block() -> list:
    """Righe del riquadro sulla run in corso (o sull'ultima run), da experiments/run_progress.json."""
    if not os.path.exists(PROGRESS_FILE):
        return ["NESSUNA RUN", "", "  Nessuna run avviata finora con questa versione dello script."]
    with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
        p = json.load(f)
    pct = 100 * p["calls_done"] / p["calls_total"] if p["calls_total"] else 100
    bar_len = 30
    filled = int(round(bar_len * pct / 100))
    bar = f"[{'█' * filled}{'░' * (bar_len - filled)}] {pct:3.0f}%   {p['calls_done']}/{p['calls_total']} chiamate"
    where = f"report {p['report_idx']}/{p['reports_total']}: {p['experiment']} · {p['key']} · pacchetto {p['chunk']}/{p['chunks']}"

    if p["outcome"]:
        labels = {"completato": "completata", "interrotto": "interrotta con Ctrl+C", "errore": "fermata da un errore"}
        lines = [f"ULTIMA RUN (lancio {p['batch_id']}): {labels.get(p['outcome'], p['outcome'])} il {short_dt(p['updated_at'])}", "", f"  {bar}"]
        if p["outcome"] != "completato":
            lines.append(f"  si è fermata a: {where}")
        lines.append(f"  durata: {fmt_duration(p['elapsed_s'])}")
        return lines

    alive = process_alive(p["pid"])
    updated = datetime.datetime.fromisoformat(p["updated_at"])
    since = (datetime.datetime.now() - updated).total_seconds()
    title = f"RUN IN CORSO (lancio {p['batch_id']}, avviato il {short_dt(p['started_at'])})"
    lines = [title if alive else f"RUN FERMA (lancio {p['batch_id']}, avviato il {short_dt(p['started_at'])})", "", f"  {bar}", f"  {where}"]
    if not alive:
        lines.append(f"  Il processo non è più attivo (terminale chiuso o Mac spento?). Ultimo avanzamento: {short_dt(p['updated_at'])}.")
        lines.append("  Rilancia lo stesso comando per riprendere: i report già finiti vengono saltati.")
        return lines
    elapsed = p["elapsed_s"] + since
    remaining = p["remaining_s"]
    if remaining is None:
        lines.append(f"  trascorso {fmt_duration(elapsed)} · tempo rimanente: stima disponibile dopo i primi pacchetti")
    else:
        remaining = max(0.0, remaining - since)
        end = datetime.datetime.now() + datetime.timedelta(seconds=remaining)
        lines.append(f"  trascorso {fmt_duration(elapsed)} · mancano circa {fmt_duration(remaining)} · fine prevista {end:%d/%m %H:%M}")
    lines.append(f"  ultimo aggiornamento {int(since)} s fa" + ("  (un pacchetto lento o un tentativo in timeout può durare fino a qualche minuto)" if since > 120 else ""))
    return lines

def cmd_status(args) -> None:
    if args.watch:
        # Solo il riquadro della run, ridisegnato ogni N secondi finché la run non finisce (Ctrl+C per uscire)
        try:
            while True:
                lines = progress_block()
                print("\033[2J\033[H" + "\n".join(lines) + f"\n\n(aggiornamento ogni {args.watch} s, Ctrl+C per uscire)", flush=True)
                if not lines[0].startswith("RUN IN CORSO"):
                    return
                time.sleep(args.watch)
        except KeyboardInterrupt:
            print()
            return

    print("\n".join(progress_block()) + "\n")
    width = min(shutil.get_terminal_size((100, 20)).columns, 100)

    def wrapped(label: str, names: list) -> str:
        return textwrap.fill(", ".join(names), width=width, initial_indent=f"    {label}", subsequent_indent=" " * (4 + len(label)))

    exp_dirs = [d for d in experiment_dirs(args.experiments) if args.experiments or os.path.exists(os.path.join(d, DENOM_CSV))]
    exp_names = [os.path.basename(d) for d in exp_dirs]
    rows = report_rows(exp_dirs)

    print(f"REPORT ({len(exp_names)} esperimenti{'' if args.experiments else ' con ground truth di denominazione'})\n")
    if not rows:
        print("  Nessun report.\n")
    for key in sorted({r["key"] for r in rows}):
        grp = [r for r in rows if r["key"] == key]
        done = [r["experiment"] for r in grp]
        missing = [e for e in exp_names if e not in done]
        incomplete = [r["experiment"] for r in grp if r["status"] == "INCOMPLETO"]
        dates = sorted(r["when"] for r in grp if r["when"])
        period = f"il {short_dt(dates[0])}" if short_dt(dates[0]) == short_dt(dates[-1]) else f"dal {short_dt(dates[0])} al {short_dt(dates[-1])}"
        no_meta = all(r["status"] == "senza metadati" for r in grp)
        print(f"  {key}")
        print(f"    {len(done)}/{len(exp_names)} esperimenti · eseguiti {period}"
              + (f" · {len(incomplete)} INCOMPLETI" if incomplete else "")
              + (" · senza metadati (importato o generato dall'app)" if no_meta else ""))
        if missing:
            # Si elenca il gruppo più corto: chi è stato fatto, oppure chi manca
            print(wrapped("fatti: ", done) if len(done) <= len(missing) else wrapped("mancano: ", missing))
        if incomplete:
            print(wrapped("incompleti: ", incomplete))
        if args.detail:
            for r in grp:
                print(f"      {r['experiment']:<20} {r['status']:<15} {r['verdicts']:>7}   {short_dt(r['when'])}   {r['duration']}")
        print()

    log = read_log()
    batches = {}
    for e in log:
        bid = e.get("batch_id")
        if e["event"] == "batch_start":
            batches[bid] = {"start": e, "end": None, "complete": 0, "incomplete": 0}
        elif bid in batches and e["event"] == "job_done":
            batches[bid]["complete" if e.get("outcome") == "completo" else "incomplete"] += 1
        elif bid in batches and e["event"] == "batch_end":
            batches[bid]["end"] = e
    outcome_labels = {"completato": "completato", "interrotto": "interrotto (Ctrl+C)", "errore": "fermato da un errore"}

    print("LANCI\n")
    if not batches:
        print("  Nessun lancio registrato.\n")
    for bid, b in batches.items():
        start, end = b["start"], b["end"]
        planned = start.get("planned", [])
        outcome = outcome_labels.get(end["outcome"], end["outcome"]) if end else "in corso, oppure terminale chiuso a metà"
        print(f"  {bid}   {outcome}")
        print(f"    {short_dt(start['time'])} → {short_dt(end['time']) if end else '...'} · "
              f"{b['complete']}/{len(planned)} report completi" + (f", {b['incomplete']} incompleti" if b["incomplete"] else ""))
        code = start.get("git_commit") or "-"
        print(f"    config {start.get('config_file', '-')} · codice {code}" + (" con modifiche non committate" if start.get("uncommitted_changes") else ""))
        print(wrapped("esperimenti: ", sorted({p["experiment"] for p in planned})))
        print()

    print("ARCHIVIAZIONI\n")
    archives = {}
    for exp_dir in experiment_dirs(args.experiments):
        for arc in glob.glob(os.path.join(exp_dir, "evaluations_archive", "*")):
            entry = archives.setdefault(os.path.basename(arc), {"report": 0, "esperimenti": 0})
            entry["report"] += len(glob.glob(os.path.join(arc, "*.txt")))
            entry["esperimenti"] += 1
    if not archives:
        print("  Nessuna archiviazione.")
    for stamp, a in sorted(archives.items()):
        # Il nome inizia con data e ora (AAAAMMGG-HHMMSS), eventualmente seguite da "_descrizione"
        try:
            when = datetime.datetime.strptime(stamp[:15], "%Y%m%d-%H%M%S").strftime("%d/%m %H:%M")
        except ValueError:
            when = "data ignota "
        print(f"  {when}   {a['report']} report da {a['esperimenti']} esperimenti   (cartella evaluations_archive/{stamp})")

# ==========================================
# INGRESSO
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Valutazione neurocognitiva multi-LLM da terminale.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="esegue le valutazioni elencate nel file di configurazione")
    p_run.add_argument("--config", required=True, help="file JSON con le configurazioni (vedi eval_configs.example.json)")
    p_run.add_argument("--experiments", nargs="+", help=f"solo questi esperimenti (default: tutti quelli con timeline visiva e {DENOM_CSV})")
    p_run.add_argument("--include-unannotated", action="store_true", help=f"valuta anche gli esperimenti senza {DENOM_CSV} (senza ground truth non entrano nelle metriche)")
    p_run.add_argument("--dry-run", action="store_true", help="mostra cosa verrebbe eseguito, senza chiamare l'LLM")
    p_run.add_argument("--redo-incomplete", action="store_true", help="rifà da capo i report con verdetti mancanti")
    p_run.add_argument("--redo-missing", action="store_true", help="nei report incompleti richiama l'LLM solo sugli stimoli senza verdetto")
    p_run.add_argument("--force", action="store_true", help="rifà tutti i report, anche quelli già completi")
    p_run.set_defaults(func=cmd_run)

    p_arc = sub.add_parser("archive", help="sposta i report LLM in evaluations_archive/, tranne quelli da tenere")
    p_arc.add_argument("--keep", nargs="+", default=["gemini"], help="tiene i report il cui nome contiene una di queste parole (default: gemini)")
    p_arc.add_argument("--experiments", nargs="+", help="solo questi esperimenti (default: tutti)")
    p_arc.add_argument("--drop-csv-columns", action="store_true", help=f"toglie da {DENOM_CSV} le colonne 'Verdetto <modello>' dei report archiviati (dopo averne fatto una copia)")
    p_arc.add_argument("--dry-run", action="store_true", help="mostra cosa verrebbe archiviato, senza modificare nulla")
    p_arc.set_defaults(func=cmd_archive)

    p_st = sub.add_parser("status", help="riassume quali report esistono, quando sono stati fatti, i lanci e le archiviazioni")
    p_st.add_argument("--experiments", nargs="+", help=f"solo questi esperimenti (default: tutti quelli con {DENOM_CSV})")
    p_st.add_argument("--detail", action="store_true", help="mostra anche una riga per ogni report di ogni esperimento")
    p_st.add_argument("--watch", type=int, nargs="?", const=5, metavar="SECONDI",
                      help="mostra solo la run in corso e la aggiorna ogni SECONDI (default 5) finché non finisce")
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
