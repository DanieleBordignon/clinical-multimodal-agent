"""
Logica della valutazione neurocognitiva, condivisa da app_gui.py (nodo evaluator del grafo LangGraph)
e da run_evaluations.py (valutazioni da terminale).

Contiene l'assegnazione dei segmenti di Whisper alle scene, la costruzione del prompt, la divisione in pacchetti,
la chiamata all'LLM con tentativi ripetuti e la ricomposizione dei pacchetti.
Non usa Streamlit: l'interfaccia riceve l'avanzamento tramite la funzione on_event.
"""
import os
import re
import time

from langchain_openai import ChatOpenAI

PROVIDER_REMOTE = "Server Remoto (API OpenAI)"
PROVIDER_OLLAMA = "Ollama (Locale)"
# Unsloth Studio su un server remoto: modelli GGUF caricati a mano dall'interfaccia web.
# API compatibile OpenAI; indirizzo e chiave in UNSLOTH_BASE_URL e UNSLOTH_API_KEY nel file .env
PROVIDER_UNSLOTH = "Unsloth Studio (Remoto)"
UNSLOTH_DEFAULT_BASE_URL = "https://your-unsloth-endpoint/v1"
# Livelli accettati dai template di chat dei modelli GGUF (es. Inkling 2 Mini); passati con chat_template_kwargs
UNSLOTH_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Livelli di ragionamento realmente distinti sul server remoto usato:
# "high" e "xhigh" vengono ridotti a "medium"
REASONING_EFFORTS = ("none", "low", "medium")

# Pacchetti da un solo stimolo, come nella plancia NeuroReflectOR: con pacchetti da 5 il modello
# tende ad assegnare le parole agli stimoli consecutivi "in sequenza" quando una frase ne copre più di uno
CHUNK_MAX_ITEMS = 1
CHUNK_MAX_TOKENS = 1500
MAX_RETRIES = 2

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")

# ==========================================
# MODELLI
# ==========================================
def is_reasoning_model(model_name: str) -> bool:
    """Verifica se il modello supporta nativamente il parametro reasoning_effort."""
    if not model_name:
        return False
    m = model_name.lower().strip()
    return "qwen3.8" in m or "qwq" in m or "deepseek-r1" in m

def get_llm(provider: str, model_name: str, temperature: float = 0.7, reasoning_effort: str = None,
            top_p: float = None, top_k: int = None, min_p: float = None, enable_thinking: bool = None) -> ChatOpenAI:
    """
    top_p, top_k e min_p (solo Unsloth Studio) sostituiscono i valori di campionamento del server;
    se non indicati vale il default del server. top_k 0 e min_p 0 spengono quei filtri in llama-server.
    """
    if provider == PROVIDER_OLLAMA:
        return ChatOpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model=model_name,
            temperature=temperature,
            timeout=60
        )
    if provider == PROVIDER_UNSLOTH:
        # llama-server legge il ragionamento dai parametri del template di chat, non dal campo reasoning_effort
        # dell'API OpenAI. I template usano nomi diversi: reasoning_effort a livelli (es. Inkling 2 Mini),
        # reasoning_strength a livelli (es. Muse Glimmer, "Reasoning strength: X." nel prompt) oppure enable_thinking
        # acceso/spento (es. Nanbeige 4.3). Si mandano tutti: ogni template legge il suo e ignora gli altri
        extra = {}
        kwargs = {}
        if reasoning_effort:
            kwargs = {"reasoning_effort": reasoning_effort,
                      "reasoning_strength": reasoning_effort,
                      "enable_thinking": reasoning_effort != "none"}
        # enable_thinking esplicito (modelli solo acceso/spento, es. Nemotron Bolt): prevale su quello dedotto dal livello
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        if kwargs:
            extra["chat_template_kwargs"] = kwargs
        # top_k e min_p non sono campi dell'API OpenAI: llama-server li legge dal corpo della richiesta
        if top_k is not None:
            extra["top_k"] = top_k
        if min_p is not None:
            extra["min_p"] = min_p
        return ChatOpenAI(
            base_url=os.environ.get("UNSLOTH_BASE_URL", UNSLOTH_DEFAULT_BASE_URL),
            api_key=os.environ.get("UNSLOTH_API_KEY"),
            model=model_name,
            temperature=temperature,
            top_p=top_p,
            timeout=200,
            extra_body=extra or None,
        )
    kwargs = {
        "model": model_name,
        "temperature": temperature,
        "timeout": 200
    }
    if reasoning_effort and is_reasoning_model(model_name):
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatOpenAI(**kwargs)

def format_temperature(temperature) -> str:
    """0 -> "0", 0.70 -> "0.7", 1.0 -> "1": la forma corta usata nei nomi dei report."""
    return f"{float(temperature):g}"

def run_key(model: str, reasoning_effort: str = None, temperature=None, repetition: int = None) -> str:
    """
    Nome con cui viene salvato un report: modello e configurazione tra parentesi.
    Esempi: "qwen3.8-27b (none, t0)", "qwen3.8-27b (medium, t1, r2)", "llama-3.3-70b (t0.7, r1)".
    """
    parts = []
    if reasoning_effort:
        parts.append(reasoning_effort)
    if temperature is not None:
        parts.append(f"t{format_temperature(temperature)}")
    if repetition is not None:
        parts.append(f"r{repetition}")
    return f"{model} ({', '.join(parts)})" if parts else model

# ==========================================
# PROMPT E ASSEGNAZIONE SEGMENTI-SCENE
# ==========================================
def format_timeline_timestamp(ts):
    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
        return f"[{int(ts[0] // 60):02d}:{int(ts[0] % 60):02d} -> {int(ts[1] // 60):02d}:{int(ts[1] % 60):02d}]"
    else:
        return f"[{int(ts // 60):02d}:{int(ts % 60):02d}]"

def load_prompt(filename: str) -> str:
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Errore caricamento prompt {filename}: {e}"

def assign_segments_to_scenes(vision_timeline: list, segments: list) -> list:
    """
    Assegna deterministicamente a ogni scena di vision_timeline [T_start, T_end]
    i segmenti di Whisper che si sovrappongono alla finestra [T_start - 0.2s, T_end + 1.0s].
    Una scena può ricevere zero o più segmenti, e lo stesso segmento può finire in due scene.
    """
    paired_items = []

    def fmt_time(t):
        h, m, s = int(t // 3600), int((t % 3600) // 60), int(t % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

    for idx, item in enumerate(vision_timeline):
        ts = item.get("timestamp", [0, 0])
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            t_start, t_end = float(ts[0]), float(ts[1])
        else:
            t_start = float(ts)
            t_end = t_start + 2.0

        desc = item.get("description", "").strip()

        # Finestra della scena in cui cercare i segmenti: 0.2s prima dell'inizio, 1.0s dopo la fine
        w_start = max(0.0, t_start - 0.2)
        w_end = t_end + 1.0

        matching_segs = []
        if segments:
            for s in segments:
                s_start = float(s.get("start", 0))
                s_end = float(s.get("end", 0))
                if max(s_start, w_start) < min(s_end, w_end):
                    s_text = s.get("text", "").strip()
                    if s_text:
                        matching_segs.append(f"[{fmt_time(s_start)} -> {fmt_time(s_end)}] \"{s_text}\"")

        if matching_segs:
            speech_text = " ".join(matching_segs)
        else:
            speech_text = "[Nessuna risposta vocale - Silenzio]"

        paired_items.append({
            "item_number": idx + 1,
            "t_start": t_start,
            "t_end": t_end,
            "formatted_time": format_timeline_timestamp(ts),
            "description": desc,
            "speech": speech_text
        })

    return paired_items

def format_paired_items_text(paired_items: list) -> str:
    lines = []
    for p in paired_items:
        lines.append(
            f"STIMOLO #{p['item_number']} {p['formatted_time']}\n"
            f"- Oggetto Mostrato (VLM): {p['description']}\n"
            f"- Parlato Trascritto: {p['speech']}\n"
        )
    return "\n".join(lines)

def get_full_evaluation_prompt(vision_timeline: list, segments: list) -> str:
    """
    Genera il prompt completo di valutazione già popolato con stimoli e trascrizioni,
    pronto per essere copiato in chat web (Gemini, ChatGPT, Claude) o scaricato.
    """
    if not vision_timeline:
        return ""
    prompt_template = load_prompt("evaluator_prompt.txt")
    paired_items = assign_segments_to_scenes(vision_timeline, segments)
    paired_text = format_paired_items_text(paired_items)
    return prompt_template.format(paired_items=paired_text)

# ==========================================
# PACCHETTI (MAP) E RICOMPOSIZIONE (REDUCE)
# ==========================================
def estimate_tokens(llm, text: str) -> int:
    """Token di un testo secondo il tokenizer del client; stima grezza (parole x 4/3) se non disponibile."""
    try:
        return llm.get_num_tokens(text)
    except Exception:
        return len(text.split()) * 4 // 3

def partition_stimuli_by_token_budget(paired_items: list, chunk_prompt_template: str, local_llm, max_tokens: int = CHUNK_MAX_TOKENS, max_items: int = CHUNK_MAX_ITEMS) -> list:
    """
    Raggruppa gli stimoli in pacchetti dinamici basandosi su un budget massimo di token.
    Garantisce che nessun pacchetto ecceda la soglia critica del server, isolando automaticamente
    schermate prolungate con dialoghi lunghi o allucinazioni acustiche.
    """
    chunks = []
    current_chunk = []

    for item in paired_items:
        candidate_chunk = current_chunk + [item]
        candidate_text = format_paired_items_text(candidate_chunk)
        candidate_prompt = chunk_prompt_template.format(paired_items=candidate_text)
        tok_count = estimate_tokens(local_llm, candidate_prompt)

        if current_chunk and (tok_count > max_tokens or len(candidate_chunk) > max_items):
            chunks.append(current_chunk)
            current_chunk = [item]
        else:
            current_chunk = candidate_chunk

    if current_chunk:
        chunks.append(current_chunk)

    return chunks

def deterministic_reduce(reports: list, chunks: list) -> str:
    """
    Fase REDUCE deterministica in puro Python.
    Estrae le righe tabulari Markdown da ciascun pacchetto MAP ed assembla
    un'unica tabella consolidata.
    Gli stimoli senza verdetto (timeout, righe omesse, risposta non tabellare) NON vengono inventati:
    sono elencati fuori dalla tabella, così tutti i parser a valle li trattano come mancanti.
    Di ogni pacchetto si tengono solo le righe dei suoi stimoli: righe con il numero di un altro stimolo
    (il modello a volte valuta anche la risposta allo stimolo successivo) vengono scartate.
    """
    table_header = (
        "| Stimolo # | Timestamp | Oggetto Mostrato (VLM) | Risposta del Paziente | Verdetto (Corretto/Errato) |\n"
        "|:---:|:---:|:---|:---|:---:|"
    )

    table_rows = []
    missing_blocks = []

    for idx, (rep, chunk) in enumerate(zip(reports, chunks)):
        expected_nums = [p["item_number"] for p in chunk]
        returned_nums = set()
        lines = (rep or "").strip().split("\n")
        chunk_rows = []
        other_lines = []

        for line in lines:
            line_str = line.strip()
            if line_str.startswith("|") and line_str.endswith("|"):
                # Ignora righe separatore (|---|) o intestazioni ripetute
                clean_core = line_str.replace("-", "").replace(":", "").replace("|", "").strip()
                if not clean_core:
                    continue
                if "stimolo" in line_str.lower() and "verdetto" in line_str.lower():
                    continue

                # Normalizza la riga Markdown garantendo l'indice numerico puro (senza #)
                parts = [p.strip() for p in line_str.split("|")[1:-1]]
                if parts:
                    num_match = re.search(r'\d+', parts[0])
                    if num_match:
                        parts[0] = str(int(num_match.group(0)))
                        # Righe di stimoli che questo pacchetto non doveva valutare: scartate
                        if int(parts[0]) not in expected_nums:
                            continue
                        returned_nums.add(int(parts[0]))
                    norm_line = f"| {' | '.join(parts)} |"
                    chunk_rows.append(norm_line)
                else:
                    chunk_rows.append(line_str)
            elif line_str:
                other_lines.append(line_str)

        table_rows.extend(chunk_rows)

        missing_nums = [n for n in expected_nums if n not in returned_nums]
        if missing_nums:
            block = (
                f"**Pacchetto {idx+1}** (stimoli #{expected_nums[0]}-#{expected_nums[-1]}): "
                f"nessun verdetto per {', '.join(f'#{n}' for n in missing_nums)}"
            )
            if not chunk_rows:
                # Risposta non tabellare (o messaggio di errore/timeout): la conserviamo integralmente
                block += "\n" + ("\n".join(other_lines) if other_lines else "[Risposta vuota dall'LLM]")
            missing_blocks.append(block)

    output_parts = []
    if table_rows:
        output_parts.append(table_header)
        output_parts.extend(table_rows)

    if missing_blocks:
        output_parts.append("\n\n### Stimoli Senza Verdetto\n" + "\n\n".join(missing_blocks))

    final_report = "\n".join(output_parts)
    return final_report

_TABLE_HEADER = (
    "| Stimolo # | Timestamp | Oggetto Mostrato (VLM) | Risposta del Paziente | Verdetto (Corretto/Errato) |\n"
    "|:---:|:---:|:---|:---|:---:|"
)

def _split_report(report: str):
    """Divide un report in righe della tabella [(numero stimolo, riga)] e blocchi di "Stimoli Senza Verdetto"
    [(numeri citati in "nessun verdetto per", testo del blocco)]."""
    table_part, _, missing_part = (report or "").partition("### Stimoli Senza Verdetto")
    rows = []
    for line in table_part.split("\n"):
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        first = line.split("|")[1].strip()
        if first.startswith("---") or "stimolo" in first.lower() or first == "#":
            continue
        num = re.search(r"\d+", first)
        if num:
            rows.append((int(num.group(0)), line))
    blocks = []
    for block in re.split(r"\n\s*\n(?=\*\*Pacchetto)", missing_part.strip()):
        if block.strip():
            listed = re.findall(r"nessun verdetto per ([^\n]*)", block)
            nums = {int(n) for part in listed for n in re.findall(r"#(\d+)", part)}
            blocks.append((nums, block.strip()))
    return rows, blocks

def merge_redo_report(old_report: str, redo_report: str, redone: set) -> str:
    """
    Inserisce in un report esistente il risultato di una nuova chiamata sui soli stimoli `redone`
    (quelli rimasti senza verdetto). Degli stimoli rifatti si tolgono righe e blocchi "senza verdetto" vecchi e si
    mettono quelli nuovi; tutti gli altri stimoli restano esattamente come erano. Righe in ordine di stimolo.
    """
    old_rows, old_blocks = _split_report(old_report)
    new_rows, new_blocks = _split_report(redo_report)
    rows = [r for r in old_rows if r[0] not in redone] + [r for r in new_rows if r[0] in redone]
    rows.sort(key=lambda r: r[0])     # ordinamento stabile: per lo stesso stimolo resta l'ordine delle righe
    blocks = [b for b in old_blocks if not (b[0] & redone)] + [b for b in new_blocks if b[0] & redone]
    blocks.sort(key=lambda b: min(b[0]) if b[0] else 0)
    parts = []
    if rows:
        parts.append(_TABLE_HEADER)
        parts.extend(line for _, line in rows)
    if blocks:
        parts.append("\n\n### Stimoli Senza Verdetto\n" + "\n\n".join(text for _, text in blocks))
    return "\n".join(parts)

# ==========================================
# CHIAMATE ALL'LLM
# ==========================================
_THINK_BLOCK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)

def strip_reasoning(text: str) -> str:
    """
    Toglie il ragionamento che alcuni server lasciano nel testo della risposta (llama-server di Unsloth Studio:
    "<think>...</think>" prima della tabella), così le bozze di tabella scritte ragionando non diventano righe del report.
    Un blocco <think> mai chiuso (risposta troncata) viene tolto tutto: resta una risposta vuota, non un verdetto.
    Se manca il tag di apertura (template che lo mettono nel prompt), si tiene solo ciò che segue l'ultimo </think>.
    """
    if not text:
        return ""
    if "</think>" in text.lower() and "<think>" not in text.lower():
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    return _THINK_BLOCK_RE.sub("", text).strip()

def _response_tokens(llm, response, prompt_tokens_estimate: int, content: str):
    """Token di input e output: quelli dichiarati dal server se presenti, altrimenti stimati."""
    p_tokens, c_tokens = prompt_tokens_estimate, 0
    usage = getattr(response, "usage_metadata", None) or getattr(response, "response_metadata", {}).get("token_usage", {})
    if usage:
        p_tokens = usage.get("input_tokens") or usage.get("prompt_tokens") or p_tokens
        c_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or 0
    if not c_tokens and content:
        c_tokens = estimate_tokens(llm, content)
    return p_tokens, c_tokens

def evaluate_in_chunks(paired_items: list, llm, max_items: int = CHUNK_MAX_ITEMS, max_tokens: int = CHUNK_MAX_TOKENS,
                       max_retries: int = MAX_RETRIES, retry_wait_s: float = 2, on_event=None) -> dict:
    """
    Valuta gli stimoli a pacchetti: una chiamata all'LLM per pacchetto, con tentativi ripetuti,
    poi ricompone i pacchetti in un'unica tabella (deterministic_reduce).

    on_event(nome, info) riceve l'avanzamento, per mostrarlo nell'interfaccia o a terminale:
    - "attempt_failed": info con chunk_idx, num_chunks, attempt, max_retries, duration_s, error, will_retry
    - "retry_start":    info con chunk_idx, num_chunks, attempt, max_retries
    - "chunk_done":     il dizionario del pacchetto (vedi sotto) con in più chunk_idx e num_chunks

    Restituisce: report (testo), chunks (statistiche per pacchetto), prompt_tokens, completion_tokens.
    """
    notify = on_event or (lambda name, info: None)
    chunk_prompt_template = load_prompt("evaluator_chunk_prompt.txt")
    chunks = partition_stimuli_by_token_budget(paired_items, chunk_prompt_template, llm, max_tokens=max_tokens, max_items=max_items)
    num_chunks = len(chunks)
    reports, chunk_stats = [], []

    for idx, chunk in enumerate(chunks):
        chunk_idx = idx + 1
        prompt = chunk_prompt_template.format(paired_items=format_paired_items_text(chunk))
        p_tokens = estimate_tokens(llm, prompt)
        c_tokens = 0
        chunk_res_text = ""
        error = None
        attempts_used = 1
        attempt_logs = []
        tok_per_sec = 0.0
        t_chunk_start = time.time()

        for attempt in range(max_retries):
            attempts_used = attempt + 1
            t_att_start = time.time()
            if attempt > 0:
                notify("retry_start", {"chunk_idx": chunk_idx, "num_chunks": num_chunks, "attempt": attempts_used, "max_retries": max_retries})
            try:
                response = llm.invoke(prompt)
                answer = strip_reasoning(response.content) if response else ""
                if answer:
                    chunk_res_text = answer
                    p_tokens, c_tokens = _response_tokens(llm, response, p_tokens, chunk_res_text)
                    att_dur = time.time() - t_att_start
                    tok_per_sec = (c_tokens / att_dur) if att_dur > 0 and c_tokens > 0 else 0.0
                    attempt_logs.append(f"T{attempts_used} completato in {att_dur:.1f}s ({tok_per_sec:.1f} tok/s)")
                    break
            except Exception as e:
                att_dur = time.time() - t_att_start
                attempt_logs.append(f"T{attempts_used} fallito ({att_dur:.1f}s)")
                will_retry = attempt < max_retries - 1
                notify("attempt_failed", {
                    "chunk_idx": chunk_idx, "num_chunks": num_chunks, "attempt": attempts_used,
                    "max_retries": max_retries, "duration_s": att_dur, "error": str(e), "will_retry": will_retry
                })
                if will_retry:
                    time.sleep(retry_wait_s)
                else:
                    error = str(e)
                    chunk_res_text = f"[Errore di rete/timeout pacchetto: {e}]"

        if not chunk_res_text:
            error = error or "risposta vuota"
            chunk_res_text = f"[Risposta vuota dall'LLM per il pacchetto stimoli #{chunk[0]['item_number']}-#{chunk[-1]['item_number']}]"

        reports.append(chunk_res_text)
        stats = {
            "items": [p["item_number"] for p in chunk],
            "attempts": attempts_used,
            "attempt_logs": attempt_logs,
            "duration_s": round(time.time() - t_chunk_start, 2),
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "tok_per_sec": round(tok_per_sec, 1),
            "error": error,
        }
        chunk_stats.append(stats)
        notify("chunk_done", {**stats, "chunk_idx": chunk_idx, "num_chunks": num_chunks, "max_retries": max_retries})

    return {
        "report": deterministic_reduce(reports, chunks),
        "chunks": chunk_stats,
        "prompt_tokens": sum(c["prompt_tokens"] for c in chunk_stats),
        "completion_tokens": sum(c["completion_tokens"] for c in chunk_stats),
    }

def evaluate_single_pass(paired_items: list, llm) -> dict:
    """Valuta tutti gli stimoli con un'unica chiamata (prompt evaluator_prompt.txt). Le eccezioni dell'LLM risalgono al chiamante."""
    prompt = load_prompt("evaluator_prompt.txt").format(paired_items=format_paired_items_text(paired_items))
    p_tokens = estimate_tokens(llm, prompt)
    t0 = time.time()
    response = llm.invoke(prompt)
    elapsed = time.time() - t0
    p_tokens, c_tokens = _response_tokens(llm, response, p_tokens, response.content)
    return {
        "report": strip_reasoning(response.content),
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "duration_s": elapsed,
    }
