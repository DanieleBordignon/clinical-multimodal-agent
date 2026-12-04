"""
Regole di calcolo condivise da annotator.py e aggregate_report.py.

Tutto ciò che produce i numeri della tesi vive qui, in un solo posto:
riconoscimento dei verdetti LLM, WER/CER, idoneità degli stimoli al benchmark,
politica sui verdetti mancanti e matrice di confusione.
Così i due strumenti calcolano per costruzione gli stessi valori.
"""
import re
import statistics

import pandas as pd

POLICY_INTERSECTION = "Intersezione (stesso N per tutti i modelli)"
POLICY_WORST_CASE = "Caso peggiore (mancante = errore del modello)"

# Regimi sperimentali: ogni filtro riceve un campione (stimolo + modello) e dice se appartiene al regime
CONDITION_FILTERS = {
    "Ideal case": lambda s: s["is_ideal"],
    "Real world (1+2)": lambda s: True,
    "Audio quality 1": lambda s: s["audio_quality"] == 1,
    "Audio quality 2": lambda s: s["audio_quality"] == 2,
}

# ==========================================
# LETTURA SICURA DELLE CELLE CSV
# ==========================================
def flag(value) -> bool:
    """Interpreta una cella CSV come casella di spunta. Celle vuote (NaN) valgono False, non True."""
    return value is True or str(value).strip().lower() in ("true", "1", "1.0")

def cell_text(value) -> str:
    """Testo di una cella CSV; le celle vuote (NaN, lette da pandas come 'nan') diventano stringa vuota."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text

# ==========================================
# RICONOSCIMENTO DEI VERDETTI LLM
# ==========================================
_VERDICT_RE = re.compile(r"\b(non\s+corretto|scorretto|incorretto|errato|corretto)\b", re.IGNORECASE)

def normalize_verdict(text):
    """
    Riduce il testo di una cella a "Corretto", "Errato" oppure None (nessun verdetto riconoscibile).
    Decide la PRIMA parola-verdetto che compare nella cella:
    "Corretto – il paziente non esita" resta Corretto; "Non corretto" e "Scorretto" diventano Errato.
    """
    match = _VERDICT_RE.search(cell_text(text))
    if not match:
        return None
    return "Corretto" if match.group(1).lower() == "corretto" else "Errato"

def parse_llm_verdicts(evaluation_report: str) -> dict:
    """
    Estrae {numero stimolo: "Corretto"/"Errato"} dalla tabella Markdown di un report LLM.
    Per ogni riga della tabella legge il numero nella prima cella e cerca il verdetto
    partendo dall'ultima cella. Le righe senza verdetto riconoscibile non compaiono (= verdetto mancante).

    Più righe per lo stesso stimolo (es. una riga per ogni frase del paziente): vale la PRIMA riga con un verdetto
    riconoscibile; se è sbagliata resta un errore del modello. (Dal 21/11 al 26/11/2026 righe con verdetti diversi
    contavano come verdetto mancante.)
    Uno stimolo elencato in "Stimoli Senza Verdetto" ("nessun verdetto per #N") è mancante anche se ha una riga in
    tabella: la sua chiamata è fallita e quella riga viene dalla chiamata di un altro stimolo.
    """
    if not evaluation_report:
        return {}
    table_part, _, missing_part = evaluation_report.partition("### Stimoli Senza Verdetto")
    failed = {
        int(n)
        for listed in re.findall(r"nessun verdetto per ([^\n]*)", missing_part)
        for n in re.findall(r"#(\d+)", listed)
    }
    found = {}
    for line in table_part.strip().split("\n"):
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if not parts:
            continue
        first = parts[0]
        if first.startswith("---") or "stimolo" in first.lower() or first == "#":
            continue
        num_match = re.search(r"\d+", first)
        if not num_match:
            continue
        for cell in reversed(parts):
            verdict = normalize_verdict(cell)
            if verdict:
                found.setdefault(int(num_match.group(0)), verdict)
                break
    return {n: v for n, v in found.items() if n not in failed}

# ==========================================
# METRICHE ASR (WER / CER)
# ==========================================
def normalize_text_for_asr(text: str) -> str:
    """Normalizza il testo per il calcolo di WER e CER (minuscole, niente punteggiatura, spazi puliti)."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())

def levenshtein_distance(ref_tokens: list, hyp_tokens: list) -> int:
    """Calcola la distanza di Levenshtein (S + D + I) tra due sequenze di token."""
    n = len(ref_tokens)
    m = len(hyp_tokens)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]

def segment_vote(row):
    """Voto di qualità audio di un segmento (0, 1, 2) o None se non ancora votato. Supporta la vecchia scala 0-5."""
    if flag(row.get("Voto 2")):
        return 2
    if flag(row.get("Voto 1")):
        return 1
    if flag(row.get("Voto 0")):
        return 0
    if flag(row.get("Voto 5")) or flag(row.get("Voto 4")):
        return 2
    if flag(row.get("Voto 3")):
        return 1
    return None

def asr_reference_text(row):
    """Ground Truth usabile per WER/CER: solo segmenti votati 1 o 2 con testo di riferimento non vuoto."""
    if segment_vote(row) not in (1, 2):
        return None
    return cell_text(row.get("Ground Truth")) or None

def asr_pairs(df_audio) -> list:
    """Coppie (riferimento, ipotesi Whisper) dei segmenti che entrano nel calcolo di WER/CER."""
    pairs = []
    for _, row in df_audio.iterrows():
        ref = asr_reference_text(row)
        if ref:
            pairs.append((ref, cell_text(row.get("Testo"))))
    return pairs

def wer_cer_counts(ref_raw: str, hyp_raw: str) -> dict:
    """Parole e caratteri di riferimento con i rispettivi errori (S + D + I) per una coppia di testi."""
    ref_norm = normalize_text_for_asr(ref_raw)
    hyp_norm = normalize_text_for_asr(hyp_raw)
    r_words, h_words = ref_norm.split(), hyp_norm.split()
    r_chars, h_chars = list(ref_norm.replace(" ", "")), list(hyp_norm.replace(" ", ""))
    return {
        "ref_words": len(r_words),
        "word_err": levenshtein_distance(r_words, h_words),
        "ref_chars": len(r_chars),
        "char_err": levenshtein_distance(r_chars, h_chars),
    }

def compute_wer_cer_corpus(pairs: list) -> dict:
    """WER e CER a livello di corpus: errori totali / unità di riferimento totali."""
    totals = {"ref_words": 0, "word_err": 0, "ref_chars": 0, "char_err": 0}
    for ref_raw, hyp_raw in pairs:
        for k, v in wer_cer_counts(ref_raw, hyp_raw).items():
            totals[k] += v
    wer = (totals["word_err"] / totals["ref_words"] * 100) if totals["ref_words"] > 0 else 0.0
    cer = (totals["char_err"] / totals["ref_chars"] * 100) if totals["ref_chars"] > 0 else 0.0
    return {
        "ref_words": totals["ref_words"],
        "word_errors": totals["word_err"],
        "wer": wer,
        "ref_chars": totals["ref_chars"],
        "char_errors": totals["char_err"],
        "cer": cer,
        "word_acc": max(0.0, 100.0 - wer)
    }

# ==========================================
# STIMOLI DEL TEST DI DENOMINAZIONE
# ==========================================
def stimulus_record(row, exp_name: str, fallback_num: int) -> dict:
    """
    Riassume una riga di annotazioni_denominazione.csv con le regole del benchmark.
    Idoneo al benchmark LLM = non ignorato, non off-task, audio decifrabile (qualità 1 o 2) e ground truth definito.
    """
    gt = cell_text(row.get("Esito Paziente Reale"))
    if gt not in ("Corretto", "Errato"):
        gt = "Corretto" if flag(row.get("Paziente Corretto")) else ("Errato" if flag(row.get("Paziente Errato")) else None)

    quality, quality_ok = 2, True
    if "Qualita Audio" in row:
        try:
            quality = int(row["Qualita Audio"])
        except (ValueError, TypeError):
            quality_ok = False
    elif "Voto 0" in cell_text(row.get("Stato Trascrizione")):
        quality = 0

    ignored = flag(row.get("Ignora"))
    off_task = flag(row.get("Off-Task"))
    stim_num = int(row.get("#", fallback_num))
    return {
        "exp_name": exp_name,
        "stim_num": stim_num,
        "stim_key": (exp_name, stim_num),
        "gt": gt,
        "audio_quality": quality,
        "quality_ok": quality_ok,
        "ignored": ignored,
        "vlm_correct": flag(row.get("Visione Corretta")),
        "is_ideal": flag(row.get("Visione Corretta")) and flag(row.get("Trascrizione Valida")),
        "eligible": not ignored and not off_task and quality in (1, 2) and gt is not None,
    }

def stimulus_records(df_denom, exp_name: str) -> list:
    """Tutti gli stimoli di un esperimento (idonei e non), nell'ordine del CSV."""
    return [stimulus_record(row, exp_name, i + 1) for i, row in df_denom.iterrows()]

def build_samples(stimuli: list, models: list, verdict_lookup) -> list:
    """Un campione per ogni coppia (stimolo, modello); pred = None se il modello non ha dato un verdetto."""
    return [{**s, "model": m, "pred": verdict_lookup(s, m)} for s in stimuli for m in models]

# ==========================================
# VERDETTI MANCANTI E MATRICE DI CONFUSIONE
# ==========================================
def apply_missing_policy(samples: list, policy: str) -> list:
    """
    Applica la politica sui verdetti mancanti (pred = None: timeout, riga assente o non interpretabile).
    - Intersezione: tiene solo gli stimoli in cui TUTTI i modelli hanno un verdetto valido (stesso N, confronto appaiato).
    - Caso peggiore: il verdetto mancante è contato come errore del modello (FN se il paziente ha sbagliato, FP altrimenti).
    """
    if policy == POLICY_INTERSECTION:
        incomplete_keys = {s["stim_key"] for s in samples if s["pred"] is None}
        return [s for s in samples if s["stim_key"] not in incomplete_keys]
    return [
        {**s, "pred": "Corretto" if s["gt"] == "Errato" else "Errato"} if s["pred"] is None else s
        for s in samples
    ]

def confusion_metrics(samples: list) -> dict:
    """Matrice di confusione (positivo = errore del paziente / deficit) e metriche derivate, tutte sullo stesso N."""
    tp = sum(1 for s in samples if s["gt"] == "Errato" and s["pred"] == "Errato")
    tn = sum(1 for s in samples if s["gt"] == "Corretto" and s["pred"] == "Corretto")
    fp = sum(1 for s in samples if s["gt"] == "Corretto" and s["pred"] == "Errato")
    fn = sum(1 for s in samples if s["gt"] == "Errato" and s["pred"] == "Corretto")
    n = tp + tn + fp + fn
    return {
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "acc": ((tp + tn) / n * 100) if n > 0 else None,
        "sens": (tp / (tp + fn) * 100) if (tp + fn) > 0 else None,
        "spec": (tn / (tn + fp) * 100) if (tn + fp) > 0 else None,
        "prec": (tp / (tp + fp) * 100) if (tp + fp) > 0 else None,
        "f1": (2 * tp / (2 * tp + fp + fn) * 100) if (2 * tp + fp + fn) > 0 else None,
    }

def fmt_pct(value) -> str:
    return f"{value:.1f}%" if value is not None else "N/D"

# ==========================================
# RIPETIZIONI DELLA STESSA CONFIGURAZIONE
# ==========================================
_RUN_KEY_RE = re.compile(r"^(?P<base>.*?)\s*\((?P<inner>[^()]*)\)$")

def split_run_key(key: str):
    """
    Separa configurazione e numero di ripetizione dal nome di un report (vedi evaluation.run_key).
    "qwen3.8-27b (none, t0, r2)" -> ("qwen3.8-27b (none, t0)", 2); un nome senza ripetizione -> (nome, None).
    """
    match = _RUN_KEY_RE.match(key)
    if not match:
        return key, None
    parts = [p.strip() for p in match.group("inner").split(",")]
    if not re.fullmatch(r"r\d+", parts[-1]):
        return key, None
    rest = parts[:-1]
    config = f"{match.group('base')} ({', '.join(rest)})" if rest else match.group("base")
    return config, int(parts[-1][1:])

def model_family(key: str) -> str:
    """Modello di un report, senza configurazione né ripetizione: "qwen3.8-27b (none, t0, r2)" -> "qwen3.8-27b"."""
    match = _RUN_KEY_RE.match(key)
    return match.group("base").strip() if match else key.strip()

def group_by_config(models: list) -> dict:
    """{configurazione: [nomi dei report delle sue ripetizioni]}, nell'ordine dei modelli ricevuti."""
    groups = {}
    for m in models:
        groups.setdefault(split_run_key(m)[0], []).append(m)
    return groups

def mean_std(values: list):
    """Media e deviazione standard campionaria (None se c'è una sola ripetizione) dei valori non nulli."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) >= 2 else None)

def fmt_mean_std(mean, std) -> str:
    if mean is None:
        return "N/D"
    return f"{mean:.1f}%" if std is None else f"{mean:.1f}% ± {std:.1f}"

def repetition_rows(models: list, analysed_samples: list) -> list:
    """
    Una riga per configurazione: media ± deviazione standard delle metriche sulle sue ripetizioni.
    Ogni ripetizione è valutata separatamente sui propri campioni (dopo la politica sui mancanti).
    """
    rows = []
    for config, keys in group_by_config(models).items():
        mets = [confusion_metrics([s for s in analysed_samples if s["model"] == k]) for k in keys]
        mets = [x for x in mets if x["n"] > 0]
        if not mets:
            continue
        ns = sorted({x["n"] for x in mets})
        accs = [x["acc"] for x in mets]
        row = {
            "Configurazione": config,
            "Ripetizioni": len(mets),
            "Stimoli (N)": str(ns[0]) if len(ns) == 1 else f"{ns[0]}-{ns[-1]}",
        }
        for label, field in [("Accuratezza", "acc"), ("Sensibilità", "sens"), ("Specificità", "spec"), ("F1-Score", "f1")]:
            row[f"{label} (media ± ds)"] = fmt_mean_std(*mean_std([x[field] for x in mets]))
        row["Accuratezza min-max"] = f"{min(accs):.1f}% - {max(accs):.1f}%" if len(mets) >= 2 else "-"
        rows.append(row)
    return rows

def model_sort_key(model_name: str):
    """Ordine canonico dei modelli nelle tabelle: Gemini, poi Qwen, poi gli altri."""
    m = model_name.lower()
    return (0 if "gemini" in m else (1 if "qwen" in m else 2), model_name)

def metrics_table_rows(models: list, raw_samples: list, analysed_samples: list) -> list:
    """Righe della tabella di benchmark per modello: copertura dei verdetti e metriche dopo la politica sui mancanti."""
    rows = []
    for m in models:
        raw_m = [s for s in raw_samples if s["model"] == m]
        if not raw_m:
            continue
        met = confusion_metrics([s for s in analysed_samples if s["model"] == m])
        n_valid = sum(1 for s in raw_m if s["pred"] is not None)
        rows.append({
            "Modello LLM": m,
            "Stimoli (N)": met["n"],
            "Verdetti validi": f"{n_valid}/{len(raw_m)} ({n_valid / len(raw_m) * 100:.0f}%)",
            "Accuratezza (%)": fmt_pct(met["acc"]),
            "Sensibilità / Recall (%)": fmt_pct(met["sens"]),
            "Specificità (%)": fmt_pct(met["spec"]),
            "Precisione (%)": fmt_pct(met["prec"]),
            "F1-Score (%)": fmt_pct(met["f1"]),
            "TP": met["tp"],
            "TN": met["tn"],
            "FP": met["fp"],
            "FN": met["fn"]
        })
    return rows
