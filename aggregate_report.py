"""
Report aggregato: i numeri della tesi su tutti gli esperimenti selezionati.

  1. Whisper (WER / CER per qualità audio) e VLM (precisione delle descrizioni)
  2. LLM: modelli scelti in alto (ognuno con tutte le configurazioni e ripetizioni), classifiche ordinate
     per metrica, tabella riassuntiva configurazione x regime e dettaglio completo

Tutte le regole di calcolo stanno in metrics.py; qui c'è solo caricamento e visualizzazione.
"""
import os
import json
import glob
import pandas as pd
import streamlit as st
import altair as alt

from metrics import (
    POLICY_INTERSECTION, POLICY_WORST_CASE, CONDITION_FILTERS,
    parse_llm_verdicts, segment_vote, asr_reference_text, wer_cer_counts, cell_text,
    stimulus_records, build_samples, apply_missing_policy, confusion_metrics,
    model_sort_key, group_by_config, model_family, mean_std, fmt_mean_std
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")

AUDIO_COUNTERS = ("seg_cnt", "ref_words", "word_err", "ref_chars", "char_err")

# Ordine dei regimi in tutte le tabelle e nei grafici
REGIMES = ["Ideal case", "Real world (1+2)", "Audio quality 2", "Audio quality 1"]
REGIMES_HELP = (
    "**Ideal case**: visione e trascrizione corrette a monte (solo ragionamento dell'LLM). "
    "**Real world (1+2)**: tutti gli stimoli con audio decifrabile, errori a monte inclusi. "
    "**Audio quality 2 / 1**: solo audio chiaro / solo audio degradato."
)

# Metriche LLM: etichetta -> campo di metrics.confusion_metrics
METRICS = {"Accuratezza": "acc", "Sensibilità": "sens", "Specificità": "spec", "Precisione": "prec", "F1": "f1"}

POLICY_LABELS = {POLICY_INTERSECTION: "Intersezione", POLICY_WORST_CASE: "Caso peggiore"}

# Modelli confrontati nella tesi, selezionati all'apertura (gli altri restano selezionabili)
DEFAULT_FAMILIES = ("gemini-3.8-flash", "qwen3.8-27b", "llama-3.3-70b", "nemotron-3.5-bolt-e4b-bf16", "gemma-4-e4b-it-bf16")

st.set_page_config(page_title="Report Aggregato", page_icon="📈", layout="wide")


# ==========================================
# CARICAMENTO DATI
# ==========================================
def load_experiment_evaluations(exp_dir: str, exp_name: str, warnings: list) -> dict:
    """Carica tutti i report LLM disponibili per un esperimento (da state.json e da evaluations/).
    I file illeggibili vengono segnalati in `warnings` invece di essere ignorati."""
    evals = {}
    state_path = os.path.join(exp_dir, "state.json")
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            if "evaluation_reports" in state and isinstance(state["evaluation_reports"], dict):
                evals.update(state["evaluation_reports"])
            elif "evaluation_report" in state and state["evaluation_report"]:
                dm = state.get("remote_model", state.get("eval_model", "qwen3.8-27b"))
                evals[dm] = state["evaluation_report"]
        except (OSError, json.JSONDecodeError) as e:
            warnings.append(f"**{exp_name}** · `state.json` illeggibile, report LLM letti solo da `evaluations/`: {e}")

    eval_dir = os.path.join(exp_dir, "evaluations")
    if os.path.exists(eval_dir):
        for f in sorted(os.listdir(eval_dir)):
            if f.endswith(".txt"):
                m_name = f[:-4]
                try:
                    with open(os.path.join(eval_dir, f), "r", encoding="utf-8") as ef:
                        evals[m_name] = ef.read().strip()
                except OSError as e:
                    warnings.append(f"**{exp_name}** · `evaluations/{f}` illeggibile, modello escluso per questo esperimento: {e}")
    return evals


def load_data(exp_names: list) -> dict:
    """Legge le annotazioni degli esperimenti. Un esperimento con un CSV illeggibile è escluso per intero
    da quella metrica (niente dati parziali) e segnalato in `errors`."""
    data = {
        "audio": {v: {k: 0 for k in AUDIO_COUNTERS} for v in (2, 1, 0)},   # contatori per voto di qualità
        "vlm_valid": 0, "vlm_corr": 0,
        "stimuli": [],      # stimoli idonei al benchmark LLM (uno per stimolo, indipendente dal modello)
        "verdicts": {},     # {esperimento: {modello: {numero stimolo: verdetto}}}
        "errors": [],       # file non letti: dati dell'esperimento ESCLUSI
        "warnings": [],     # anomalie non bloccanti
    }

    for exp_name in exp_names:
        exp_dir = os.path.join(EXPERIMENTS_DIR, exp_name)

        # --- Whisper: annotazioni.csv ---
        audio_csv = os.path.join(exp_dir, "annotazioni.csv")
        if os.path.exists(audio_csv):
            exp_audio = {v: {k: 0 for k in AUDIO_COUNTERS} for v in data["audio"]}
            try:
                for _, r in pd.read_csv(audio_csv).iterrows():
                    vote = segment_vote(r)
                    if vote in exp_audio:
                        exp_audio[vote]["seg_cnt"] += 1
                        ref = asr_reference_text(r)
                        if ref:
                            for k, val in wer_cer_counts(ref, cell_text(r.get("Testo"))).items():
                                exp_audio[vote][k] += val
            except Exception as e:
                data["errors"].append(f"**{exp_name}** · `annotazioni.csv`: {type(e).__name__}: {e}")
            else:
                for v, counters in exp_audio.items():
                    for k, val in counters.items():
                        data["audio"][v][k] += val

        # --- VLM e LLM: annotazioni_denominazione.csv ---
        denom_csv = os.path.join(exp_dir, "annotazioni_denominazione.csv")
        if os.path.exists(denom_csv):
            try:
                records = stimulus_records(pd.read_csv(denom_csv), exp_name)
                exp_verdicts = {
                    m_name: parse_llm_verdicts(report_text)
                    for m_name, report_text in load_experiment_evaluations(exp_dir, exp_name, data["warnings"]).items()
                }
            except Exception as e:
                data["errors"].append(f"**{exp_name}** · `annotazioni_denominazione.csv`: {type(e).__name__}: {e}")
            else:
                data["vlm_valid"] += sum(1 for r in records if not r["ignored"])
                data["vlm_corr"] += sum(1 for r in records if not r["ignored"] and r["vlm_correct"])
                # Regole di idoneità al benchmark LLM in metrics.stimulus_record
                data["stimuli"].extend(r for r in records if r["eligible"])
                data["verdicts"][exp_name] = exp_verdicts
                bad_quality = sum(1 for r in records if not r["quality_ok"])
                if bad_quality:
                    data["warnings"].append(f"**{exp_name}**: {bad_quality} stimoli con 'Qualita Audio' non numerica, assunta qualità 2.")
    return data


def pct(num: int, den: int) -> float:
    return (num / den * 100) if den > 0 else 0.0


# ==========================================
# SIDEBAR: ESPERIMENTI, MODELLI, POLITICA
# ==========================================
all_exp_names = sorted(
    os.path.basename(d) for d in glob.glob(os.path.join(EXPERIMENTS_DIR, "*"))
    if os.path.isdir(d) and not os.path.basename(d).startswith(".")
)

with st.sidebar.expander(f"Esperimenti ({len(all_exp_names)} disponibili)"):
    selected_exps = st.multiselect(
        "Esperimenti inclusi", options=all_exp_names, default=all_exp_names, label_visibility="collapsed"
    )

st.title("Report Aggregato")

if not selected_exps:
    st.warning("Seleziona almeno un esperimento nella barra laterale.")
    st.stop()

data = load_data(selected_exps)

all_models = sorted({m for exp_v in data["verdicts"].values() for m in exp_v}, key=model_sort_key)

# --- Selezione dei modelli: per modello, con tutte le sue configurazioni e ripetizioni ---
families = {}
for m in all_models:
    families.setdefault(model_family(m), []).append(m)

with st.container(border=True):
    col_models, col_policy = st.columns([3, 1])
    with col_models:
        picked_families = st.pills(
            "Modelli LLM",
            options=list(families),
            default=[f for f in DEFAULT_FAMILIES if f in families] or list(families),
            selection_mode="multi",
            format_func=lambda f: f"{f}  ·  {len(group_by_config(families[f]))} config. · {len(families[f])} report",
            help=(
                "Ogni modello entra con tutte le sue configurazioni (ragionamento, temperatura) e ripetizioni. "
                "Con la politica di intersezione, un modello con pochi verdetti riduce l'N di tutti gli altri."
            ),
            key="model_families",
        ) or []
    with col_policy:
        missing_policy = st.radio(
            "Verdetti mancanti",
            [POLICY_INTERSECTION, POLICY_WORST_CASE],
            format_func=POLICY_LABELS.get,
            help=(
                "**Intersezione**: confronta i modelli solo sugli stimoli in cui tutti hanno dato un verdetto valido (analisi principale, appaiata).\n\n"
                "**Caso peggiore**: ogni verdetto mancante (timeout, riga assente, testo non interpretabile) conta come errore del modello."
            )
        )

selected_models = [m for f in picked_families for m in families[f]]

if data["errors"]:
    st.error("**File non letti: i dati di questi esperimenti sono esclusi.**\n\n" + "\n".join(f"- {e}" for e in data["errors"]))
if data["warnings"]:
    st.warning("**Anomalie nei dati:**\n\n" + "\n".join(f"- {w}" for w in data["warnings"]))

# ==========================================
# 1. WHISPER E VLM
# ==========================================
st.subheader("Whisper e VLM")

audio = data["audio"]
total = {k: audio[1][k] + audio[2][k] for k in AUDIO_COUNTERS}   # audio decifrabile: voto 1 + 2
audio_rows = [
    {
        "Qualità audio": label,
        "Segmenti": s["seg_cnt"],
        "Parole GT": s["ref_words"],
        "Errori parole": s["word_err"],
        "WER %": pct(s["word_err"], s["ref_words"]),
        "Caratteri GT": s["ref_chars"],
        "Errori caratteri": s["char_err"],
        "CER %": pct(s["char_err"], s["ref_chars"]),
    }
    for label, s in [("2 (chiaro)", audio[2]), ("1 (degradato)", audio[1]), ("Totale 1+2", total)]
]

col_asr, col_vlm = st.columns([4, 1])
with col_asr:
    st.dataframe(
        pd.DataFrame(audio_rows), width="stretch", hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("WER %", "CER %")}
    )
    st.caption(f"{audio[0]['seg_cnt']} segmenti con voto 0 (incomprensibili) esclusi da WER/CER.")
with col_vlm:
    st.metric("Precisione VLM", f"{pct(data['vlm_corr'], data['vlm_valid']):.1f}%")
    st.caption(f"{data['vlm_corr']}/{data['vlm_valid']} descrizioni corrette")

# ==========================================
# 2. LLM
# ==========================================
st.subheader("LLM")

# Un campione per ogni coppia (stimolo idoneo, modello selezionato); pred = None se il verdetto manca
raw_samples = build_samples(
    data["stimuli"],
    selected_models,
    lambda stim, m: data["verdicts"][stim["exp_name"]].get(m, {}).get(stim["stim_num"])
)
samples = apply_missing_policy(raw_samples, missing_policy)

if not selected_models:
    st.warning("Nessun modello LLM selezionato: sceglili nel riquadro in alto.")
    st.stop()
if not raw_samples:
    st.warning("Nessuno stimolo idoneo con ground truth clinico.")
    st.stop()

# --- Copertura dei verdetti: una riga, più dettagli solo se manca qualcosa ---
n_eligible = len({s["stim_key"] for s in raw_samples})
n_missing = sum(1 for s in raw_samples if s["pred"] is None)
if missing_policy == POLICY_INTERSECTION:
    n_common = len({s["stim_key"] for s in samples})
    coverage = f"Intersezione: {n_common}/{n_eligible} stimoli idonei hanno un verdetto valido da tutti i modelli."
else:
    coverage = f"Caso peggiore: {n_missing} verdetti mancanti su {len(raw_samples)} contati come errori del modello."
st.caption(coverage + " " + REGIMES_HELP)

if n_missing:
    exps_with_stimuli = sorted({s["exp_name"] for s in data["stimuli"]})
    lines = []
    for m in selected_models:
        missing_m = sum(1 for s in raw_samples if s["model"] == m and s["pred"] is None)
        if missing_m:
            never_run = [e for e in exps_with_stimuli if m not in data["verdicts"].get(e, {})]
            extra = f" (mai eseguito su: {', '.join(never_run)})" if never_run else ""
            lines.append(f"- **{m}**: {missing_m}/{n_eligible} verdetti mancanti{extra}")
    st.warning("\n".join(lines))


def run_metrics(model: str, regime: str) -> dict:
    """Matrice di confusione di un singolo report (modello/ripetizione) in un regime, dopo la politica sui mancanti."""
    cond = CONDITION_FILTERS[regime]
    return confusion_metrics([s for s in samples if s["model"] == model and cond(s)])


config_groups = group_by_config(selected_models)   # {configurazione: [report delle sue ripetizioni]}
has_repetitions = any(len(keys) >= 2 for keys in config_groups.values())

# Metriche di ogni ripetizione, calcolate una volta: {(configurazione, regime): [metriche con n > 0]}
config_mets = {
    (config, regime): [m for m in (run_metrics(k, regime) for k in keys) if m["n"] > 0]
    for config, keys in config_groups.items() for regime in REGIMES
}

# --- Classifiche: una barra per configurazione (media sulle ripetizioni), dalla migliore alla peggiore ---
st.markdown("##### Classifica dei modelli")
col_m, col_r = st.columns([3, 2])
with col_m:
    rank_metrics = st.pills(
        "Metriche", list(METRICS), default=["Accuratezza", "Precisione"], selection_mode="multi", key="rank_metrics"
    ) or []
with col_r:
    rank_regime = st.segmented_control("Regime", REGIMES, default="Real world (1+2)", key="rank_regime") or "Real world (1+2)"

family_scale = alt.Scale(domain=list(picked_families), scheme="tableau10")
for label in rank_metrics:
    rows = []
    for config in config_groups:
        mets = config_mets[(config, rank_regime)]
        mean, std = mean_std([m[METRICS[label]] for m in mets])
        if mean is None:
            continue
        rows.append({
            "Configurazione": config, "Modello": model_family(config), "Valore": round(mean, 1),
            "Dev. std": round(std, 1) if std is not None else None,
            "Min": mean - (std or 0.0), "Max": mean + (std or 0.0),
            "Ripetizioni": len(mets), "N": mets[0]["n"] if mets else 0,
        })
    if not rows:
        st.caption(f"{label}: nessun valore calcolabile in questo regime.")
        continue
    df_rank = pd.DataFrame(rows).sort_values("Valore", ascending=False)
    order = list(df_rank["Configurazione"])
    y_enc = alt.Y("Configurazione:N", sort=order, title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False))
    bars = alt.Chart(df_rank).mark_bar().encode(
        y=y_enc,
        x=alt.X("Valore:Q", title=f"{label} (%)", scale=alt.Scale(domain=[0, 105], nice=False)),
        color=alt.Color("Modello:N", scale=family_scale, legend=alt.Legend(orient="top", title=None)),
        tooltip=["Configurazione", "Valore", "Dev. std", "Ripetizioni", "N"],
    )
    error_bars = alt.Chart(df_rank[df_rank["Ripetizioni"] >= 2]).mark_rule(color="black").encode(y=y_enc, x="Min:Q", x2="Max:Q")
    labels = alt.Chart(df_rank).mark_text(align="left", dx=4, fontSize=11).encode(
        y=y_enc, x="Max:Q", text=alt.Text("Valore:Q", format=".1f")
    )
    st.altair_chart(
        (bars + error_bars + labels).properties(
            title=alt.TitleParams(text=f"{label} · {rank_regime}", subtitle=f"N = {df_rank['N'].max()} stimoli", subtitleColor="gray"),
            height=34 * len(df_rank) + 50,
        ),
        width="stretch",
    )
if has_repetitions and rank_metrics:
    st.caption("Barre = media sulle ripetizioni della configurazione; linea nera = ± deviazione standard tra le ripetizioni.")

# --- Tabella riassuntiva: configurazione x regime, una metrica alla volta ---
metric_label = st.segmented_control("Metrica", list(METRICS), default="Accuratezza", label_visibility="collapsed") or "Accuratezza"
field = METRICS[metric_label]

regime_n = {r: max((m["n"] for c in config_groups for m in config_mets[(c, r)]), default=0) for r in REGIMES}
summary_rows = [
    {
        "Configurazione": config,
        **{f"{r} (N={regime_n[r]})": fmt_mean_std(*mean_std([m[field] for m in config_mets[(config, r)]])) for r in REGIMES}
    }
    for config in config_groups
]
st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
if has_repetitions:
    st.caption("± = deviazione standard campionaria tra le ripetizioni della stessa configurazione (non un intervallo di confidenza).")

# --- Dettaglio completo: tutte le metriche, una riga per regime x report ---
detail_rows = []
for regime in REGIMES:
    for model in selected_models:
        met = run_metrics(model, regime)
        if met["n"] == 0:
            continue
        detail_rows.append({
            "Regime": regime,
            "Modello": model,
            "N": met["n"],
            **{label: met[f] for label, f in METRICS.items()},
            "TP": met["tp"], "TN": met["tn"], "FP": met["fp"], "FN": met["fn"],
        })
df_detail = pd.DataFrame(detail_rows)

with st.expander("Tutte le metriche (per regime e modello)", expanded=not has_repetitions):
    st.dataframe(
        df_detail, width="stretch", hide_index=True,
        column_config={label: st.column_config.NumberColumn(format="%.1f") for label in METRICS}
    )
    st.caption("Percentuali. Positivo = errore del paziente: TP = deficit rilevato, FP = falso allarme, FN = deficit mancato.")
    st.download_button(
        "Scarica CSV", data=df_detail.round(2).to_csv(index=False).encode("utf-8"),
        file_name="metriche_llm.csv", mime="text/csv"
    )
