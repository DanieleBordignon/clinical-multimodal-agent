import os
import json
import glob
import pandas as pd
import streamlit as st

from metrics import parse_llm_verdicts

# ==========================================
# CONFIGURAZIONE E COSTANTI
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")

st.set_page_config(
    page_title="Experiment Tracker & Clinical Audit",
    page_icon="🧭",
    layout="wide"
)

# ==========================================
# CUSTOM CSS AESTHETICS
# ==========================================
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .badge-ok {
        background-color: #1b873f;
        color: white;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-warn {
        background-color: #d97706;
        color: white;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-err {
        background-color: #dc2626;
        color: white;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-gray {
        background-color: #4b5563;
        color: white;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.85rem;
    }
    .funnel-box {
        background: rgba(255, 255, 255, 0.03);
        border: 1px dashed rgba(255, 255, 255, 0.2);
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# HELPER PARSER & AUDIT ENGINE
# ==========================================
def audit_single_experiment(exp_path: str) -> dict:
    """Esegue l'audit completo di un esperimento (app_gui.py e annotator.py)."""
    exp_name = os.path.basename(exp_path)
    state_file = os.path.join(exp_path, "state.json")
    state = {}
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            pass

    # --- 1. Audio & Trascrizione (app_gui.py) ---
    has_audio_file = os.path.exists(os.path.join(exp_path, "audio.wav"))
    segments = state.get("segments", [])
    has_transcription = bool(state.get("transcription") and segments)
    num_segments = len(segments)
    whisper_model = state.get("whisper_model", "N/D")

    # --- 2. Annotazione Audio Whisper (annotator.py - Tab 1) ---
    ann_audio_csv = os.path.join(exp_path, "annotazioni.csv")
    audio_voted_count = 0
    audio_v0_count = 0
    audio_v1_count = 0
    audio_v2_count = 0
    audio_total_rows = num_segments
    if os.path.exists(ann_audio_csv):
        try:
            df_a = pd.read_csv(ann_audio_csv)
            audio_total_rows = len(df_a)
            for c in ["Voto 0", "Voto 1", "Voto 2"]:
                if c in df_a.columns:
                    df_a[c] = df_a[c].fillna(False).astype(bool)
                else:
                    df_a[c] = False
            voted_mask = df_a["Voto 0"] | df_a["Voto 1"] | df_a["Voto 2"]
            audio_voted_count = int(voted_mask.sum())
            audio_v0_count = int(df_a["Voto 0"].sum())
            audio_v1_count = int(df_a["Voto 1"].sum())
            audio_v2_count = int(df_a["Voto 2"].sum())
        except Exception:
            pass

    # --- 3. Visione (app_gui.py) ---
    vt = state.get("vision_timeline", [])
    num_stimuli = len(vt)
    has_vision = num_stimuli > 0
    vision_model = state.get("vision_model", "N/D")

    # --- 4. Annotazione VLM e Paziente (annotator.py - Tab 2) ---
    ann_denom_csv = os.path.join(exp_path, "annotazioni_denominazione.csv")
    vlm_evaluated_count = 0
    vlm_corr_count = 0
    vlm_err_count = 0
    vlm_ign_count = 0
    evaluable_paz_tot = 0
    paz_evaluated_count = 0
    paz_corr_count = 0
    paz_err_count = 0
    off_task_count = 0
    missing_paz_rows = []

    if os.path.exists(ann_denom_csv):
        try:
            df_d = pd.read_csv(ann_denom_csv)
            for c in ["Visione Corretta", "Visione Errata", "Ignora", "Trascrizione Valida", "Off-Task", "Paziente Corretto", "Paziente Errato"]:
                df_d[c] = df_d[c].fillna(False).astype(bool) if c in df_d.columns else False
            if "Esito Paziente Reale" not in df_d.columns:
                df_d["Esito Paziente Reale"] = ""
            df_d["Esito Paziente Reale"] = df_d["Esito Paziente Reale"].fillna("").astype(str).str.strip()

            vlm_corr_count = int(df_d["Visione Corretta"].sum())
            vlm_err_count = int(df_d["Visione Errata"].sum())
            vlm_ign_count = int(df_d["Ignora"].sum())
            vlm_evaluated_count = int((df_d["Visione Corretta"] | df_d["Visione Errata"] | df_d["Ignora"]).sum())
            off_task_count = int(df_d["Off-Task"].sum())

            # Qualità audio decifrabile (Voto 1 o 2)
            if "Qualita Audio" in df_d.columns:
                mask_audio_decipherable = df_d["Qualita Audio"].astype(int).isin([1, 2])
            else:
                mask_audio_decipherable = ~df_d["Stato Trascrizione"].astype(str).str.contains("Voto 0", case=False, na=False)

            # 1. Condizione Ideal case (Input a monte integri)
            mask_ideal = (df_d["Visione Corretta"] == True) & (df_d["Trascrizione Valida"] == True) & (df_d["Ignora"] != True) & (df_d["Off-Task"] != True) & mask_audio_decipherable
            ideal_paz_tot = int(mask_ideal.sum())

            # 2. Condizione Real world (1+2): tutti gli stimoli con audio decifrabile e non ignorati/off-task
            mask_evaluable = (df_d["Ignora"] != True) & (df_d["Off-Task"] != True) & mask_audio_decipherable
            evaluable_paz_tot = int(mask_evaluable.sum())

            mask_paz_done = mask_evaluable & (
                (df_d["Esito Paziente Reale"].isin(["Corretto", "Errato"])) | df_d["Paziente Corretto"] | df_d["Paziente Errato"]
            )
            paz_evaluated_count = int(mask_paz_done.sum())
            ideal_paz_done = int((mask_ideal & mask_paz_done).sum())

            for _, r_it in df_d[mask_paz_done].iterrows():
                gt_val = str(r_it.get("Esito Paziente Reale", "")).strip().lower()
                if gt_val == "corretto" or r_it.get("Paziente Corretto"):
                    paz_corr_count += 1
                elif gt_val == "errato" or r_it.get("Paziente Errato"):
                    paz_err_count += 1

            missing_df = df_d[mask_evaluable & ~mask_paz_done]
            if not missing_df.empty:
                missing_paz_rows = missing_df.to_dict(orient="records")
        except Exception:
            pass

    # --- 5. Modelli LLM & Diagnostica Timeout (app_gui.py) ---
    evals = {}
    if "evaluation_reports" in state and isinstance(state["evaluation_reports"], dict):
        evals.update(state["evaluation_reports"])
    eval_dir = os.path.join(exp_path, "evaluations")
    if os.path.exists(eval_dir):
        for fn in sorted(os.listdir(eval_dir)):
            if fn.endswith(".txt"):
                mk = fn[:-4]
                if mk not in evals:
                    try:
                        with open(os.path.join(eval_dir, fn), "r", encoding="utf-8") as f_ev:
                            evals[mk] = f_ev.read()
                    except Exception:
                        pass
    if not evals and state.get("evaluation_report"):
        dm = state.get("remote_model", state.get("eval_model", "qwen3.8-27b"))
        eff = state.get("reasoning_effort")
        if eff and "qwen3.8" in dm.lower() and "(" not in dm:
            dm = f"{dm} ({eff})"
        evals[dm] = state["evaluation_report"]

    models_audit = {}
    any_llm_timeout = False
    for m_name, rep_text in evals.items():
        verdicts = parse_llm_verdicts(rep_text)
        has_timeout_kw = any(kw in rep_text.lower() for kw in ["timeout", "errore di rete", "risposta vuota"])
        ans_count = len(verdicts)
        is_complete = (num_stimuli > 0) and (ans_count == num_stimuli) and not has_timeout_kw
        if has_timeout_kw or (num_stimuli > 0 and ans_count < num_stimuli):
            any_llm_timeout = True

        missing_indices = []
        if num_stimuli > 0:
            missing_indices = [i + 1 for i in range(num_stimuli) if (i + 1) not in verdicts]

        models_audit[m_name] = {
            "answered": ans_count,
            "expected": num_stimuli,
            "complete": is_complete,
            "has_timeout_kw": has_timeout_kw,
            "missing_stimuli": missing_indices,
            "raw_report": rep_text
        }

    # Calcolo stato complessivo esperimento
    is_denom = "denominazione" in exp_name.lower()
    audio_full = (audio_total_rows > 0) and (audio_voted_count == audio_total_rows)
    vlm_full = (num_stimuli > 0) and (vlm_evaluated_count == num_stimuli)
    paz_full = (evaluable_paz_tot > 0) and (paz_evaluated_count == evaluable_paz_tot)
    models_full = bool(models_audit) and all(v["complete"] for v in models_audit.values())

    if is_denom:
        if audio_full and vlm_full and paz_full and models_full:
            global_status = "🟢 Pronto per Tesi"
        elif any_llm_timeout:
            global_status = "⚠️ Timeout LLM Rilevato"
        elif not has_transcription or not has_vision:
            global_status = "🔴 Da Elaborare (app_gui.py)"
        else:
            global_status = "🟡 Incompleto (Annotazioni in corso)"
    else:
        # Altro tipo di test (es. Conta)
        if audio_full:
            global_status = "🟢 Audio Convalidato"
        elif has_transcription:
            global_status = "🟡 Trascritto (Da annotare)"
        else:
            global_status = "🔴 Da Elaborare"

    return {
        "exp_name": exp_name,
        "is_denom": is_denom,
        "has_audio_file": has_audio_file,
        "has_transcription": has_transcription,
        "num_segments": num_segments,
        "whisper_model": whisper_model,
        "audio_total_rows": audio_total_rows,
        "audio_voted_count": audio_voted_count,
        "audio_v0_count": audio_v0_count,
        "audio_v1_count": audio_v1_count,
        "audio_v2_count": audio_v2_count,
        "audio_full": audio_full,
        "has_vision": has_vision,
        "num_stimuli": num_stimuli,
        "vision_model": vision_model,
        "vlm_evaluated_count": vlm_evaluated_count,
        "vlm_corr_count": vlm_corr_count,
        "vlm_err_count": vlm_err_count,
        "vlm_ign_count": vlm_ign_count,
        "vlm_full": vlm_full,
        "off_task_count": off_task_count,
        "evaluable_paz_tot": evaluable_paz_tot,
        "paz_evaluated_count": paz_evaluated_count,
        "paz_corr_count": paz_corr_count,
        "paz_err_count": paz_err_count,
        "paz_full": paz_full,
        "missing_paz_rows": missing_paz_rows,
        "models_audit": models_audit,
        "any_llm_timeout": any_llm_timeout,
        "models_full": models_full,
        "global_status": global_status
    }

def load_all_experiments_data() -> list:
    """Scansiona tutti gli esperimenti presenti in experiments/."""
    all_data = []
    if not os.path.exists(EXPERIMENTS_DIR):
        return []
    for d in sorted(glob.glob(os.path.join(EXPERIMENTS_DIR, "*"))):
        if os.path.isdir(d):
            all_data.append(audit_single_experiment(d))
    return all_data

# ==========================================
# MAIN APPLICATION INTERFACE
# ==========================================
st.title("🧭 Tabella Sinottica Esperimenti")

all_experiments = load_all_experiments_data()

if not all_experiments:
    st.warning("⚠️ Nessun esperimento trovato nella cartella `experiments/`.")
    st.stop()

# --- BARRA STRUMENTI COMPATTA (Filtro + Cerca + Ricarica) ---
col_f1, col_f2, col_f3 = st.columns([3, 5, 2])
with col_f1:
    filter_category = st.selectbox(
        "Filtro Tipologia:",
        ["Tutti gli esperimenti", "Solo Denominazione", "Altri Test (Conta, ecc.)"],
        label_visibility="collapsed"
    )
with col_f2:
    search_query = st.text_input(
        "Cerca esperimento...",
        placeholder="🔍 Cerca per nome esperimento...",
        label_visibility="collapsed"
    )
with col_f3:
    if st.button("🔄 Ricarica Dati", width="stretch"):
        st.rerun()

# Applicazione filtri
filtered_exp = all_experiments
if filter_category == "Solo Denominazione":
    filtered_exp = [e for e in filtered_exp if e["is_denom"]]
elif filter_category == "Altri Test (Conta, ecc.)":
    filtered_exp = [e for e in filtered_exp if not e["is_denom"]]

if search_query.strip():
    filtered_exp = [e for e in filtered_exp if search_query.strip().lower() in e["exp_name"].lower()]

# Raccolta tutti i modelli unici presenti
all_unique_models = sorted(list({m for e in filtered_exp for m in e["models_audit"].keys()}))

rows_data = []
for e in filtered_exp:
    trans_str = f"✅ OK ({e['num_segments']})" if e["has_transcription"] else "❌ No"
    vis_str = f"✅ OK ({e['num_stimuli']})" if e["has_vision"] else "❌ No"

    # Annotazioni
    ann_audio_str = "-" if e["audio_total_rows"] == 0 else (f"✅ 100% ({e['audio_voted_count']}/{e['audio_total_rows']})" if e["audio_full"] else f"🟡 {e['audio_voted_count']}/{e['audio_total_rows']}")
    ann_vlm_str = "-" if e["num_stimuli"] == 0 else (f"✅ 100% ({e['vlm_evaluated_count']}/{e['num_stimuli']})" if e["vlm_full"] else f"🟡 {e['vlm_evaluated_count']}/{e['num_stimuli']}")
    
    if not e["is_denom"]:
        ann_paz_str = "-"
    elif e["evaluable_paz_tot"] == 0:
        ann_paz_str = "🔒 In attesa"
    elif e["paz_full"]:
        ann_paz_str = f"✅ 100% ({e['paz_evaluated_count']}/{e['evaluable_paz_tot']})"
    else:
        ann_paz_str = f"🟡 {e['paz_evaluated_count']}/{e['evaluable_paz_tot']}"

    row = {
        "Esperimento": e["exp_name"],
        "Stato": e["global_status"],
        "🎙️ Audio": trans_str,
        "👁️ Visione": vis_str,
        "Stimoli": str(e["num_stimuli"]) if e["has_vision"] else "-"
    }

    # Colonne separate per ciascun modello LLM (massimo spazio visivo)
    for m in all_unique_models:
        col_name = f"🤖 {m}"
        if m in e["models_audit"]:
            m_stat = e["models_audit"][m]
            if m_stat["complete"]:
                row[col_name] = f"✅ {m_stat['answered']}/{m_stat['expected']} (100%)"
            else:
                miss_str = f" [Mancano #{', #'.join(map(str, m_stat['missing_stimuli'][:3]))}]" if m_stat["missing_stimuli"] else ""
                row[col_name] = f"⚠️ {m_stat['answered']}/{m_stat['expected']} (TIMEOUT){miss_str}"
        else:
            row[col_name] = "-"

    # Annotazioni manuali (annotator.py)
    row["🎧 Whisper"] = ann_audio_str
    row["🖼️ VLM"] = ann_vlm_str
    row["🧠 Paziente"] = ann_paz_str

    rows_data.append(row)

df_table = pd.DataFrame(rows_data)

col_cfg = {
    "Esperimento": st.column_config.TextColumn("Esperimento", width="medium"),
    "Stato": st.column_config.TextColumn("Stato", width="small"),
    "🎙️ Audio": st.column_config.TextColumn("🎙️ Audio", width="small"),
    "👁️ Visione": st.column_config.TextColumn("👁️ Visione", width="small"),
    "Stimoli": st.column_config.TextColumn("Stimoli", width="small"),
}
for m in all_unique_models:
    col_cfg[f"🤖 {m}"] = st.column_config.TextColumn(f"🤖 {m}", width="medium")

col_cfg["🎧 Whisper"] = st.column_config.TextColumn("🎧 Whisper", width="small")
col_cfg["🖼️ VLM"] = st.column_config.TextColumn("🖼️ VLM", width="small")
col_cfg["🧠 Paziente"] = st.column_config.TextColumn("🧠 Paziente", width="small")

st.dataframe(
    df_table,
    width="stretch",
    height=min(850, 45 + len(rows_data) * 38),
    column_config=col_cfg
)

st.caption(
    "💡 **Legenda:** **🧠 Paziente** = monitora gli stimoli di **Real world (1+2)** con audio decifrabile (Voto 1 o 2) e non off-task. "
    "• **🤖 Modelli LLM** = segnalano `TIMEOUT` con il numero degli stimoli mancanti se la risposta è stata troncata dal server."
)

missing_exps = [e for e in filtered_exp if e["is_denom"] and e.get("missing_paz_rows")]
if missing_exps:
    tot_missing = sum(len(e["missing_paz_rows"]) for e in missing_exps)
    with st.expander(f"⚠️ Stimoli da Completare per Real world (1+2) — {tot_missing} stimoli mancanti", expanded=True):
        st.markdown("I seguenti stimoli hanno audio decifrabile (Qualità 1 o 2) e possono essere aperti in `annotator.py` per completare la GT del paziente:")
        for me in missing_exps:
            nums = [f"#{r['#']}" for r in me["missing_paz_rows"]]
            st.markdown(f"• **{me['exp_name']}** ({len(me['missing_paz_rows'])} stimoli): {', '.join(nums)}")
