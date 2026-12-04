import streamlit as st
import os
import json
import base64
import difflib
import shutil
import pandas as pd
from io import BytesIO
from PIL import Image

from metrics import (
    POLICY_INTERSECTION, POLICY_WORST_CASE, CONDITION_FILTERS,
    parse_llm_verdicts, normalize_verdict, normalize_text_for_asr, asr_pairs, compute_wer_cer_corpus,
    stimulus_records, build_samples, apply_missing_policy, confusion_metrics, metrics_table_rows,
    fmt_pct, model_sort_key
)

try:
    from moviepy import VideoFileClip
except ImportError:
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        VideoFileClip = None

try:
    from xhtml2pdf import pisa
except ImportError:
    pisa = None

st.set_page_config(page_title="Medical Video & Audio Annotator", layout="wide", page_icon="📝")

EXPERIMENTS_DIR = "experiments"

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_time(seconds):
    """Formatta i secondi in HH:MM:SS.ss"""
    if seconds is None:
        return "00:00:00.00"
    m, s = divmod(float(seconds), 60)
    h, m = divmod(m, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}"

def format_time_short(seconds):
    """Formatta i secondi in MM:SS"""
    if seconds is None:
        return "00:00"
    m, s = divmod(float(seconds), 60)
    h, m = divmod(m, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}" if h > 0 else f"{int(m):02d}:{int(s):02d}"

def get_diff_html(original, corrected):
    """Genera HTML colorato per visualizzare le differenze tra due stringhe"""
    if original == corrected:
        return None
    
    diff = difflib.ndiff(str(original).split(), str(corrected).split())
    html_parts = []
    
    for word in diff:
        if word.startswith('- '):
            html_parts.append(f'<span style="background-color:#ffe6e6; color:#cc0000; text-decoration:line-through">{word[2:]}</span>')
        elif word.startswith('+ '):
            html_parts.append(f'<span style="background-color:#e6ffe6; color:#006600;">{word[2:]}</span>')
        elif word.startswith('  '):
            html_parts.append(f'<span>{word[2:]}</span>')
            
    return ' '.join(html_parts)

def load_experiments():
    if not os.path.exists(EXPERIMENTS_DIR):
        return []
    return sorted([d for d in os.listdir(EXPERIMENTS_DIR) if os.path.isdir(os.path.join(EXPERIMENTS_DIR, d)) and not d.startswith('.')])

def load_state(exp_name):
    state_path = os.path.join(EXPERIMENTS_DIR, exp_name, "state.json")
    if os.path.exists(state_path):
        with open(state_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def get_audio_df(exp_name, state):
    """Carica o inizializza il DataFrame delle annotazioni audio sincronizzandolo tra i Tab (Scala 0-2)"""
    session_key = f"df_audio_{exp_name}"
    if session_key in st.session_state:
        return st.session_state[session_key]
        
    csv_path = os.path.join(EXPERIMENTS_DIR, exp_name, "annotazioni.csv")
    if os.path.exists(csv_path):
        try:
            # Backup di sicurezza automatico se non esiste
            bak_path = csv_path + ".bak"
            if not os.path.exists(bak_path):
                import shutil
                shutil.copy2(csv_path, bak_path)

            df = pd.read_csv(csv_path)

            # Migrazione automatica da legacy (0-5) a nuova scala (0-2)
            has_legacy = any(col in df.columns for col in ["Voto 3", "Voto 4", "Voto 5", "Qualità (0-5)"])
            if has_legacy:
                if 'Qualità (0-5)' in df.columns:
                    for i, row in df.iterrows():
                        val = row['Qualità (0-5)']
                        if pd.notna(val) and 0 <= int(val) <= 5:
                            df.at[i, f"Voto {int(val)}"] = True

                new_v0, new_v1, new_v2 = [], [], []
                for _, r in df.iterrows():
                    def _b(c):
                        v = r.get(c, False)
                        return bool(v) if pd.notna(v) and str(v).lower() not in ("false", "0", "") else False

                    b0, b1, b2 = _b("Voto 0"), _b("Voto 1"), _b("Voto 2")
                    b3, b4, b5 = _b("Voto 3"), _b("Voto 4"), _b("Voto 5")
                    v0 = b0
                    v1 = b1 or b2 or b3
                    v2 = b4 or b5
                    if v2:
                        v0, v1 = False, False
                    elif v1:
                        v0 = False
                    new_v0.append(v0)
                    new_v1.append(v1)
                    new_v2.append(v2)

                df["Voto 0"] = new_v0
                df["Voto 1"] = new_v1
                df["Voto 2"] = new_v2
                for c in ["Voto 3", "Voto 4", "Voto 5"]:
                    if c in df.columns:
                        df.drop(columns=[c], inplace=True)

            for i in range(3):
                col_name = f"Voto {i}"
                if col_name not in df.columns:
                    df[col_name] = False
                        
            if 'Difficoltà' in df.columns:
                for i, row in df.iterrows():
                    if row['Difficoltà'] == True:
                        df.at[i, "Voto 0"] = True
                        
            for col in ['Qualità (1-5)', 'Qualità (0-5)', 'Qualità Calcolata', 'Errore', 'Difficoltà', 'Voto 3', 'Voto 4', 'Voto 5']:
                if col in df.columns:
                    df.drop(columns=[col], inplace=True)
            
            if 'Correzione/Note' in df.columns:
                df.rename(columns={'Correzione/Note': 'Ground Truth'}, inplace=True)
            if 'Ground Truth' in df.columns:
                df['Ground Truth'] = df['Ground Truth'].fillna("").astype(str)
                df['Ground Truth'] = df.apply(lambda row: row['Testo'] if not str(row['Ground Truth']).strip() else row['Ground Truth'], axis=1)
            elif 'Testo' in df.columns:
                df['Ground Truth'] = df['Testo']
            
            st.session_state[session_key] = df
            return df
        except Exception:
            pass
            
    segments = state.get("segments", []) if state else []
    df_data = []
    for seg in segments:
        df_data.append({
            "Inizio": format_time(seg.get("start", 0)),
            "Fine": format_time(seg.get("end", 0)),
            "Testo": str(seg.get("text", "")).strip(),
            "Voto 0": False,
            "Voto 1": False,
            "Voto 2": False,
            "Ground Truth": str(seg.get("text", "")).strip()
        })
    df = pd.DataFrame(df_data)
    st.session_state[session_key] = df
    return df

def pair_stimuli_with_audio(vision_timeline: list, segments: list, df_audio: pd.DataFrame = None) -> list:
    """
    Associa deterministicamente ogni scena visiva [T_start, T_end]
    ai segmenti audio trascritti in quell'intervallo temporale
    e ne verifica la validità e la qualità (0, 1, 2) a partire dalle annotazioni audio (Tab 1).
    """
    paired_items = []
    for idx, item in enumerate(vision_timeline):
        ts = item.get("timestamp", [0, 0])
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            t_start, t_end = float(ts[0]), float(ts[1])
        else:
            t_start = float(ts)
            t_end = t_start + 2.0
            
        desc = item.get("description", "").strip()
        frame_time = float(item.get("frame_time", t_start + 0.5))
        
        w_start = max(0.0, t_start - 0.2)
        w_end = t_end + 1.0
        
        matching_segs = []
        is_audio_valid = True
        has_audio = False
        error_reasons = []
        has_v0 = False
        has_v1 = False
        has_v2 = False
        is_asr_match = True
        
        if segments:
            for s_idx, s in enumerate(segments):
                s_start = float(s.get("start", 0))
                s_end = float(s.get("end", 0))
                if max(s_start, w_start) < min(s_end, w_end):
                    has_audio = True
                    s_text = s.get("text", "").strip()
                    if s_text:
                        matching_segs.append(f"[{format_time_short(s_start)} -> {format_time_short(s_end)}] \"{s_text}\"")
                    
                    if df_audio is not None and s_idx < len(df_audio):
                        row_a = df_audio.iloc[s_idx]
                        is_v0 = bool(row_a.get("Voto 0", False))
                        if is_v0:
                            has_v0 = True
                        if bool(row_a.get("Voto 1", False)):
                            has_v1 = True
                        if bool(row_a.get("Voto 2", False)):
                            has_v2 = True
                            
                        orig_t = str(row_a.get("Testo", "")).strip()
                        gt_t = str(row_a.get("Ground Truth", "")).strip()
                        
                        if is_v0:
                            is_audio_valid = False
                            error_reasons.append("Audio Indecifrabile (Voto 0)")
                        elif orig_t != gt_t:
                            is_audio_valid = False
                            is_asr_match = False
                            error_reasons.append("Discrepanza da Ground Truth")
                            
        speech_text = " ".join(matching_segs) if matching_segs else "[Nessuna risposta vocale - Silenzio]"
        
        if has_v0:
            stim_vote = 0
        elif has_v1:
            stim_vote = 1
        elif has_v2:
            stim_vote = 2
        else:
            stim_vote = 2 # Silenzio / Nessun disturbo
        
        if not has_audio:
            audio_status = "Silenzio (Valido)"
            is_audio_valid = True
        elif not is_audio_valid:
            audio_status = " / ".join(list(dict.fromkeys(error_reasons)))
        else:
            audio_status = "Corretta (Voto > 0 & Match GT)"
            
        paired_items.append({
            "item_number": idx + 1,
            "t_start": t_start,
            "t_end": t_end,
            "frame_time": frame_time,
            "formatted_time": f"[{format_time_short(t_start)} -> {format_time_short(t_end)}]",
            "description": desc,
            "speech": speech_text,
            "is_audio_valid": is_audio_valid,
            "audio_status": audio_status,
            "audio_vote": stim_vote,
            "is_voto_0": has_v0,
            "is_asr_match": is_asr_match
        })
    return paired_items

def is_reasoning_model(model_name: str) -> bool:
    """Verifica se il modello supporta nativamente il parametro reasoning_effort."""
    if not model_name:
        return False
    m = model_name.lower().strip()
    return "qwen3.8" in m or "qwq" in m or "deepseek-r1" in m

def load_all_evaluations(exp_name: str, state: dict) -> dict:
    """Carica tutti i report di valutazione disponibili per l'esperimento (da state.json e dalla cartella evaluations/)."""
    evals = {}
    if "evaluation_reports" in state and isinstance(state["evaluation_reports"], dict):
        evals.update(state["evaluation_reports"])
        
    eval_dir = os.path.join(EXPERIMENTS_DIR, exp_name, "evaluations")
    if os.path.exists(eval_dir):
        for fname in sorted(os.listdir(eval_dir)):
            if fname.endswith(".txt"):
                m_name = fname[:-4]
                if m_name not in evals:
                    try:
                        with open(os.path.join(eval_dir, fname), "r", encoding="utf-8") as f:
                            evals[m_name] = f.read()
                    except Exception:
                        pass
                        
    effort = state.get("reasoning_effort")
    if not evals and "evaluation_report" in state and state["evaluation_report"]:
        default_model = state.get("remote_model") if state.get("llm_provider") == "Server Remoto (API OpenAI)" else state.get("eval_model", "qwen3.8-27b")
        if effort and is_reasoning_model(default_model) and "(" not in default_model:
            default_model = f"{default_model} ({effort})"
        evals[default_model] = state["evaluation_report"]
        
    # Se presente reasoning_effort nello stato e un modello è memorizzato senza specifica tra parentesi
    if effort:
        for k in list(evals.keys()):
            if is_reasoning_model(k) and "(" not in k:
                evals[f"{k} ({effort})"] = evals.pop(k)

    return evals

def extract_and_cache_frames(exp_name, video_path, vision_timeline):
    """Estrae e memorizza su disco le immagini dei singoli stimoli per il VLM"""
    frames_dir = os.path.join(EXPERIMENTS_DIR, exp_name, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    
    if not video_path or not os.path.exists(video_path) or VideoFileClip is None:
        return frames_dir
        
    missing_indices = []
    for idx in range(len(vision_timeline)):
        fpath = os.path.join(frames_dir, f"frame_{idx+1}.jpg")
        if not os.path.exists(fpath):
            missing_indices.append(idx)
            
    if missing_indices:
        progress_bar = st.progress(0, text="Estrazione immagini stimoli in corso...")
        clip = VideoFileClip(video_path)
        total_missing = len(missing_indices)
        
        for count, idx in enumerate(missing_indices):
            item = vision_timeline[idx]
            frame_time = item.get("frame_time")
            if frame_time is None:
                ts = item.get("timestamp", [0, 0])
                frame_time = ts[0] if isinstance(ts, (list, tuple)) else ts
            frame_time = min(max(0.0, float(frame_time)), clip.duration - 0.1)
            
            try:
                arr = clip.get_frame(frame_time)
                img = Image.fromarray(arr)
                img.thumbnail((960, 540))
                fpath = os.path.join(frames_dir, f"frame_{idx+1}.jpg")
                img.save(fpath, "JPEG", quality=85)
            except Exception as e:
                st.warning(f"Impossibile estrarre frame {idx+1}: {e}")
                
            progress_bar.progress((count + 1) / total_missing, text=f"Estrazione stimoli ({count+1}/{total_missing})...")
            
        clip.close()
        progress_bar.empty()
        
    return frames_dir

# ==========================================
# REPORT PDF GENERATOR (AUDIO + DENOMINAZIONE)
# ==========================================

def generate_pdf_report_audio(df, exp_name):
    total_segments = len(df)
    indecifrabile_count = 0
    perfect_count = 0
    votes = {0:0, 1:0, 2:0}
    perfect_by_vote = {1:0, 2:0, 'Nessun Voto':0}
    added_words = 0
    removed_words = 0
    
    for i, row in df.iterrows():
        current_vote = 'Nessun Voto'
        for v in range(3):
            if row.get(f'Voto {v}') == True:
                votes[v] += 1
                current_vote = v
                if v == 0:
                    indecifrabile_count += 1
                
        if row.get('Voto 0') != True:
            original = str(row['Testo']).strip()
            ground = str(row['Ground Truth']).strip()
            
            if original == ground:
                perfect_count += 1
                if current_vote in perfect_by_vote:
                    perfect_by_vote[current_vote] += 1
                elif current_vote == 'Nessun Voto':
                    perfect_by_vote['Nessun Voto'] += 1
            else:
                diff = difflib.ndiff(original.split(), ground.split())
                for d in diff:
                    if d.startswith('+ '): added_words += 1
                    elif d.startswith('- '): removed_words += 1
    
    # Calcolo formale scientifico WER e CER (stesse regole del report aggregato: segmenti votati 1 o 2 con GT non vuoto)
    wer_stats = compute_wer_cer_corpus(asr_pairs(df))

    indecifrabile_perc = (indecifrabile_count / total_segments * 100) if total_segments > 0 else 0
    valid_segments = total_segments - indecifrabile_count
    perfect_perc = (perfect_count / valid_segments * 100) if valid_segments > 0 else 0

    html_content = f"""
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        @page {{ margin: 1cm; }}
        body {{ font-family: Helvetica, sans-serif; background-color: white; color: black; font-size: 10px; line-height: 1.1; }}
        h1 {{ text-align: center; color: #333; margin-bottom: 10px; font-size: 14px; }}
        h2 {{ color: #444; margin-top: 15px; border-bottom: 1px solid #ccc; padding-bottom: 3px; font-size: 12px; }}
        h3 {{ font-size: 11px; margin-top: 10px; margin-bottom: 5px; }}
        .segment {{ margin-bottom: 6px; border: 1px solid #eee; border-radius: 3px; overflow: hidden; }}
        .timecode {{ background-color: #f0f0f0; color: #555; padding: 2px 4px; font-size: 9px; }}
        .text-block {{ background-color: #ffffff; padding: 3px 4px; }}
        .indecifrabile {{ color: #888; font-style: italic; }}
        .stats-table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 11px; }}
        .stats-table th, .stats-table td {{ border: 1px solid #ddd; padding: 4px; text-align: left; }}
        .stats-table th {{ background-color: #f2f2f2; font-weight: bold; }}
    </style>
    </head>
    <body>
    <h1>Report Revisioni Trascrizione Audio: {exp_name}</h1>
    """
    
    for i, row in df.iterrows():
        start = row['Inizio']
        end = row['Fine']
        original_text = str(row['Testo']).strip()
        ground_truth = str(row['Ground Truth']).strip()
        
        html_content += f'<div class="segment">'
        html_content += f'<div class="timecode">[{start} -&gt; {end}]</div>'
        
        if row.get('Voto 0') == True:
            html_content += f'<div class="text-block indecifrabile">[AUDIO INDECIFRABILE] Nessun testo valido.</div>'
        else:
            if original_text == ground_truth:
                html_content += f'<div class="text-block">{original_text}</div>'
            else:
                diff_html = get_diff_html(original_text, ground_truth)
                html_content += f'<div class="text-block">{diff_html}</div>'
                
        html_content += f'</div>'
        
    html_content += f"""
    <div style="page-break-before: always;"></div>
    <h2>Statistiche Trascrizione Audio (ASR)</h2>
    <table class="stats-table">
        <tr><th>Metrica</th><th>Valore</th></tr>
        <tr style="background-color: #eaf2f8; font-weight: bold;"><td>Word Error Rate (WER)</td><td>{wer_stats['wer']:.1f}% ({wer_stats['word_errors']}/{wer_stats['ref_words']} parole errate S+D+I)</td></tr>
        <tr style="background-color: #eaf2f8; font-weight: bold;"><td>Character Error Rate (CER)</td><td>{wer_stats['cer']:.1f}% ({wer_stats['char_errors']}/{wer_stats['ref_chars']} caratteri errati)</td></tr>
        <tr style="background-color: #eaf2f8; font-weight: bold;"><td>Word Accuracy (Lessicale)</td><td>{wer_stats['word_acc']:.1f}% (100% - WER)</td></tr>
        <tr><td>Totale Segmenti</td><td>{total_segments}</td></tr>
        <tr><td>Audio Indecifrabile</td><td>{indecifrabile_count} ({indecifrabile_perc:.1f}%)</td></tr>
        <tr><td>Trascrizioni Perfette (Frasi Identiche)</td><td>{perfect_count} su {valid_segments} analizzati ({perfect_perc:.1f}%)</td></tr>
        <tr><td>Parole Aggiunte (Manualmente)</td><td>{added_words}</td></tr>
        <tr><td>Parole Rimosse (Manualmente)</td><td>{removed_words}</td></tr>
    </table>
    
    <h3>Distribuzione Qualità Soggettiva (Scala 0-2)</h3>
    <table class="stats-table">
        <tr><th>Voto</th><th>Conteggio</th></tr>
        <tr><td>0 (Inesistente / indecifrabile)</td><td>{votes[0]}</td></tr>
        <tr><td>1 (Comprensibile con concentrazione)</td><td>{votes[1]}</td></tr>
        <tr><td>2 (Comprensibile senza sforzo)</td><td>{votes[2]}</td></tr>
    </table>
    </body></html>
    """
    
    pdf_buffer = BytesIO()
    pisa_status = pisa.CreatePDF(html_content, dest=pdf_buffer)
    return pdf_buffer.getvalue() if not pisa_status.err else None

def generate_pdf_report_denominazione(df_denom, exp_name, frames_dir, primary_model, primary_verdicts):
    """Genera un report PDF dettagliato per i test di denominazione con statistiche condizionali (Grounded Evaluation)"""
    total_stimoli = len(df_denom)
    ignored_count = len(df_denom[df_denom['Ignora'] == True])
    valid_df = df_denom[df_denom['Ignora'] != True]
    valid_count = len(valid_df)
    
    vlm_corr = len(valid_df[valid_df['Visione Corretta'] == True])
    asr_corr = len(valid_df[valid_df['Trascrizione Valida'] == True]) if 'Trascrizione Valida' in valid_df.columns else len(valid_df[valid_df.get('Trascrizione Corretta', False) == True])
    
    # Stimoli Off-Task (Chiacchiere / Conversazione fuori test)
    off_task_count = len(valid_df[valid_df.get('Off-Task', False) == True]) if 'Off-Task' in valid_df.columns else 0
    
    # Stimoli del caso ideale idonei al benchmark (stesse regole del report aggregato, vedi metrics.stimulus_record)
    ideal_stimuli = [s for s in stimulus_records(df_denom, exp_name) if s["eligible"] and s["is_ideal"]]
    evaluable_count = len(ideal_stimuli)

    vlm_acc = (vlm_corr / valid_count * 100) if valid_count > 0 else 0
    asr_acc = (asr_corr / valid_count * 100) if valid_count > 0 else 0

    vlm_err = len(valid_df[valid_df['Visione Errata'] == True])
    asr_err = valid_count - asr_corr

    # Matrice di Confusione Diagnostica del modello primario sul caso ideale (Deficit Detection: TP, TN, FP, FN).
    # I verdetti mancanti sono esclusi e contati a parte, come nella politica di intersezione del report aggregato.
    samples = build_samples(ideal_stimuli, [primary_model], lambda s, m: primary_verdicts.get(s["stim_num"]))
    missing_count = sum(1 for s in samples if s["pred"] is None)
    met = confusion_metrics(apply_missing_policy(samples, POLICY_INTERSECTION))
    tp, tn, fp, fn = met["tp"], met["tn"], met["fp"], met["fn"]
    sens_str = fmt_pct(met["sens"])
    spec_str = fmt_pct(met["spec"])
    prec_str = fmt_pct(met["prec"])
    diag_acc_str = fmt_pct(met["acc"])
    
    html_content = f"""
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        @page {{ margin: 0.8cm; }}
        body {{ font-family: Helvetica, sans-serif; background-color: white; color: black; font-size: 9px; line-height: 1.2; }}
        h1 {{ text-align: center; color: #2c3e50; font-size: 14px; margin-bottom: 5px; }}
        h2 {{ color: #34495e; font-size: 11px; border-bottom: 1px solid #bdc3c7; padding-bottom: 3px; margin-top: 15px; }}
        .stimolo-card {{ border: 1px solid #dcdde1; border-radius: 4px; margin-bottom: 8px; padding: 6px; background-color: #fcfcfc; }}
        .badge-corr {{ background-color: #d4edda; color: #155724; padding: 2px 5px; border-radius: 3px; font-weight: bold; }}
        .badge-err {{ background-color: #f8d7da; color: #721c24; padding: 2px 5px; border-radius: 3px; font-weight: bold; }}
        .badge-ign {{ background-color: #e2e3e5; color: #383d41; padding: 2px 5px; border-radius: 3px; font-style: italic; }}
        .badge-na {{ background-color: #fff3cd; color: #856404; padding: 2px 5px; border-radius: 3px; font-style: italic; }}
        .stats-table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 10px; }}
        .stats-table th, .stats-table td {{ border: 1px solid #dcdde1; padding: 5px; text-align: left; }}
        .stats-table th {{ background-color: #f1f2f6; font-weight: bold; }}
        .meta-line {{ color: #7f8c8d; font-size: 8px; margin-bottom: 4px; }}
    </style>
    </head>
    <body>
    <h1>Report Valutazione Test di Denominazione: {exp_name}</h1>
    <div class="meta-line" style="text-align: center;">Generato per la revisione clinica e scientifica (Valutazione Condizionale Grounded)</div>
    """
    
    for _, row in df_denom.iterrows():
        idx = row['#']
        timecode = f"[{row['Inizio']} -&gt; {row['Fine']}]"
        is_ign = row.get('Ignora', False)
        is_off = row.get('Off-Task', False)
        
        v_corr = row.get('Visione Corretta', False)
        v_err = row.get('Visione Errata', False)
        t_val = row.get('Trascrizione Valida', True)
        c_corr = row.get('Cognitivo Corretto', False)
        c_err = row.get('Cognitivo Errato', False)
        
        can_cog = v_corr and not v_err and not is_ign and t_val
        
        v_status = '<span class="badge-ign">IGNORATO (Schermata non valida)</span>' if is_ign else ('<span class="badge-corr">CORRETTO</span>' if v_corr else ('<span class="badge-err">ERRATO</span>' if v_err else 'Non valutato'))
        t_status = '<span class="badge-ign">IGNORATO</span>' if is_ign else ('<span class="badge-corr">VALIDA</span>' if t_val else '<span class="badge-err">NON VALIDA</span>')
        
        if is_ign:
            c_status = '<span class="badge-ign">IGNORATO</span>'
        elif is_off:
            c_status = '<span class="badge-ign">OFF-TASK (Chiacchiera / Fuori Test)</span>'
        elif not can_cog:
            c_status = '<span class="badge-na">N/A (Input a monte KO)</span>'
        else:
            c_status = '<span class="badge-corr">CORRETTO</span>' if c_corr else ('<span class="badge-err">ERRATO</span>' if c_err else 'Non valutato')
        
        asr_detail = row.get('Stato Trascrizione', '')
        
        html_content += f"""
        <div class="stimolo-card">
            <strong>Stimolo #{idx} {timecode}</strong> (Frame: {row['Frame Time']})<br/>
            <b>Oggetto VLM:</b> {row['Oggetto VLM']} | <b>Stato Vision:</b> {v_status}<br/>
            <b>Parlato Trascritto:</b> {row['Trascrizione Audio']} | <b>Stato ASR:</b> {t_status} <i>({asr_detail})</i><br/>
            <b>Verdetto LLM:</b> {row['Verdetto LLM']} | <b>Valutazione Cognitiva:</b> {c_status}
        """
        if row.get('Note Cliniche'):
            html_content += f"<br/><i>Note: {row['Note Cliniche']}</i>"
        html_content += "</div>"
        
    html_content += f"""
    <div style="page-break-before: always;"></div>
    <h2>Statistiche Scientifiche Test di Denominazione</h2>
    <table class="stats-table">
        <tr><th>Metrica</th><th>Conteggio</th><th>Percentuale</th></tr>
        <tr><td>Stimoli Totali Rilevati</td><td>{total_stimoli}</td><td>100.0%</td></tr>
        <tr><td>Stimoli Ignorati (Schermate non coerenti)</td><td>{ignored_count}</td><td>{(ignored_count/total_stimoli*100):.1f}%</td></tr>
        <tr><td>Stimoli Validi Analizzati (Immagini del Test)</td><td>{valid_count}</td><td>{(valid_count/total_stimoli*100):.1f}%</td></tr>
        <tr><td><b>Descrizioni Corrette Modello Visivo (VLM)</b></td><td>{vlm_corr} su {valid_count} descrizioni corrette</td><td><b>{vlm_acc:.1f}%</b></td></tr>
        <tr><td><b>Accuratezza Trascrizione Whisper (ASR)</b></td><td>{asr_corr} su {valid_count} conformi</td><td><b>{asr_acc:.1f}%</b></td></tr>
        <tr><td>Stimoli Off-Task (Chiacchiere / Non somministrati)</td><td>{off_task_count}</td><td>-</td></tr>
        <tr><td><b>Accuratezza Valutazione Cognitiva ({primary_model})</b><br/><small style='color:grey;'>Caso ideale: Visione e Trascrizione corrette a monte, audio decifrabile, task in corso e ground truth definito</small></td><td>{tp + tn} su {met['n']} valutabili</td><td><b>{diag_acc_str}</b></td></tr>
        <tr><td>Stimoli del caso ideale senza verdetto LLM (esclusi)</td><td>{missing_count} su {evaluable_count}</td><td>-</td></tr>
    </table>

    <h2>Matrice di Confusione Diagnostica - {primary_model}, caso ideale (Screening Deficit: TP, TN, FP, FN)</h2>
    <table class="stats-table">
        <tr><th>Metrica Diagnostica</th><th>Valore</th><th>Significato Clinico</th></tr>
        <tr><td><b>True Positive (TP)</b></td><td><b>{tp}</b></td><td>Il paziente ha sbagliato denominazione e il sistema se ne è accorto (Deficit Rilevato)</td></tr>
        <tr><td><b>True Negative (TN)</b></td><td><b>{tn}</b></td><td>Il paziente ha risposto correttamente e il sistema ha confermato Corretto</td></tr>
        <tr><td><b>False Positive (FP)</b></td><td><b>{fp}</b></td><td>Il sistema ha sollevato un errore ma il paziente non ha sbagliato (Falso Allarme)</td></tr>
        <tr><td><b>False Negative (FN)</b></td><td><b>{fn}</b></td><td>Il paziente ha sbagliato ma il sistema lo ha considerato Corretto (Deficit Mancato)</td></tr>
        <tr><td><b>Sensibilità / Recall</b></td><td>{sens_str}</td><td>Capacità di intercettare gli errori del paziente: TP / (TP + FN)</td></tr>
        <tr><td><b>Specificità</b></td><td>{spec_str}</td><td>Capacità di riconoscere le risposte corrette: TN / (TN + FP)</td></tr>
        <tr><td><b>Precisione (VPP)</b></td><td>{prec_str}</td><td>Affidabilità delle segnalazioni di errore: TP / (TP + FP)</td></tr>
        <tr><td><b>Accuratezza Diagnostica</b></td><td><b>{diag_acc_str}</b></td><td>Percentuale totale di diagnosi concordi: (TP + TN) / Totale</td></tr>
    </table>

    <h2>Analisi Errori a Monte (Error Cascading)</h2>
    <table class="stats-table">
        <tr><th>Tipologia Errore</th><th>Occorrenze</th><th>Impatto sul Test Cognitivo</th></tr>
        <tr><td>Errori Visione (VLM)</td><td>{vlm_err}</td><td>Compromette identificazione dello stimolo visivo</td></tr>
        <tr><td>Errori Trascrizione (Whisper)</td><td>{asr_err}</td><td>Compromette identificazione della risposta vocale</td></tr>
        <tr><td>Stimoli Esclusi dal Caso Ideale</td><td>{valid_count - evaluable_count}</td><td>{off_task_count} per conversazione off-task, gli altri per input compromessi a monte, audio indecifrabile o ground truth mancante</td></tr>
    </table>
    </body></html>
    """
    
    pdf_buffer = BytesIO()
    pisa_status = pisa.CreatePDF(html_content, dest=pdf_buffer)
    return pdf_buffer.getvalue() if not pisa_status.err else None

# ==========================================
# MAIN APPLICATION
# ==========================================

def main():
    st.title("📝 Medical Video & Audio Annotator")
    st.caption("Strumento clinico e scientifico per valutare la trascrizione Whisper, l'analisi visiva (VLM) e la valutazione cognitiva.")
    
    experiments = load_experiments()
    if not experiments:
        st.warning("Nessun esperimento trovato nella cartella `experiments`.")
        return
        
    exp_name = st.sidebar.selectbox("Seleziona Esperimento", [""] + experiments)
    
    if not exp_name:
        st.info("👈 Seleziona un esperimento dalla barra laterale per iniziare la revisione.")
        return
        
    state = load_state(exp_name)
    if not state or "segments" not in state:
        st.error("Dati dell'esperimento non validi o mancanti (nessun segmento trovato in `state.json`).")
        return
        
    has_vision = bool(state.get("vision_timeline"))
    
    # Organizzazione a Tabs
    if has_vision:
        tab_audio, tab_denom = st.tabs(["🎙️ Trascrizione Whisper (Audio)", "🖼️ & 🧠 Valutazione Denominazione (Vision & Cognitivo)"])
    else:
        tab_audio = st.container()
        tab_denom = None

    # ==========================================
    # TAB 1: TRASCRIZIONE AUDIO
    # ==========================================
    with tab_audio:
        st.subheader("Video / Audio Player")
        video_path = state.get("video_path")
        if video_path and os.path.exists(video_path):
            st.video(video_path)
        else:
            audio_path = state.get("audio_path")
            if audio_path and os.path.exists(audio_path):
                st.audio(audio_path)
            else:
                st.warning("Nessun file multimediale (video/audio) trovato per questo esperimento.")

        st.markdown("---")
        st.subheader("Tabella Annotazioni Audio")
        
        df_audio = get_audio_df(exp_name, state)
        
        with st.form(key=f"form_audio_{exp_name}"):
            edited_audio_df = st.data_editor(
                df_audio,
                column_config={
                    "Inizio": st.column_config.TextColumn(disabled=True),
                    "Fine": st.column_config.TextColumn(disabled=True),
                    "Testo": st.column_config.TextColumn(disabled=True, width="large"),
                    "Voto 0": st.column_config.CheckboxColumn("0", default=False, help="0 - Audio inesistente o impossibile da decifrare"),
                    "Voto 1": st.column_config.CheckboxColumn("1", default=False, help="1 - Per capire devo concentrarmi (audio rovinato, anche solo in parte)"),
                    "Voto 2": st.column_config.CheckboxColumn("2", default=False, help="2 - Capisco anche ascoltando rilassato, senza sforzo"),
                    "Ground Truth": st.column_config.TextColumn("Ground Truth", width="large")
                },
                hide_index=True,
                width="stretch",
                height=500,
                key=f"editor_audio_{exp_name}"
            )
            
            col_save1, col_save2 = st.columns([1.5, 2.5])
            with col_save1:
                saved = st.form_submit_button("💾 Salva Trascrizioni nella cartella", type="primary", width="stretch")
            with col_save2:
                st.caption("💡 Puoi annotare e spuntare i voti anche a **schermo intero** senza refresh. Premi **Salva Trascrizioni** quando hai completato la sessione per registrare le modifiche su disco.")

        if saved:
            # Sanifica selezioni multiple involontarie sulla stessa riga (mantiene il voto più alto)
            for r_idx in range(len(edited_audio_df)):
                v_true = [v for v in range(3) if bool(edited_audio_df.at[r_idx, f"Voto {v}"]) is True]
                if len(v_true) > 1:
                    max_v = max(v_true)
                    for v in v_true:
                        if v != max_v:
                            edited_audio_df.at[r_idx, f"Voto {v}"] = False

            st.session_state[f"df_audio_{exp_name}"] = edited_audio_df
            csv_path = os.path.join(EXPERIMENTS_DIR, exp_name, "annotazioni.csv")
            edited_audio_df.to_csv(csv_path, index=False)
            st.success(f"Salvato in `experiments/{exp_name}/annotazioni.csv`")
            st.toast("Trascrizioni audio salvate con successo!", icon="💾")
            st.rerun()

        current_audio_df = st.session_state[f"df_audio_{exp_name}"]

        st.markdown("---")
        st.subheader("🎯 Metriche Scientifiche ASR (WER / CER)")
        st.caption("Calcolate sui segmenti con voto 1 o 2 e Ground Truth non vuoto, con le stesse regole del report aggregato: i segmenti non ancora votati non entrano nel calcolo.")
        valid_pairs = asr_pairs(current_audio_df)
        wer_res = compute_wer_cer_corpus(valid_pairs)
        n_val_pairs = len(valid_pairs)
        perf_cnt = sum(1 for r, h in valid_pairs if normalize_text_for_asr(r) == normalize_text_for_asr(h) and r)
        perf_perc = (perf_cnt / n_val_pairs * 100) if n_val_pairs > 0 else 0.0

        col_w1, col_w2, col_w3, col_w4 = st.columns(4)
        with col_w1:
            st.metric("Word Error Rate (WER)", f"{wer_res['wer']:.1f}%", f"{wer_res['word_errors']}/{wer_res['ref_words']} errori (S+D+I)")
        with col_w2:
            st.metric("Character Error Rate (CER)", f"{wer_res['cer']:.1f}%", f"{wer_res['char_errors']}/{wer_res['ref_chars']} errori fonetici")
        with col_w3:
            st.metric("Word Accuracy (Lessicale)", f"{wer_res['word_acc']:.1f}%", f"Fedeltà globale (100% - WER)")
        with col_w4:
            st.metric("Match Perfetto (Segmenti)", f"{perf_perc:.1f}%", f"{perf_cnt}/{n_val_pairs} segmenti conformi al 100%")

        st.markdown("---")
        st.subheader("🔍 Revisioni Effettuate")
        
        diffs_found = False
        for i, row in current_audio_df.iterrows():
            original_text = str(row['Testo']).strip()
            ground_truth = str(row['Ground Truth']).strip()
            
            if row.get('Voto 0') == True:
                diffs_found = True
                time_range = f"[{row['Inizio']} -> {row['Fine']}]"
                st.markdown(f"**{time_range}**")
                st.markdown(f"🔇 <span style='color:grey'>*Audio Indecifrabile - Nessun testo valido.*</span>", unsafe_allow_html=True)
                continue
                
            if original_text != ground_truth:
                diffs_found = True
                diff_html = get_diff_html(original_text, ground_truth)
                time_range = f"[{row['Inizio']} -> {row['Fine']}]"
                st.markdown(f"**{time_range}**")
                st.markdown(f"{diff_html}", unsafe_allow_html=True)
                
        if not diffs_found:
            st.info("Nessuna modifica apportata al testo originale finora.")

        st.markdown("---")
        col_btn2, col_btn3 = st.columns(2)
        
        with col_btn2:
            csv_data = current_audio_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Scarica CSV Audio",
                data=csv_data,
                file_name=f"{exp_name}_annotazioni.csv",
                mime="text/csv",
                width="stretch",
                key=f"dl_audio_csv_{exp_name}"
            )

        with col_btn3:
            if pisa is None:
                st.warning("Per il PDF, esegui: `pip install xhtml2pdf`")
            else:
                if st.button("📄 Prepara PDF Audio", width="stretch", key=f"prep_audio_pdf_{exp_name}"):
                    with st.spinner("Generazione PDF in corso..."):
                        st.session_state[f"pdf_audio_{exp_name}"] = generate_pdf_report_audio(current_audio_df, exp_name)
                
                if st.session_state.get(f"pdf_audio_{exp_name}"):
                    st.download_button(
                        label="📥 Scarica PDF Audio",
                        data=st.session_state[f"pdf_audio_{exp_name}"],
                        file_name=f"{exp_name}_report_revisioni_audio.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key=f"dl_audio_pdf_{exp_name}"
                    )

    # ==========================================
    # TAB 2: VALUTAZIONE TEST DI DENOMINAZIONE
    # ==========================================
    if has_vision and tab_denom is not None:
        with tab_denom:
            st.subheader("🖼️ & 🧠 Revisione Stimoli Visivi e Valutazione Cognitiva")
            st.markdown("Valuta il modello Vision (VLM) per ogni stimolo e l'analisi neuro-cognitiva (LLM) quando la visione e la trascrizione sono corrette a monte.")
            
            vision_timeline = state.get("vision_timeline", [])
            segments = state.get("segments", [])
            video_path = state.get("video_path")
            
            # Estrazione e cache frames
            frames_dir = extract_and_cache_frames(exp_name, video_path, vision_timeline)
            
            # Carica df_audio per allineamento della validità ASR
            df_audio = get_audio_df(exp_name, state)
            paired_items = pair_stimuli_with_audio(vision_timeline, segments, df_audio)
            
            # Carica tutte le valutazioni disponibili per questo esperimento (multi-modello)
            all_evals = load_all_evaluations(exp_name, state)
            primary_model = None
            for m_k in all_evals.keys():
                if "qwen3.8" in m_k.lower():
                    primary_model = m_k
                    break
            if not primary_model:
                primary_model = list(all_evals.keys())[0] if all_evals else "LLM"
            primary_report = all_evals.get(primary_model, state.get("evaluation_report", ""))
            models_verdicts = {m: parse_llm_verdicts(rep) for m, rep in all_evals.items()}
            llm_verdicts = models_verdicts.get(primary_model, parse_llm_verdicts(primary_report))
            
            # Inizializza dataframe per denominazione con backup preventivo
            denom_csv_path = os.path.join(EXPERIMENTS_DIR, exp_name, "annotazioni_denominazione.csv")
            if os.path.exists(denom_csv_path):
                denom_bak = denom_csv_path + ".bak"
                if not os.path.exists(denom_bak):
                    try:
                        shutil.copy2(denom_csv_path, denom_bak)
                    except Exception:
                        pass
            
            if f"df_denom_{exp_name}" not in st.session_state:
                if os.path.exists(denom_csv_path):
                    try:
                        df_denom = pd.read_csv(denom_csv_path)
                        st.session_state[f"df_denom_{exp_name}"] = df_denom
                        st.toast("Annotazioni denominazione caricate!")
                    except Exception as e:
                        st.error(f"Errore caricamento annotazioni denominazione: {e}")
                else:
                    df_denom_data = []
                    for idx, p in enumerate(paired_items):
                        num = p["item_number"]
                        v_verdict = llm_verdicts.get(num, "Non disponibile")
                        df_denom_data.append({
                            "#": num,
                            "Inizio": format_time(p["t_start"]),
                            "Fine": format_time(p["t_end"]),
                            "Frame Time": f"{p['frame_time']:.2f}s",
                            "Oggetto VLM": p["description"],
                            "Visione Corretta": False,
                            "Visione Errata": False,
                            "Ignora": False,
                            "Qualita Audio": p.get("audio_vote", 2),
                            "Trascrizione Audio": p["speech"],
                            "Trascrizione Valida": p["is_audio_valid"],
                            "Stato Trascrizione": p["audio_status"],
                            "Verdetto LLM": v_verdict,
                            "Cognitivo Corretto": False,
                            "Cognitivo Errato": False,
                            "Off-Task": False,
                            "Note Cliniche": ""
                        })
                    st.session_state[f"df_denom_{exp_name}"] = pd.DataFrame(df_denom_data)

            df_denom = st.session_state[f"df_denom_{exp_name}"]
            if 'Off-Task' not in df_denom.columns:
                df_denom['Off-Task'] = False
                
            if 'Paziente Corretto' not in df_denom.columns:
                df_denom['Paziente Corretto'] = False
            if 'Paziente Errato' not in df_denom.columns:
                df_denom['Paziente Errato'] = False
            if 'Qualita Audio' not in df_denom.columns:
                df_denom['Qualita Audio'] = 2
                
            # Derivazione/Sincronizzazione Spunte Paziente (Ground Truth Clinico) dai dati pregressi se non ancora impostate
            for idx, r in df_denom.iterrows():
                p_corr = bool(r.get('Paziente Corretto', False))
                p_err = bool(r.get('Paziente Errato', False))
                if not p_corr and not p_err:
                    gt_val = str(r.get('Esito Paziente Reale', '')).strip().lower()
                    if gt_val == "corretto":
                        df_denom.at[idx, 'Paziente Corretto'] = True
                    elif gt_val == "errato":
                        df_denom.at[idx, 'Paziente Errato'] = True
                    else:
                        v = normalize_verdict(r.get('Verdetto LLM'))
                        c_ok = bool(r.get('Cognitivo Corretto', False))
                        c_ko = bool(r.get('Cognitivo Errato', False))
                        if c_ok:
                            if v == "Corretto":
                                df_denom.at[idx, 'Paziente Corretto'] = True
                            elif v == "Errato":
                                df_denom.at[idx, 'Paziente Errato'] = True
                        elif c_ko:
                            if v == "Corretto":
                                df_denom.at[idx, 'Paziente Errato'] = True
                            elif v == "Errato":
                                df_denom.at[idx, 'Paziente Corretto'] = True
                                
            # Sincronizza sempre la colonna Esito Paziente Reale
            # Assicura tipo stringa per Note Cliniche per evitare warning di dtype pandas
            if 'Note Cliniche' in df_denom.columns:
                df_denom['Note Cliniche'] = df_denom['Note Cliniche'].fillna('').astype(str)
                
            for idx, r in df_denom.iterrows():
                if bool(r.get('Paziente Corretto', False)):
                    df_denom.at[idx, 'Esito Paziente Reale'] = "Corretto"
                elif bool(r.get('Paziente Errato', False)):
                    df_denom.at[idx, 'Esito Paziente Reale'] = "Errato"
                else:
                    df_denom.at[idx, 'Esito Paziente Reale'] = ""
            
            # Sincronizza sempre la validità ASR e Qualità Audio dinamica da df_audio
            for idx, p in enumerate(paired_items):
                if idx < len(df_denom):
                    df_denom.at[idx, 'Trascrizione Valida'] = p["is_audio_valid"]
                    df_denom.at[idx, 'Stato Trascrizione'] = p["audio_status"]
                    df_denom.at[idx, 'Qualita Audio'] = p.get("audio_vote", 2)

            # Sincronizza dinamicamente i verdetti per ciascun modello presente
            for m_name, m_dict in models_verdicts.items():
                if m_name != primary_model:
                    col_m_name = f"Verdetto {m_name}"
                    for i_r, r_item in df_denom.iterrows():
                        num_s = int(r_item['#'])
                        df_denom.at[i_r, col_m_name] = m_dict.get(num_s, "N/D")
                else:
                    # Sempre riallineata al report del modello primario: un valore rimasto da un primario precedente
                    # falserebbe "Cognitivo Corretto/Errato" e il PDF
                    for i_r, r_item in df_denom.iterrows():
                        num_s = int(r_item['#'])
                        df_denom.at[i_r, 'Verdetto LLM'] = m_dict.get(num_s, "Non disponibile")

            # Ricalcola "Cognitivo Corretto/Errato" dal verdetto del primario appena riallineato
            for i_r in df_denom.index:
                esito = df_denom.at[i_r, 'Esito Paziente Reale']
                llm_ok = normalize_verdict(df_denom.at[i_r, 'Verdetto LLM']) == esito
                df_denom.at[i_r, 'Cognitivo Corretto'] = bool(esito) and llm_ok
                df_denom.at[i_r, 'Cognitivo Errato'] = bool(esito) and not llm_ok

            # Box Importazione Rapida da Chat Web (Gemini / Claude / ChatGPT)
            with st.expander("📥 Importa Risposta LLM da Chat Web (Gemini, Claude, ChatGPT...)", expanded=False):
                st.caption("Copia il prompt compilato con le coppie stimolo-audio, incollalo nell'interfaccia web di Gemini o di un altro modello, e incolla qui sotto la tabella delle risposte:")
                imp_c1, imp_c2 = st.columns([1, 1])
                with imp_c1:
                    preset_models = ["gemini-3.8-flash", "gemini-2.5-pro", "gemini-2.5-flash", "gpt-4o", "claude-3.7-sonnet", "qwen3.8-27b (none)", "qwen3.8-27b (medium)", "qwen3.8-27b (high)", "Altro / Personalizzato..."]
                    sel_preset = st.selectbox("Modello esterno", preset_models, key=f"ant_imp_preset_{exp_name}")
                with imp_c2:
                    if sel_preset == "Altro / Personalizzato...":
                        imp_name = st.text_input("Nome Modello", placeholder="Es. mistral-large", key=f"ant_imp_custom_{exp_name}").strip()
                    else:
                        imp_name = sel_preset
                
                imp_report_text = st.text_area("Risposta / Tabella Markdown dell'LLM:", height=160, placeholder="Incolla qui la tabella markdown restituita dal modello...", key=f"ant_imp_text_{exp_name}")
                if st.button("💾 Salva e Integra Modello in Annotator", type="primary", key=f"btn_save_imp_ant_{exp_name}"):
                    if not imp_name:
                        st.error("Inserisci il nome del modello.")
                    elif not imp_report_text.strip():
                        st.error("Incolla il testo prima di salvare.")
                    else:
                        detected_verdicts = parse_llm_verdicts(imp_report_text)
                        if not detected_verdicts:
                            st.error("⚠️ Nessun verdetto rilevato nel testo incollato! Sembra che tu abbia incollato il prompt (le istruzioni per l'LLM) oppure del testo senza tabella markdown. Assicurati di copiare la tabella di risposta generata da Gemini (es. '| Stimolo # | ... | Verdetto |').")
                        else:
                            eval_dir = os.path.join(EXPERIMENTS_DIR, exp_name, "evaluations")
                            os.makedirs(eval_dir, exist_ok=True)
                            with open(os.path.join(eval_dir, f"{imp_name}.txt"), "w", encoding="utf-8") as f_ev_w:
                                f_ev_w.write(imp_report_text.strip())
                            
                            state_path = os.path.join(EXPERIMENTS_DIR, exp_name, "state.json")
                            if os.path.exists(state_path):
                                try:
                                    with open(state_path, "r", encoding="utf-8") as f_st_r:
                                        s_obj = json.load(f_st_r)
                                    if "evaluation_reports" not in s_obj or not isinstance(s_obj["evaluation_reports"], dict):
                                        s_obj["evaluation_reports"] = {}
                                    s_obj["evaluation_reports"][imp_name] = imp_report_text.strip()
                                    with open(state_path, "w", encoding="utf-8") as f_st_w:
                                        json.dump(s_obj, f_st_w, indent=4)
                                except Exception:
                                    pass
                            
                            # Aggiorna anche immediatamente il CSV su disco con la nuova colonna
                            if os.path.exists(denom_csv_path):
                                try:
                                    df_to_save = pd.read_csv(denom_csv_path)
                                    col_m_name = f"Verdetto {imp_name}" if imp_name != primary_model else "Verdetto LLM"
                                    for idx_r, r_it in df_to_save.iterrows():
                                        num_s = int(r_it['#'])
                                        if num_s in detected_verdicts:
                                            df_to_save.at[idx_r, col_m_name] = detected_verdicts[num_s]
                                    df_to_save.to_csv(denom_csv_path, index=False)
                                except Exception:
                                    pass
                                    
                            st.success(f"Report di '{imp_name}' integrato con successo! Rilevati {len(detected_verdicts)} verdetti.")
                            st.session_state.pop(f"df_denom_{exp_name}", None)
                            st.session_state.pop(f"editor_denom_{exp_name}", None)
                            st.rerun()

            # Live Metrics Summary
            total_s = len(df_denom)
            ignored_s = len(df_denom[df_denom['Ignora'] == True])
            valid_s = total_s - ignored_s
            
            v_corr_count = len(df_denom[(df_denom['Visione Corretta'] == True) & (df_denom['Ignora'] != True)])
            t_corr_count = len(df_denom[(df_denom['Trascrizione Valida'] == True) & (df_denom['Ignora'] != True)])
            off_task_count = len(df_denom[(df_denom['Off-Task'] == True) & (df_denom['Ignora'] != True)])
            
            # Stimoli idonei al benchmark LLM, con le stesse regole del report aggregato (vedi metrics.stimulus_record)
            eligible_stims = [s for s in stimulus_records(df_denom, exp_name) if s["eligible"]]
            bench_models = sorted(all_evals.keys(), key=model_sort_key)
            raw_bench_samples = build_samples(eligible_stims, bench_models, lambda s, m: models_verdicts.get(m, {}).get(s["stim_num"]))

            # Accuratezza cognitiva del modello primario sul caso ideale (verdetti mancanti esclusi e contati a parte)
            primary_ideal = [s for s in raw_bench_samples if s["model"] == primary_model and s["is_ideal"]]
            primary_missing = sum(1 for s in primary_ideal if s["pred"] is None)
            primary_met = confusion_metrics(apply_missing_policy(primary_ideal, POLICY_INTERSECTION))

            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.metric("Stimoli Totali", f"{total_s}", f"{ignored_s} ignorati")
            with col_m2:
                v_perc = (v_corr_count / valid_s * 100) if valid_s > 0 else 0
                st.metric("Accuratezza Visione (VLM)", f"{v_perc:.1f}%", f"{v_corr_count}/{valid_s} descrizioni corrette")
            with col_m3:
                t_perc = (t_corr_count / valid_s * 100) if valid_s > 0 else 0
                st.metric("Accuratezza Trascrizione (ASR)", f"{t_perc:.1f}%", f"{t_corr_count}/{valid_s} validi")
            with col_m4:
                st.metric(
                    f"Acc. Cognitiva ({primary_model})",
                    fmt_pct(primary_met["acc"]),
                    f"{primary_met['tp'] + primary_met['tn']}/{primary_met['n']} caso ideale ({primary_missing} senza verdetto, {off_task_count} off-task)"
                )

            # Benchmark Comparativo & Matrice di Confusione Diagnostica (TP, TN, FP, FN), stesse regole del report aggregato
            if len(all_evals) >= 1:
                with st.expander(f"🎯 Matrice di Confusione & Benchmark Diagnostico LLM ({len(all_evals)} {'modello' if len(all_evals) == 1 else 'modelli'} rilevati)", expanded=True):
                    cond_choice = st.radio(
                        "Condizione di analisi:",
                        list(CONDITION_FILTERS.keys()),
                        horizontal=True,
                        key=f"bench_cond_choice_{exp_name}"
                    )
                    bench_policy = st.radio(
                        "Verdetti mancanti o non interpretabili:",
                        [POLICY_INTERSECTION, POLICY_WORST_CASE],
                        horizontal=True,
                        key=f"bench_policy_{exp_name}"
                    )
                    cond_filter = CONDITION_FILTERS[cond_choice]
                    raw_cond = [s for s in raw_bench_samples if cond_filter(s)]
                    bench_data = metrics_table_rows(bench_models, raw_cond, apply_missing_policy(raw_cond, bench_policy))
                    st.dataframe(pd.DataFrame(bench_data), hide_index=True, width="stretch")
                    st.caption(
                        "**Legenda Diagnostica Clinica (Deficit Detection):**\n"
                        "- **True Positive (TP)**: Paziente ha sbagliato denominazione e il sistema se ne è accorto (*Deficit Rilevato*).\n"
                        "- **False Positive (FP)**: Il sistema ha sollevato un errore ma il paziente non ha sbagliato (*Falso Allarme*).\n"
                        "- **True Negative (TN)**: Paziente ha risposto correttamente e il sistema lo ha confermato.\n"
                        "- **False Negative (FN)**: Paziente ha sbagliato ma il sistema lo ha considerato corretto (*Deficit Mancato*).\n"
                        "- **Sensibilità / Recall**: $TP / (TP + FN)$ (Capacità di intercettare gli errori del paziente).\n"
                        "- **Specificità**: $TN / (TN + FP)$ (Capacità di riconoscere le risposte corrette senza falsi allarmi).\n"
                        "- **Verdetti validi**: verdetti interpretabili restituiti dal modello sugli stimoli idonei, prima della politica sui mancanti."
                    )

            st.markdown("---")

            # Selettore modalità di visualizzazione
            view_mode = st.radio("Modalità di Visualizzazione", ["🃏 Schede Dettagliate con Immagini Stimolo", "📊 Tabella Interattiva (Data Editor)"], horizontal=True)

            if view_mode == "🃏 Schede Dettagliate con Immagini Stimolo":
                sel_key = f"sel_stim_{exp_name}"
                if sel_key not in st.session_state or st.session_state[sel_key] >= len(df_denom):
                    st.session_state[sel_key] = 0

                # Callback di navigazione per evitare desincronizzazioni di stato con la selectbox
                def go_prev():
                    st.session_state[sel_key] = max(0, st.session_state[sel_key] - 1)

                def go_next():
                    st.session_state[sel_key] = min(len(df_denom) - 1, st.session_state[sel_key] + 1)

                def save_and_next():
                    df_denom.to_csv(denom_csv_path, index=False)
                    if st.session_state[sel_key] < len(df_denom) - 1:
                        st.session_state[sel_key] += 1

                # Navigazione rapida con pulsanti Precedente / Successivo
                col_nav1, col_nav2, col_nav3 = st.columns([1.2, 4, 1.2])
                
                with col_nav1:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    st.button("⬅️ Precedente", width="stretch", disabled=(st.session_state[sel_key] == 0), on_click=go_prev, key=f"btn_prev_top_{exp_name}")

                with col_nav3:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    st.button("Successivo ➡️", width="stretch", disabled=(st.session_state[sel_key] >= len(df_denom) - 1), on_click=go_next, key=f"btn_next_top_{exp_name}")

                with col_nav2:
                    selected_stimolo_idx = st.selectbox(
                        f"Seleziona Stimolo ({st.session_state[sel_key]+1}/{len(df_denom)})",
                        range(len(df_denom)),
                        key=sel_key,
                        format_func=lambda i: f"#{df_denom.iloc[i]['#']} [{df_denom.iloc[i]['Inizio']} -> {df_denom.iloc[i]['Fine']}] - {df_denom.iloc[i]['Oggetto VLM'][:40]}..."
                    )

                selected_stimolo_idx = st.session_state[sel_key]
                row = df_denom.iloc[selected_stimolo_idx]
                idx = int(row['#'])
                
                # Card Stimolo
                st.markdown(f"### 📍 Stimolo #{idx} &nbsp; `[{row['Inizio']} -> {row['Fine']}]` &nbsp; <small style='color:grey;'>Frame al tempo: {row['Frame Time']}</small>", unsafe_allow_html=True)
                
                col_img, col_annot = st.columns([1, 1.3])
                
                with col_img:
                    frame_path = os.path.join(frames_dir, f"frame_{idx}.jpg")
                    if os.path.exists(frame_path):
                        st.image(frame_path, caption=f"Foto Stimolo #{idx} (Frame al sec {row['Frame Time']})", width="stretch")
                    else:
                        st.warning(f"Immagine frame non disponibile: `{frame_path}`")
                        
                with col_annot:
                    # 1. Valutazione Visione (Sempre Attiva)
                    st.markdown("#### 1. Modello Visivo (VLM)")
                    st.info(f"**Descrizione VLM:** {row['Oggetto VLM']}")
                    
                    v_col1, v_col2, v_col3 = st.columns(3)
                    with v_col1:
                        new_v_corr = st.checkbox("Visione Corretta", value=bool(row['Visione Corretta']), key=f"v_corr_{exp_name}_{idx}")
                    with v_col2:
                        new_v_err = st.checkbox("Visione Errata", value=bool(row['Visione Errata']), key=f"v_err_{exp_name}_{idx}")
                    with v_col3:
                        new_ign = st.checkbox("Ignora Stimolo", value=bool(row['Ignora']), help="Schermata di transizione, setup o non pertinente al test", key=f"v_ign_{exp_name}_{idx}")
                        
                    # 2. Verifica Trascrizione Whisper a monte
                    st.markdown("#### 2. Trascrizione Audio Paziente (ASR)")
                    is_asr_val = bool(row['Trascrizione Valida'])
                    if is_asr_val:
                        st.success(f"**Trascrizione:** \"{row['Trascrizione Audio']}\" &nbsp; *(ASR OK - {row['Stato Trascrizione']})*")
                    else:
                        st.error(f"**Trascrizione:** \"{row['Trascrizione Audio']}\" &nbsp; *(ASR Non Valido - {row['Stato Trascrizione']})*")
                        st.caption("💡 Se il testo o il voto audio non sono corretti, modificali nel **Tab 1**.")

                    # 3. Valutazione Risposta Paziente (Ground Truth Clinico)
                    st.markdown("#### 3. Risposta Paziente (Ground Truth Clinico)")
                    st.caption("Indica se il paziente ha risposto correttamente o errato. Il sistema valuterà **automaticamente** la precisione degli LLM:")
                    
                    q_audio = int(row.get('Qualita Audio', 2))
                    is_voto_0 = (q_audio == 0) or ("Voto 0" in str(row.get('Stato Trascrizione', '')))
                    # Abilitato per tutti gli stimoli in Real World (Qualità 1+2), bloccato solo se Ignorato o Voto 0 (indecifrabile)
                    is_cog_enabled = (not new_ign and not is_voto_0)
                    
                    p_col1, p_col2, p_col3 = st.columns(3)
                    with p_col1:
                        new_paz_corr = st.checkbox("Paziente Corretto", value=bool(row.get('Paziente Corretto', False)), disabled=(not is_cog_enabled), key=f"paz_corr_{exp_name}_{idx}", help="Il paziente ha denominato correttamente lo stimolo")
                    with p_col2:
                        new_paz_err = st.checkbox("Paziente Errato", value=bool(row.get('Paziente Errato', False)), disabled=(not is_cog_enabled), key=f"paz_err_{exp_name}_{idx}", help="Il paziente ha sbagliato la denominazione o ha omesso la risposta")
                    with p_col3:
                        new_c_off = st.checkbox("🗣️ Off-Task / Chiacchiera", value=bool(row.get('Off-Task', False)), help="Seleziona se il paziente/medico stanno parlando d'altro e non hanno svolto il test di denominazione", key=f"c_off_{exp_name}_{idx}")

                    paz_status = "Corretto" if new_paz_corr else ("Errato" if new_paz_err else "")

                    # Riscontro Automatico dei Modelli LLM
                    st.markdown("##### 🤖 Valutazione Automatica Modelli LLM")
                    if len(all_evals) > 1:
                        cols_m = st.columns(len(all_evals))
                        for col_idx, (m_name, _) in enumerate(all_evals.items()):
                            with cols_m[col_idx]:
                                v_m = normalize_verdict(models_verdicts.get(m_name, {}).get(idx, row.get('Verdetto LLM') if m_name == primary_model else None))
                                v_color = {"Corretto": "#1b873f", "Errato": "#d93025"}.get(v_m, "#888888")
                                v_badge = f"<span style='color: {v_color}; font-weight: bold;'>{v_m or 'N/D'}</span>"
                                st.markdown(f"**{m_name}**<br/>Verdetto: {v_badge}", unsafe_allow_html=True)
                                if paz_status and is_cog_enabled and not new_c_off:
                                    if v_m is None:
                                        st.caption("➖ **Nessun verdetto** (escluso dal confronto)")
                                    elif v_m == paz_status:
                                        st.caption("✅ **LLM OK** (Giudizio corretto)")
                                    else:
                                        st.caption("❌ **LLM KO** (Giudizio errato)")
                    else:
                        v_prim = normalize_verdict(models_verdicts.get(primary_model, {}).get(idx, row.get('Verdetto LLM')))
                        v_color = {"Corretto": "#1b873f", "Errato": "#d93025"}.get(v_prim, "#888888")
                        v_badge = f"<span style='color: {v_color}; font-weight: bold;'>{v_prim or 'N/D'}</span>"
                        st.markdown(f"**{primary_model}** &nbsp; Verdetto: {v_badge}", unsafe_allow_html=True)
                        if paz_status and is_cog_enabled and not new_c_off:
                            if v_prim is None:
                                st.info("➖ **Nessun verdetto:** il modello non ha restituito un verdetto per questo stimolo (escluso dal confronto).")
                            elif v_prim == paz_status:
                                st.success("✅ **LLM OK:** Il modello ha giudicato correttamente la risposta del paziente.")
                            else:
                                st.error("❌ **LLM KO:** Il modello ha sbagliato a giudicare la risposta del paziente.")

                    if not new_ign:
                        if is_voto_0:
                            st.error("🔇 **Audio Indecifrabile (Voto 0):** Impossibile valutare la risposta del paziente (stimolo escluso dal benchmark).")
                        elif new_c_off:
                            st.info("🗣️ **Off-Task:** Lo stimolo è riconosciuto ma l'interazione è fuori test (escluso dal benchmark cognitivo).")
                        elif new_v_corr and is_asr_val:
                            st.success(f"🌟 **Ideal case:** Input a monte integri (Visione e ASR corretti) — Audio Qualità {q_audio}")
                        else:
                            reasons = []
                            if not new_v_corr:
                                reasons.append("Visione VLM non corretta")
                            if not is_asr_val:
                                reasons.append(f"Trascrizione Whisper non perfetta ({row['Stato Trascrizione']})")
                            st.warning(f"⚠️ **Real world (1+2):** Stress-test con errori a monte ({' e '.join(reasons)}) — Audio Qualità {q_audio}")
                    else:
                        st.info("🚫 **Schermata Ignorata:** Valutazione cognitiva non applicabile.")

                    new_note = st.text_input("Note Cliniche / Osservazioni", value=str(row['Note Cliniche']) if pd.notna(row['Note Cliniche']) else "", key=f"note_{exp_name}_{idx}")

                    # Calcolo automatico di Cognitivo Corretto / Cognitivo Errato per il modello primario (preservazione dati e PDF)
                    auto_c_corr = False
                    auto_c_err = False
                    if paz_status and is_cog_enabled and not new_c_off:
                        if normalize_verdict(row.get('Verdetto LLM')) == paz_status:
                            auto_c_corr = True
                        else:
                            auto_c_err = True

                    # Aggiornamento in-memory dataframe
                    df_denom.at[selected_stimolo_idx, 'Visione Corretta'] = new_v_corr
                    df_denom.at[selected_stimolo_idx, 'Visione Errata'] = new_v_err
                    df_denom.at[selected_stimolo_idx, 'Ignora'] = new_ign
                    df_denom.at[selected_stimolo_idx, 'Paziente Corretto'] = new_paz_corr
                    df_denom.at[selected_stimolo_idx, 'Paziente Errato'] = new_paz_err
                    df_denom.at[selected_stimolo_idx, 'Esito Paziente Reale'] = paz_status
                    df_denom.at[selected_stimolo_idx, 'Cognitivo Corretto'] = auto_c_corr
                    df_denom.at[selected_stimolo_idx, 'Cognitivo Errato'] = auto_c_err
                    df_denom.at[selected_stimolo_idx, 'Off-Task'] = new_c_off
                    df_denom.at[selected_stimolo_idx, 'Note Cliniche'] = new_note
                    
                    # Salva anche le colonne per gli altri modelli se presenti
                    for m_name in all_evals.keys():
                        if m_name != primary_model:
                            df_denom.at[selected_stimolo_idx, f"Verdetto {m_name}"] = models_verdicts.get(m_name, {}).get(idx, "")
                            
                    st.session_state[f"df_denom_{exp_name}"] = df_denom

                # Barra di navigazione e salvataggio rapido a fondo scheda
                st.markdown("<hr style='margin: 15px 0;'/>", unsafe_allow_html=True)
                col_b_prev, col_b_save, col_b_next = st.columns([1.5, 2, 1.5])
                with col_b_prev:
                    st.button("⬅️ Precedente", width="stretch", disabled=(st.session_state[sel_key] == 0), on_click=go_prev, key=f"btn_prev_bot_{exp_name}")
                with col_b_save:
                    st.button("💾 Salva e Prosegui ➡️", width="stretch", on_click=save_and_next, key=f"btn_save_bot_{exp_name}")
                with col_b_next:
                    st.button("Successivo ➡️", width="stretch", disabled=(st.session_state[sel_key] >= len(df_denom) - 1), on_click=go_next, key=f"btn_next_bot_{exp_name}")

            else:
                # Tabella Interattiva (Data Editor)
                st.markdown("#### Tabella Panoramica Stimoli Denominazione")
                col_cfg = {
                    "#": st.column_config.NumberColumn(disabled=True, width="small"),
                    "Inizio": st.column_config.TextColumn(disabled=True, width="small"),
                    "Fine": st.column_config.TextColumn(disabled=True, width="small"),
                    "Frame Time": st.column_config.TextColumn(disabled=True, width="small"),
                    "Oggetto VLM": st.column_config.TextColumn(disabled=True, width="large"),
                    "Visione Corretta": st.column_config.CheckboxColumn("Vis. OK"),
                    "Visione Errata": st.column_config.CheckboxColumn("Vis. KO"),
                    "Ignora": st.column_config.CheckboxColumn("Ignora", help="Schermata non valida"),
                    "Qualita Audio": st.column_config.NumberColumn("Qualità Audio", disabled=True, width="small", help="0=Inesistente o indecifrabile, 1=Serve concentrazione, 2=Senza sforzo"),
                    "Trascrizione Audio": st.column_config.TextColumn(disabled=True, width="medium"),
                    "Trascrizione Valida": st.column_config.CheckboxColumn("ASR OK", disabled=True, help="Derivato da Tab 1 (Voto > 0 e match GT)"),
                    "Stato Trascrizione": st.column_config.TextColumn("Dettaglio ASR", disabled=True, width="medium"),
                    "Paziente Corretto": st.column_config.CheckboxColumn("Paziente OK", help="Risposta corretta del paziente (Ground Truth)"),
                    "Paziente Errato": st.column_config.CheckboxColumn("Paziente KO", help="Risposta errata o omessa del paziente (Ground Truth)"),
                    "Off-Task": st.column_config.CheckboxColumn("Off-Task", help="Chiacchiera medico-paziente / Fuori test"),
                    "Verdetto LLM": st.column_config.TextColumn(f"Verdetto ({primary_model})", disabled=True, width="small"),
                    "Note Cliniche": st.column_config.TextColumn("Note", width="medium")
                }
                for m_name in all_evals.keys():
                    if m_name != primary_model:
                        col_cfg[f"Verdetto {m_name}"] = st.column_config.TextColumn(f"Verdetto ({m_name})", disabled=True, width="small")

                with st.form(key=f"form_denom_{exp_name}"):
                    edited_denom_df = st.data_editor(
                        df_denom,
                        column_config=col_cfg,
                        hide_index=True,
                        width="stretch",
                        height=550,
                        key=f"editor_denom_{exp_name}"
                    )
                    
                    col_ds1, col_ds2 = st.columns([1.5, 2.5])
                    with col_ds1:
                        saved_denom = st.form_submit_button("💾 Salva Valutazioni Denominazione", type="primary", width="stretch")
                    with col_ds2:
                        st.caption("💡 Puoi annotare a **schermo intero** senza refresh intermedi. Premi **Salva Valutazioni Denominazione** per registrare su disco.")

                if saved_denom:
                    df_denom = edited_denom_df
                    for idx_row, r_edit in df_denom.iterrows():
                        p_ok = bool(r_edit.get('Paziente Corretto', False))
                        p_ko = bool(r_edit.get('Paziente Errato', False))
                        p_stat = "Corretto" if p_ok else ("Errato" if p_ko else "")
                        df_denom.at[idx_row, 'Esito Paziente Reale'] = p_stat
                        
                        if p_stat:
                            if normalize_verdict(r_edit.get('Verdetto LLM')) == p_stat:
                                df_denom.at[idx_row, 'Cognitivo Corretto'] = True
                                df_denom.at[idx_row, 'Cognitivo Errato'] = False
                            else:
                                df_denom.at[idx_row, 'Cognitivo Corretto'] = False
                                df_denom.at[idx_row, 'Cognitivo Errato'] = True
                        else:
                            df_denom.at[idx_row, 'Cognitivo Corretto'] = False
                            df_denom.at[idx_row, 'Cognitivo Errato'] = False
                            
                    st.session_state[f"df_denom_{exp_name}"] = df_denom
                    df_denom.to_csv(denom_csv_path, index=False)
                    st.success(f"Salvato in `{denom_csv_path}`")
                    st.toast("Valutazioni denominazione salvate con successo!", icon="💾")
                    st.rerun()

            st.markdown("---")
            
            # Pulsanti di export denominazione
            col_d2, col_d3 = st.columns(2)
                    
            with col_d2:
                csv_denom_data = df_denom.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Scarica CSV Denominazione",
                    data=csv_denom_data,
                    file_name=f"{exp_name}_annotazioni_denominazione.csv",
                    mime="text/csv",
                    width="stretch",
                    key=f"dl_denom_csv_{exp_name}"
                )
                
            with col_d3:
                if pisa is None:
                    st.warning("Per il PDF, esegui: `pip install xhtml2pdf`")
                else:
                    if st.button("📄 Prepara PDF Report Denominazione", width="stretch", key=f"prep_denom_pdf_{exp_name}"):
                        with st.spinner("Generazione Report PDF in corso..."):
                            st.session_state[f"pdf_denom_{exp_name}"] = generate_pdf_report_denominazione(df_denom, exp_name, frames_dir, primary_model, models_verdicts.get(primary_model, {}))
                    
                    if st.session_state.get(f"pdf_denom_{exp_name}"):
                        st.download_button(
                            label="📥 Scarica PDF Denominazione",
                            data=st.session_state[f"pdf_denom_{exp_name}"],
                            file_name=f"{exp_name}_report_denominazione.pdf",
                            mime="application/pdf",
                            width="stretch",
                            key=f"dl_denom_pdf_{exp_name}"
                        )

if __name__ == "__main__":
    main()
