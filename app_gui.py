import os
import json
import shutil
import time
import streamlit as st
import uuid
from typing import TypedDict
import mlx_whisper
from moviepy import AudioFileClip
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import base64
import requests

from metrics import parse_llm_verdicts
from video_crop import AUDIO_EXTENSIONS, crop_is_current, crop_video, cropped_video_path
from evaluation import (
    PROVIDER_REMOTE, PROVIDER_OLLAMA, REASONING_EFFORTS,
    is_reasoning_model, get_llm, run_key, format_timeline_timestamp, load_prompt,
    assign_segments_to_scenes, get_full_evaluation_prompt, evaluate_in_chunks, evaluate_single_pass
)

load_dotenv()

# Timeout (secondi) per ogni richiesta al VLM su Ollama: evita che un Ollama bloccato congeli l'interfaccia
VLM_TIMEOUT_S = 120

def render_transcription_box(transcription: str) -> str:
    if not transcription: return ""
    return f"<div style='max-height: 400px; overflow-y: auto; padding: 1rem; border: 1px solid rgba(250, 250, 250, 0.2); border-radius: 0.5rem; font-family: inherit; font-size: 1rem; line-height: 1.4; white-space: pre-wrap; background-color: rgba(255, 255, 255, 0.05); color: #fafafa;'>{transcription}</div>"

class AgentState(TypedDict):
    video_path: str
    audio_path: str
    transcription: str
    do_transcription: bool
    do_vision_scene: bool
    do_evaluation: bool
    llm_provider: str
    remote_model: str
    do_eval_chunking: bool
    eval_model: str
    segments: list
    vision_timeline: list
    evaluation_report: str
    evaluation_reports: dict
    whisper_model: str
    vision_model: str
    reasoning_effort: str
    # Video intero di sala: scene e VLM usano il ritaglio in basso a destra (nodo video_crop)
    crop_for_analysis: bool
    analysis_video_path: str

# --- Definizione dei Nodi (Agenti) ---
def video_crop_node(state: AgentState):
    """Video su cui lavorano scene e VLM: il ritaglio in basso a destra per i video interi, altrimenti nulla cambia."""
    video_path = state["video_path"]
    # Video già ritagliato (o solo audio): il nodo non fa nulla e vision_scene usa il video caricato
    if not state.get("crop_for_analysis") or video_path.lower().endswith(AUDIO_EXTENSIONS):
        return {}

    crop_path = cropped_video_path(os.path.dirname(video_path))
    if not crop_is_current(video_path, crop_path):
        from moviepy import VideoFileClip
        clip = VideoFileClip(video_path)
        duration = float(clip.duration or 0)
        clip.close()
        progress_bar = st.progress(0, text="Ritaglio dello stimolo in basso a destra...")
        try:
            crop_video(video_path, crop_path, duration,
                       on_progress=lambda f: progress_bar.progress(f, text="Ritaglio dello stimolo in basso a destra..."))
        except Exception as e:
            st.error(f"Errore nel ritaglio del video: {e}")
            raise e
        progress_bar.empty()
    return {"analysis_video_path": crop_path}

def extractor_node(state: AgentState):
    video_path = state["video_path"]
    audio_path = state["audio_path"]
    
    # Riusa l'audio solo se estratto dopo l'ultimo caricamento del video (evita l'audio di un video precedente)
    if os.path.exists(audio_path) and os.path.getmtime(audio_path) >= os.path.getmtime(video_path):
        return {"audio_path": audio_path}
        
    st.info("Estrazione traccia audio in corso...")
    
    try:
        video_audio = AudioFileClip(video_path)
        video_audio.write_audiofile(audio_path, logger=None)
        video_audio.close()
        return {"audio_path": audio_path}
    except Exception as e:
        st.error(f"Errore nell'estrazione audio: {e}")
        raise e

def transcriber_node(state: AgentState):
    audio_path = state["audio_path"]
    audio_to_transcribe = audio_path
    
    whisper_model = state.get("whisper_model", "mlx-community/whisper-large-v3-mlx")
    model_short = whisper_model.split("/")[-1]
    st.info(f"Trascrizione in corso ({model_short})...")
    
    risultato = mlx_whisper.transcribe(
        audio_to_transcribe,
        path_or_hf_repo=whisper_model,
        condition_on_previous_text=False,
        no_speech_threshold=0.6
    )
    
    st.success("Trascrizione completata.")
    
    def fmt_time(t):
        h, m, s = int(t // 3600), int((t % 3600) // 60), int(t % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
        
    if "segments" in risultato and risultato["segments"]:
        formatted_text = "".join(
            f"[{fmt_time(seg['start'])} -> {fmt_time(seg['end'])}] {seg['text'].strip()}\n" 
            for seg in risultato["segments"]
        )
        final_transcription = formatted_text.strip()
    else:
        final_transcription = risultato.get("text", "")
        
    return {"transcription": final_transcription, "segments": risultato.get("segments", [])}

def vision_scene_node(state: AgentState):
    import base64
    import requests
    # Per i video interi: il ritaglio del nodo video_crop (stessi tempi del video intero)
    video_path = state.get("analysis_video_path") or state["video_path"]
    vision_timeline = []
    
    try:
        from moviepy import VideoFileClip
        from PIL import Image
        import io
        import numpy as np
        
        st.info("Rilevamento cambi scena in corso...")
        clip = VideoFileClip(video_path)
        duration = float(clip.duration) if clip.duration else 0.0
        
        if duration == 0:
            st.warning("⚠️ Durata video = 0 secondi.")
            return {"vision_timeline": []}
            
        fps = 4  # Scansione a 4 fps per maggiore precisione nel rilevamento dei cambi
        timestamps = np.arange(0, duration, 1.0 / fps)
        
        progress_bar = st.progress(0, text="Scansione scene...")
        
        prev_frame = None
        raw_scene_cuts = [0.0]
        # Prima erano 2.0 e 0.5 s
        threshold = 1.14  # Soglia di differenza media di luminosità/pixel: valle tra rumore e cambi di slide
        min_scene_duration = 1.62  # Durata minima per considerare una scena valida (secondi): tra transizioni e slide ferme
        
        for i, t in enumerate(timestamps):
            frame = clip.get_frame(t)
            gray = np.mean(frame, axis=2)
            if prev_frame is not None:
                diff = float(np.mean(np.abs(gray - prev_frame)))
                if diff > threshold:
                    # Debounce: evita tagli multipli dovuti a dissolvenze o animazioni progressive
                    if t - raw_scene_cuts[-1] >= min_scene_duration:
                        raw_scene_cuts.append(t)
            prev_frame = gray
            progress_bar.progress((i + 1) / len(timestamps), text="Scansione cambi scena...")
            
        if raw_scene_cuts[-1] < duration:
            raw_scene_cuts.append(duration)
            
        # Costruzione degli intervalli di scena stabili
        sample_scenes = []
        for i in range(len(raw_scene_cuts) - 1):
            start_scene = raw_scene_cuts[i]
            end_scene = raw_scene_cuts[i + 1]
            scene_duration = end_scene - start_scene
            
            if scene_duration >= min_scene_duration:
                frame_t = start_scene + 0.5
                sample_scenes.append((start_scene, end_scene, frame_t))
        
        # Elaborazione dei frame estratti con il VLM
        num_frames = len(sample_scenes)
        for idx, (start_scene, end_scene, t) in enumerate(sample_scenes):
            try:
                frame = clip.get_frame(t)
                pil_img = Image.fromarray(frame)
                buffer = io.BytesIO()
                pil_img.save(buffer, format="JPEG", quality=85)
                base64_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
                
                vision_model = state.get("vision_model", "moondream")
                prompt = load_prompt("vision_primary.txt").strip()
                payload = {
                    "model": vision_model,
                    "messages": [
                        {"role": "user", "content": prompt, "images": [base64_image]}
                    ],
                    "stream": False
                }
                response = requests.post("http://localhost:11434/api/chat", json=payload, timeout=VLM_TIMEOUT_S)
                description = ""
                if response.status_code == 200:
                    description = response.json().get("message", {}).get("content", "").strip()
                    
                if not description:
                    payload["messages"][0]["content"] = load_prompt("vision_fallback.txt").strip()
                    fallback_response = requests.post("http://localhost:11434/api/chat", json=payload, timeout=VLM_TIMEOUT_S)
                    if fallback_response.status_code == 200:
                        description = fallback_response.json().get("message", {}).get("content", "").strip()
                
                if description:
                    vision_timeline.append({
                        "timestamp": [round(start_scene, 2), round(end_scene, 2)],
                        "frame_time": round(t, 2),
                        "description": description
                    })
                
                progress_bar.progress((idx + 1) / num_frames, text=f"Analisi frame {idx+1}/{num_frames}...")
            except Exception as e:
                st.warning(f"Errore VLM al secondo {t:.1f}: {e}")
                
        if hasattr(clip, 'close'):
            clip.close()
            
    except Exception as e:
        st.error(f"Errore in vision_scene_node: {e}")
        
    return {"vision_timeline": vision_timeline}

def render_web_evaluation_box(exp_dir: str, current_state: dict, experiment_name: str, key_suffix: str = "", allow_export: bool = True):
    """
    Rende visibile la sezione per copiare il prompt di valutazione neurocognitiva
    e la casella per incollare e integrare la risposta Markdown da chat web esterne (Gemini, ChatGPT, Claude).
    """
    if "vision_timeline" in current_state:
        eval_prompt_str = get_full_evaluation_prompt(current_state["vision_timeline"], current_state.get("segments", []))
    else:
        eval_prompt_str = ""

    if allow_export and eval_prompt_str:
        st.markdown("##### 📋 Prompt Pronto per Chat Web (Gemini / ChatGPT / Claude)")
        st.caption("Copia questo prompt compilato con stimoli e trascrizioni nell'interfaccia web di un modello di frontiera:")
        st.code(eval_prompt_str, language="markdown")
        st.download_button(
            label="📥 Scarica Prompt per Chat Web (.txt)",
            data=eval_prompt_str,
            file_name=f"{experiment_name}_prompt_valutazione.txt",
            mime="text/plain",
            key=f"dl_eval_prompt_{key_suffix}"
        )

    st.markdown("##### 📥 Incolla Risposta da Chat Web (Casella Dedicata)")
    st.caption("Incolla qui la tabella markdown restituita dalla chat web dell'LLM (es. Gemini, ChatGPT, Claude) per integrarlo direttamente nell'esperimento:")
    imp_c1, imp_c2 = st.columns([1, 1])
    with imp_c1:
        preset_imp_models = ["gemini-3.8-flash", "gemini-2.5-pro", "gemini-2.5-flash", "gpt-4o", "claude-3.7-sonnet", "qwen3.8-27b (none)", "qwen3.8-27b (medium)", "qwen3.8-27b (high)", "Altro / Personalizzato..."]
        sel_imp_preset = st.selectbox("Modello da importare", preset_imp_models, key=f"gui_imp_preset_{key_suffix}")
    with imp_c2:
        if sel_imp_preset == "Altro / Personalizzato...":
            imp_model_name = st.text_input("Nome Modello", placeholder="Es. mistral-large", key=f"gui_imp_custom_{key_suffix}").strip()
        else:
            imp_model_name = sel_imp_preset
    
    imp_text = st.text_area(
        "Risposta / Tabella Markdown dell'LLM:",
        height=180,
        placeholder="Incolla qui la tabella markdown restituita dalla chat web...",
        key=f"gui_imp_text_{key_suffix}"
    )
    if st.button("💾 Salva e Integra Modello", type="primary", key=f"btn_save_web_imp_{key_suffix}"):
        if not imp_model_name:
            st.error("Inserisci il nome del modello.")
        elif not imp_text.strip():
            st.error("Incolla il testo del report prima di salvare.")
        else:
            detected_verdicts = parse_llm_verdicts(imp_text)
            if not detected_verdicts:
                st.error("⚠️ Nessun verdetto rilevato nel testo incollato! Sembra che tu abbia incollato il prompt (le istruzioni per l'LLM) oppure testo senza tabella Markdown. Assicurati di copiare la tabella di risposta generata da Gemini (es. '| Stimolo # | ... | Verdetto |').")
            else:
                eval_dir = os.path.join(exp_dir, "evaluations")
                os.makedirs(eval_dir, exist_ok=True)
                with open(os.path.join(eval_dir, f"{imp_model_name}.txt"), "w", encoding="utf-8") as f_save:
                    f_save.write(imp_text.strip())
                
                if "evaluation_reports" not in current_state or not isinstance(current_state["evaluation_reports"], dict):
                    current_state["evaluation_reports"] = {}
                current_state["evaluation_reports"][imp_model_name] = imp_text.strip()
                current_state["evaluation_report"] = imp_text.strip()
                
                with open(os.path.join(exp_dir, "state.json"), "w", encoding="utf-8") as f_st:
                    json.dump(current_state, f_st, indent=4)
                    
                denom_csv = os.path.join(exp_dir, "annotazioni_denominazione.csv")
                if os.path.exists(denom_csv):
                    try:
                        import pandas as pd
                        df_to_sync = pd.read_csv(denom_csv)
                        col_target = f"Verdetto {imp_model_name}"
                        for idx_r, r_it in df_to_sync.iterrows():
                            num_s = int(r_it['#'])
                            if num_s in detected_verdicts:
                                df_to_sync.at[idx_r, col_target] = detected_verdicts[num_s]
                        df_to_sync.to_csv(denom_csv, index=False)
                    except Exception:
                        pass
                        
                st.success(f"Report per '{imp_model_name}' salvato con successo! Rilevati {len(detected_verdicts)} verdetti.")
                st.rerun()



def evaluator_node(state: AgentState):
    do_chunking = state.get("do_eval_chunking", False)
    provider = state.get("llm_provider", PROVIDER_OLLAMA)
    
    if provider == PROVIDER_REMOTE:
        eval_model = state.get("remote_model", "qwen3.8-27b")
    else:
        eval_model = state.get("eval_model", "gemma4:12b-mlx")
        
    segments = state.get("segments", [])
    vision_timeline = state.get("vision_timeline", [])
    
    if not vision_timeline:
        st.warning("⚠️ Nessuna timeline visiva trovata. Impossibile eseguire la valutazione stimolo-risposta.")
        return {"evaluation_report": "Nessuna timeline visiva disponibile per la valutazione."}
        
    paired_items = assign_segments_to_scenes(vision_timeline, segments)
    st.info(f"Associazione completata: {len(paired_items)} stimoli visivi con risposte vocali.")
    
    effort = state.get("reasoning_effort") if is_reasoning_model(eval_model) else None
    # Temperatura 0: verdetti riproducibili tra esecuzioni diverse dello stesso modello
    temperature = 0.0
    local_llm = get_llm(provider, eval_model, temperature=temperature, reasoning_effort=effort)
    eval_key = run_key(eval_model, effort, temperature)
    
    if do_chunking:
        st.info("Valutazione a pacchetti in corso...")
        progress_bar = st.progress(0, text="Valutazione pacchetti...")
        status_box = st.empty()
        
        def show_progress(event, info):
            chunk_idx, num_chunks = info["chunk_idx"], info["num_chunks"]
            if event == "retry_start":
                status_box.info(f"🔄 **Pacchetto {chunk_idx}/{num_chunks}**: esecuzione Tentativo {info['attempt']}/{info['max_retries']} in corso...")
            elif event == "attempt_failed" and info["will_retry"]:
                status_box.warning(
                    f"⚠️ **Pacchetto {chunk_idx}/{num_chunks}** — Il **Tentativo {info['attempt']}** è andato in timeout/errore dopo **{info['duration_s']:.1f}s** (`{info['error']}`).\n\n"
                    f"🔄 **Avvio Tentativo {info['attempt'] + 1}/{info['max_retries']} in corso...**"
                )
            elif event == "chunk_done":
                items = info["items"]
                tok_per_sec = info["tok_per_sec"]
                attempts_used = info["attempts"]
                speed_str = f" • ⚡ {tok_per_sec:.1f} tok/s" if tok_per_sec > 0 else ""
                retry_tag = f" [⚠️ T{attempts_used}]" if attempts_used > 1 else ""
                progress_bar.progress(
                    chunk_idx / num_chunks,
                    text=f"Pacchetto {chunk_idx}/{num_chunks}{retry_tag} | Inviati: {info['prompt_tokens']} tok | Generati: {info['completion_tokens']} tok ({info['duration_s']:.1f}s{speed_str})"
                )
                retry_note = f" — ⚠️ *(Riuscito al Tentativo {attempts_used}/{info['max_retries']}: {', '.join(info['attempt_logs'])})*" if attempts_used > 1 else ""
                status_box.caption(
                    f"⏱️ **Pacchetto {chunk_idx}/{num_chunks}** (Stimoli #{items[0]}-#{items[-1]}): "
                    f"**{info['prompt_tokens']}** token inviati (prompt), **{info['completion_tokens']}** token generati in **{info['duration_s']:.1f}s**"
                    f"{f' (**{tok_per_sec:.1f} tok/s**)' if tok_per_sec > 0 else ''}{retry_note}"
                )
        
        result = evaluate_in_chunks(paired_items, local_llm, on_event=show_progress)
        st.success(f"Valutazione completata ({result['prompt_tokens'] + result['completion_tokens']} token totali).")
    else:
        st.info("Valutazione in corso...")
        try:
            result = evaluate_single_pass(paired_items, local_llm)
        except Exception as e:
            st.error(f"Errore durante la valutazione: {e}")
            return {}
        speed = (result["completion_tokens"] / result["duration_s"]) if result["duration_s"] > 0 and result["completion_tokens"] > 0 else 0.0
        st.success(f"Valutazione completata in {result['duration_s']:.1f}s ({speed:.1f} tok/s).")
        
    final_report = result["report"]
    reports_dict = dict(state.get("evaluation_reports", {})) if isinstance(state.get("evaluation_reports"), dict) else {}
    reports_dict[eval_key] = final_report
    return {"evaluation_report": final_report, "evaluation_reports": reports_dict}

def get_next_node(state: AgentState, current_idx: int) -> str:
    nodes = [
        ("transcriber", "do_transcription"),
        ("vision_scene", "do_vision_scene"),
        ("evaluator", "do_evaluation"),
    ]
    for i in range(current_idx, len(nodes)):
        if state.get(nodes[i][1], False):
            return nodes[i][0]
    return END

def after_extractor(state: AgentState) -> str: return get_next_node(state, 0)
def after_transcriber(state: AgentState) -> str: return get_next_node(state, 1)
def after_vision_scene(state: AgentState) -> str: return get_next_node(state, 2)

# --- Creazione del Grafo ---
workflow = StateGraph(AgentState)
workflow.add_node("video_crop", video_crop_node)
workflow.add_node("extractor", extractor_node)
workflow.add_node("transcriber", transcriber_node)
workflow.add_node("vision_scene", vision_scene_node)
workflow.add_node("evaluator", evaluator_node)

workflow.set_entry_point("video_crop")
workflow.add_edge("video_crop", "extractor")

route_dict = {
    "transcriber": "transcriber",
    "vision_scene": "vision_scene",
    "evaluator": "evaluator",
    END: END,
}

workflow.add_conditional_edges("extractor", after_extractor, route_dict)
workflow.add_conditional_edges("transcriber", after_transcriber, route_dict)
workflow.add_conditional_edges("vision_scene", after_vision_scene, route_dict)
workflow.add_edge("evaluator", END)

app_graph = workflow.compile()

# --- Interfaccia Utente Streamlit ---
def main():
    st.set_page_config(page_title="Clinical Multimodal Agent", page_icon="🤖", layout="centered")
    
    st.title("🤖 Clinical Multimodal Agent")
    
    EXPERIMENTS_DIR = "experiments"
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    
    st.sidebar.title("📁 Gestione Esperimenti")
    existing_experiments = [d for d in os.listdir(EXPERIMENTS_DIR) if os.path.isdir(os.path.join(EXPERIMENTS_DIR, d))]
    
    experiment_choice = st.sidebar.selectbox(
        "Seleziona un esperimento", 
        ["+ Nuovo Esperimento"] + sorted(existing_experiments)
    )
    
    experiment_name = None
    is_new_experiment = experiment_choice == "+ Nuovo Esperimento"
    
    if is_new_experiment:
        new_name = st.sidebar.text_input("Nome Nuovo Esperimento")
        if new_name:
            experiment_name = new_name.strip()
    else:
        experiment_name = experiment_choice
        
    # Carica stato se esiste
    current_state = {}
    exp_dir = None
    if experiment_name:
        exp_dir = os.path.join(EXPERIMENTS_DIR, experiment_name)
        state_file = os.path.join(exp_dir, "state.json")
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    current_state = json.load(f)
            except Exception as e:
                st.sidebar.error(f"Errore caricamento stato: {e}")
                
        if not is_new_experiment:
            with st.sidebar.expander("⚠️ Gestione / Elimina Esperimento", expanded=False):
                st.caption(f"Attenzione: stai per eliminare l'esperimento **{experiment_name}**.")
                confirm_del = st.checkbox(
                    "Confermo di voler eliminare", 
                    key=f"confirm_del_box_{experiment_name}"
                )
                if confirm_del:
                    if st.button("🗑️ Elimina Definitivamente", type="secondary", key=f"btn_del_safe_{experiment_name}"):
                        trash_dir = os.path.join(EXPERIMENTS_DIR, ".trash")
                        os.makedirs(trash_dir, exist_ok=True)
                        ts = int(time.time())
                        backup_trash_path = os.path.join(trash_dir, f"{experiment_name}_{ts}")
                        try:
                            shutil.move(exp_dir, backup_trash_path)
                            st.sidebar.success(f"Esperimento spostato nel cestino di sicurezza: {backup_trash_path}")
                        except Exception:
                            shutil.rmtree(exp_dir, ignore_errors=True)
                        st.rerun()
    st.sidebar.divider()
    
    # 1. Upload File (solo se non esiste il video nell'esperimento)
    uploaded_file = None
    has_video = False
    video_path = current_state.get("video_path")
    if video_path and os.path.exists(video_path):
        has_video = True
        
    if not has_video:
        if is_new_experiment:
            uploaded_file = st.file_uploader("Carica un file video/audio (MP4, MP3, WAV, M4A, MOV)", type=["mp4", "mp3", "wav", "m4a", "mov"])
        elif experiment_name:
            st.warning("Nessun video trovato per questo esperimento. Caricane uno.")
            uploaded_file = st.file_uploader("Carica un file video/audio (MP4, MP3, WAV, M4A, MOV)", type=["mp4", "mp3", "wav", "m4a", "mov"])
        # Stessa scelta del caricamento in NeuroReflectOR: salvata nello stato al caricamento del video
        crop_for_analysis = st.checkbox(
            "Video intero: ritaglia lo stimolo per l'analisi",
            value=True,
            help="L'analisi visiva usa solo il quadrante in basso a destra, dove compare lo stimolo; "
                 "audio e trascrizione usano il video intero. Togliere la spunta se il video è già ritagliato."
        )
    else:
        st.info(f"📂 Esperimento caricato: **{experiment_name}**")
        st.caption(f"Video attuale: {os.path.basename(video_path)}")

    # Mostriamo cosa è già stato elaborato
    if current_state:
        completed = []
        if "transcription" in current_state: 
            completed.append("Trascrizione")
                
        eval_dir = os.path.join(exp_dir, "evaluations")
        has_eval_files = os.path.exists(eval_dir) and any(f.endswith(".txt") for f in os.listdir(eval_dir))
        has_eval = ("evaluation_report" in current_state) or ("evaluation_reports" in current_state) or has_eval_files
        has_vision = "vision_timeline" in current_state

        if has_vision: completed.append("Visione")
        if has_eval: completed.append("Valutazione Cognitiva")
        if completed:
            st.success(f"Dati già presenti in memoria: {', '.join(completed)}")
            
            with st.expander("Visualizza Dati in Memoria", expanded=True):
                tabs_to_show = []
                if "transcription" in current_state: tabs_to_show.append("📝 Trascrizione")
                if has_vision: tabs_to_show.append("👁️ Visione")
                if has_eval or has_vision: tabs_to_show.append("⚖️ Valutazione")
                
                if tabs_to_show:
                    tabs = st.tabs(tabs_to_show)
                    tab_idx = 0
                    if "transcription" in current_state:
                        with tabs[tab_idx]:
                            html_text = render_transcription_box(current_state["transcription"])
                            st.markdown(html_text, unsafe_allow_html=True)
                            st.download_button(
                                label="📥 Scarica Trascrizione (.txt)",
                                data=current_state["transcription"],
                                file_name=f"{experiment_name}_trascrizione.txt",
                                mime="text/plain",
                                key="dl_mem_transcription"
                            )
                        tab_idx += 1
                    if has_vision:
                        with tabs[tab_idx]:
                            timeline_str = "\n".join([f"{format_timeline_timestamp(item['timestamp'])} {item['description']}" for item in current_state["vision_timeline"]])
                            st.text_area(label="Cosa ha visto il modello:", value=timeline_str, height=150, key="mem_vision_preview")
                            st.download_button(
                                label="📥 Scarica Timeline Visiva (.txt)",
                                data=timeline_str,
                                file_name=f"{experiment_name}_visione.txt",
                                mime="text/plain",
                                key="dl_mem_vision"
                            )
                        tab_idx += 1
                    
                    if has_eval or has_vision:
                        reports_available = dict(current_state.get("evaluation_reports", {}))
                        if not reports_available and "evaluation_report" in current_state:
                            default_m = current_state.get("remote_model") if current_state.get("llm_provider") == "Server Remoto (API OpenAI)" else current_state.get("eval_model", "qwen3.8-27b")
                            effort_mem = current_state.get("reasoning_effort")
                            if effort_mem and is_reasoning_model(default_m) and "(" not in default_m:
                                default_m = f"{default_m} ({effort_mem})"
                            reports_available = {default_m: current_state["evaluation_report"]}
                            current_state["evaluation_reports"] = reports_available

                        # Controlla anche file su disco in evaluations/
                        if os.path.exists(eval_dir):
                            for ef in os.listdir(eval_dir):
                                if ef.endswith(".txt"):
                                    m_key = ef[:-4]
                                    if m_key not in reports_available:
                                        try:
                                            with open(os.path.join(eval_dir, ef), "r", encoding="utf-8") as f_ev:
                                                reports_available[m_key] = f_ev.read()
                                        except Exception:
                                            pass

                        # Se presente reasoning_effort e un modello è memorizzato senza specifica
                        effort_mem = current_state.get("reasoning_effort")
                        if effort_mem:
                            for mk in list(reports_available.keys()):
                                if is_reasoning_model(mk) and "(" not in mk:
                                    reports_available[f"{mk} ({effort_mem})"] = reports_available.pop(mk)

                        with tabs[tab_idx]:
                            if reports_available:
                                model_keys = list(reports_available.keys())
                                selected_eval_model = model_keys[0]
                                if len(model_keys) > 1:
                                    selected_eval_model = st.selectbox("Seleziona Modello Valutatore", model_keys, key="sel_eval_report_model")
                                    st.caption(f"Visualizzazione report cognitivo per: **{selected_eval_model}**")
                                
                                active_report = reports_available.get(selected_eval_model, current_state.get("evaluation_report", ""))
                                st.info(active_report)
                                
                                c_dl1, c_dl2 = st.columns([1, 1])
                                with c_dl1:
                                    st.download_button(
                                        label=f"📥 Scarica Report ({selected_eval_model}) (.txt)",
                                        data=active_report,
                                        file_name=f"{experiment_name}_valutazione_{selected_eval_model}.txt",
                                        mime="text/plain",
                                        key=f"dl_mem_eval_{selected_eval_model}"
                                    )
                                with st.expander("📋 Esporta Prompt e 📥 Importa Nuova Risposta da Chat Web", expanded=False):
                                    render_web_evaluation_box(exp_dir, current_state, experiment_name, key_suffix="mem_has_rep", allow_export=True)
                            else:
                                st.info("ℹ️ Nessun report di valutazione ancora presente per questo esperimento.")
                                st.markdown("Puoi copiare il prompt compilato con stimoli e parlato, incollarlo nella chat web del modello desiderato (es. Gemini, ChatGPT, Claude) e incollare il risultato nella casella sottostante:")
                                render_web_evaluation_box(exp_dir, current_state, experiment_name, key_suffix="mem_no_rep", allow_export=True)
                        tab_idx += 1
            
    # 2. Impostazioni
    st.subheader("⚙️ Impostazioni")
    
    st.markdown("#### Configurazione LLM")
    llm_provider_choice = st.radio(
        "Provider LLM Globale",
        ["Ollama (Locale)", "Server Remoto (API OpenAI)"],
        horizontal=True,
        help="Scegli se usare i modelli sul tuo Mac (Ollama) o su un server remoto con API compatibile OpenAI."
    )
    remote_model_choice = ""
    if llm_provider_choice == "Server Remoto (API OpenAI)":
        preset_models = ["qwen3.8-27b", "gemma-4-26b", "llama-3.3-70b", "gpt-4o", "Altro / Personalizzato..."]
        saved_remote = current_state.get("remote_model", "qwen3.8-27b")
        default_idx = preset_models.index(saved_remote) if saved_remote in preset_models else len(preset_models) - 1
        
        col_preset, col_manual = st.columns([1, 1])
        with col_preset:
            selected_preset = st.selectbox(
                "Selezione Rapida Modello",
                preset_models,
                index=default_idx,
                help="Scegli rapidamente tra i modelli del server o seleziona 'Altro...' per inserire una stringa custom."
            )
        with col_manual:
            if selected_preset == "Altro / Personalizzato...":
                custom_val = saved_remote if saved_remote not in preset_models[:-1] else ""
                remote_model_choice = st.text_input(
                    "Nome modello personalizzato", 
                    value=custom_val, 
                    placeholder="es. mistral, deepseek-r1..."
                ).strip()
            else:
                remote_model_choice = st.text_input(
                    "Stringa modello (modificabile)", 
                    value=selected_preset
                ).strip()
                
        reasoning_effort_choice = None
        if is_reasoning_model(remote_model_choice):
            reasoning_options = list(REASONING_EFFORTS)
            saved_effort = current_state.get("reasoning_effort", "none")
            effort_idx = reasoning_options.index(saved_effort) if saved_effort in reasoning_options else 0
            reasoning_effort_choice = st.select_slider(
                "🧠 Livello di Thinking (Reasoning Effort)",
                options=reasoning_options,
                value=reasoning_options[effort_idx],
                help=(
                    "Parametro per Qwen 3.8 sul server remoto.\n\n"
                    "- **none**: disattiva la catena di pensiero (<think>...</think>), producendo risposte immediate in tabella e risparmiando token.\n"
                    "- **low**: riflessione più sintetica.\n"
                    "- **medium**: configurazione predefinita impostata sul server. "
                    "I livelli high e xhigh non sono elencati perché il server li riduce a medium."
                )
            )
    else:
        reasoning_effort_choice = None
    st.divider()

    # Tutte le spunte delle fasi di elaborazione sono disabilitate (False) di default
    do_transcription = st.checkbox("Trascrivi Audio (sovrascrive se già presente)", value=False)
    
    whisper_model_choice = "mlx-community/whisper-large-v3-mlx"
    if do_transcription:
        whisper_model_choice = st.selectbox(
            "Seleziona il modello Whisper",
            [
                "mlx-community/whisper-large-v3-mlx",
                "mlx-community/whisper-large-v3-turbo",
                "mlx-community/whisper-base-mlx",
                "mlx-community/whisper-small-mlx"
            ],
            index=0,
            help="large-v3 per massima precisione, turbo per velocità."
        )
        
    st.markdown("#### Analisi Visiva")
    do_vision_scene = st.checkbox("Analisi Visiva Basata sui Cambi Scena (Scene Detection)", value=False)

    vision_model_choice = "moondream"
    if do_vision_scene:
        vision_model_choice = st.selectbox(
            "Modello Visivo (VLM)",
            ["moondream", "llava:7b"],
            index=0,
            help="Moondream per rapidità, LLaVA per maggiore dettaglio."
        )
        st.caption("Assicurati che il modello VLM sia disponibile in Ollama (es. `ollama pull llava:7b`).")
        
    do_evaluation = st.checkbox("Esegui Valutazione Cognitiva (sovrascrive se già presente)", value=False)
    do_eval_chunking = False
    eval_model_choice = "gemma4:12b-mlx"
    eval_mode_choice = "Modello Automatico (Server / Locale)"
    if do_evaluation:
        eval_mode_choice = st.radio(
            "Modalità di Valutazione",
            ["Modello Automatico (Server / Locale)", "Chat Web Esterna (Zero-API: Gemini / ChatGPT / Claude)"],
            index=0,
            horizontal=True,
            help="Scegli tra esecuzione automatica via modello locale/remoto o chat web esterna."
        )
        if eval_mode_choice == "Modello Automatico (Server / Locale)":
            if llm_provider_choice == "Ollama (Locale)":
                eval_model_choice = st.selectbox(
                    "Modello LLM per Valutazione Cognitiva",
                    [
                        "gemma4:12b-mlx",
                        "gemma4:e4b-mlx",
                        "gemma4:e2b-mlx",
                        "qwen3.5:2b-mlx"
                    ],
                    index=0
                )
            do_eval_chunking = st.checkbox(
                "Elaborazione a pacchetti (1 stimolo per chiamata, come run_evaluations.py)",
                value=True,
                help="Disattivata: tutti gli stimoli in un'unica chiamata con evaluator_prompt.txt."
            )
            if not do_transcription and "transcription" not in current_state:
                st.warning("Trascrizione non presente per il test cognitivo e non selezionata.")

            if "vision_timeline" in current_state:
                with st.expander("📋 Esporta Prompt e 📥 Importa Risposta da Chat Web (Opzionale / Alternativo)", expanded=False):
                    render_web_evaluation_box(exp_dir, current_state, experiment_name, key_suffix="setting_auto", allow_export=True)
        else:
            # Modalità Chat Web Esterna (Zero-API)
            st.caption("💡 **Modalità Zero-API**: copia il prompt pronto per la chat web (Gemini, ChatGPT, Claude) e incolla la risposta restituita nella casella sottostante per integrarla direttamente.")
            if "vision_timeline" in current_state:
                render_web_evaluation_box(exp_dir, current_state, experiment_name, key_suffix="setting_web", allow_export=True)
            else:
                st.warning("⚠️ Per compilare il prompt di denominazione con gli stimoli è prima necessaria la timeline visiva. Seleziona un'opzione di Analisi Visiva (es. Scene Detection) e clicca 'Avvia Elaborazione' prima di procedere con la chat web.")

    # 3. Esecuzione
    if (uploaded_file is not None or has_video) and experiment_name:
        if st.button("Avvia Elaborazione", type="primary"):
            os.makedirs(exp_dir, exist_ok=True)
            
            # Salvataggio del nuovo file caricato se presente
            if uploaded_file is not None:
                video_path = os.path.join(exp_dir, uploaded_file.name)
                with open(video_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                current_state["video_path"] = video_path
                # Video intero: scene e VLM useranno il ritaglio (nodo video_crop); vale per questo video
                current_state["crop_for_analysis"] = bool(crop_for_analysis)
                current_state.pop("analysis_video_path", None)
                has_video = True
            else:
                video_path = current_state.get("video_path")
                
            audio_path = os.path.join(exp_dir, "audio.wav")
            current_state["audio_path"] = audio_path
                
            st.divider()
            st.markdown("### 🔄 Stato dell'Elaborazione")
            
            # Logica di forzatura per evaluation
            eval_is_automatic = do_evaluation and (eval_mode_choice == "Modello Automatico (Server / Locale)")
            actual_do_transcription = do_transcription or (eval_is_automatic and "transcription" not in current_state)
            actual_do_vision = False # Deprecated
            actual_do_evaluation = eval_is_automatic
            
            inputs = {
                **current_state,
                "video_path": video_path,
                "audio_path": audio_path,
                "do_transcription": actual_do_transcription,
                "do_vision_scene": do_vision_scene,
                "do_evaluation": actual_do_evaluation,
                "llm_provider": llm_provider_choice,
                "remote_model": remote_model_choice,
                "reasoning_effort": reasoning_effort_choice,
                "do_eval_chunking": do_eval_chunking,
                "eval_model": eval_model_choice,
                "whisper_model": whisper_model_choice,
                "vision_model": vision_model_choice,
            }
            
            transcription_container = st.empty()
            vision_container = st.empty()
            evaluation_container = st.empty()
            
            # Mostra i risultati precedenti immediatamente se non li ricalcoliamo
            if "transcription" in current_state and not actual_do_transcription:
                with transcription_container.container():
                    st.markdown("### 📝 Trascrizione Finale (Memoria)")
                    html_text = render_transcription_box(current_state["transcription"])
                    st.markdown(html_text, unsafe_allow_html=True)
                    st.download_button(
                        label="📥 Scarica Trascrizione (.txt)",
                        data=current_state["transcription"],
                        file_name=f"{experiment_name}_trascrizione.txt",
                        mime="text/plain",
                        key="dl_proc_mem_transcription"
                    )
            if "vision_timeline" in current_state and not do_vision_scene:
                with vision_container.container():
                    timeline_str = "\n".join([f"{format_timeline_timestamp(item['timestamp'])} {item['description']}" for item in current_state["vision_timeline"]])
                    st.text_area(label="Timeline Visiva", value=timeline_str, height=200, key="vision_preview_end")
                    st.download_button(
                        label="📥 Scarica Timeline Visiva (.txt)",
                        data=timeline_str,
                        file_name=f"{experiment_name}_visione.txt",
                        mime="text/plain",
                        key="dl_proc_mem_vision"
                    )

            if "evaluation_report" in current_state and not actual_do_evaluation:
                with evaluation_container.container():
                    st.markdown("### ⚖️ Report Valutazione Cognitiva (Memoria)")
                    st.info(current_state["evaluation_report"])
                    c_ev1, c_ev2 = st.columns([1, 1])
                    with c_ev1:
                        st.download_button(
                            label="📥 Scarica Report Valutazione (.txt)",
                            data=current_state["evaluation_report"],
                            file_name=f"{experiment_name}_valutazione.txt",
                            mime="text/plain",
                            key="dl_proc_mem_eval"
                        )
                    if "vision_timeline" in current_state:
                        eval_prompt_str = get_full_evaluation_prompt(current_state["vision_timeline"], current_state.get("segments", []))
                        with c_ev2:
                            st.download_button(
                                label="📋 Scarica Prompt per Chat Web (.txt)",
                                data=eval_prompt_str,
                                file_name=f"{experiment_name}_prompt_valutazione.txt",
                                mime="text/plain",
                                key="dl_proc_mem_eval_prompt"
                            )
            
            try:
                final_state = dict(inputs) # Partiamo dallo stato unito
                for output in app_graph.stream(inputs):
                    for key, value in output.items():
                        # Un nodo senza aggiornamenti (es. video_crop su un video già ritagliato) arriva come None
                        if not value:
                            continue
                        final_state.update(value) # Aggiorniamo lo stato man mano
                        
                        # Salviamo lo stato sul disco ad ogni step completato
                        state_to_save = {k: v for k, v in final_state.items() if not k.startswith("do_")}
                        with open(os.path.join(exp_dir, "state.json"), "w", encoding="utf-8") as f:
                            json.dump(state_to_save, f, indent=4)
                            
                        # Salva anche file testuali singoli in evaluations/
                        if "evaluation_reports" in state_to_save and isinstance(state_to_save["evaluation_reports"], dict):
                            eval_dir_s = os.path.join(exp_dir, "evaluations")
                            os.makedirs(eval_dir_s, exist_ok=True)
                            for mk, mv in state_to_save["evaluation_reports"].items():
                                with open(os.path.join(eval_dir_s, f"{mk}.txt"), "w", encoding="utf-8") as f_ev_s:
                                    f_ev_s.write(str(mv))
                            
                        if isinstance(value, dict):
                            if "transcription" in value:
                                with transcription_container.container():
                                    st.markdown("### 📝 Trascrizione Finale")
                                    trans_text = final_state.get("transcription", "")
                                    html_text = render_transcription_box(trans_text)
                                    st.markdown(html_text, unsafe_allow_html=True)
                                    if trans_text:
                                        st.download_button(
                                            label="📥 Scarica Trascrizione (.txt)",
                                            data=trans_text,
                                            file_name=f"{experiment_name}_trascrizione.txt",
                                            mime="text/plain",
                                            key=f"dl_proc_stream_transcription_{uuid.uuid4().hex}"
                                        )
                                    
                            if "vision_timeline" in value:
                                with vision_container.container():
                                    st.markdown("### 👁️ Timeline Visiva")
                                    timeline_str = "\n".join([f"{format_timeline_timestamp(item['timestamp'])} {item['description']}" for item in value["vision_timeline"]])
                                    st.text_area(label="Cosa ha visto il modello:", value=timeline_str, height=150, key=f"new_vision_{uuid.uuid4().hex}")
                                    if timeline_str:
                                        st.download_button(
                                            label="📥 Scarica Timeline Visiva (.txt)",
                                            data=timeline_str,
                                            file_name=f"{experiment_name}_visione.txt",
                                            mime="text/plain",
                                            key=f"dl_proc_stream_vision_{uuid.uuid4().hex}"
                                        )
                            
                            if "evaluation_report" in value:
                                with evaluation_container.container():
                                    st.markdown("### ⚖️ Report Valutazione Cognitiva")
                                    st.info(value["evaluation_report"])
                                    c_ev1, c_ev2 = st.columns([1, 1])
                                    with c_ev1:
                                        st.download_button(
                                            label="📥 Scarica Report Valutazione (.txt)",
                                            data=value["evaluation_report"],
                                            file_name=f"{experiment_name}_valutazione.txt",
                                            mime="text/plain",
                                            key=f"dl_proc_stream_eval_{uuid.uuid4().hex}"
                                        )
                                    v_timeline = final_state.get("vision_timeline", [])
                                    if v_timeline:
                                        eval_prompt_str = get_full_evaluation_prompt(v_timeline, final_state.get("segments", []))
                                        with c_ev2:
                                            st.download_button(
                                                label="📋 Scarica Prompt per Chat Web (.txt)",
                                                data=eval_prompt_str,
                                                file_name=f"{experiment_name}_prompt_valutazione.txt",
                                                mime="text/plain",
                                                key=f"dl_proc_stream_eval_prompt_{uuid.uuid4().hex}"
                                            )

                                    
            except Exception as e:
                st.error(f"Si è verificato un errore durante l'elaborazione: {e}")

if __name__ == "__main__":
    main()
