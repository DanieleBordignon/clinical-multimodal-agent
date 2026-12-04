"""
Inter-rater reliability: estrae il campione di stimoli e prepara il pacchetto offline per il secondo valutatore.

Uso:
    python irr/build_package.py                 # campione di default (60 stimoli, seed 2026)
    python irr/build_package.py --dry-run       # mostra solo la composizione del campione
    python irr/build_package.py --refresh-key   # aggiorna solo la chiave dopo correzioni alle mie annotazioni,
                                                # senza toccare campione e pacchetto già inviati

Output (cartella irr/dati/, esclusa da git perché contiene audio dei pazienti):
    irr/dati/pacchetto_valutatore/          index.html + data.js + audio/ + img/  (da zippare e inviare)
    irr/dati/IRR_pacchetto_valutatore.zip   lo stesso pacchetto compresso
    irr/dati/chiave_campione.json      mappa ID anonimo -> stimolo + annotazioni del primo valutatore (NON inviare)
    irr/dati/chiave_campione.csv       la stessa chiave in forma tabellare

Il secondo valutatore vede solo l'output grezzo dei modelli (fotogramma, descrizione VLM, segmenti Whisper)
e la clip audio: nessuna annotazione del primo valutatore e nessun verdetto dell'LLM.
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import zipfile
from datetime import date

import pandas as pd

IRR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(IRR_DIR)
sys.path.insert(0, ROOT)  # per importare metrics.py dalla radice del progetto

from metrics import flag, cell_text  # noqa: E402

EXPERIMENTS_DIR = os.path.join(ROOT, "experiments")
OUT_DIR = os.path.join(IRR_DIR, "dati")
PACKAGE_DIR = os.path.join(OUT_DIR, "pacchetto_valutatore")
BOARD_HTML = os.path.join(IRR_DIR, "board.html")

# Stessa finestra di pairing di annotator.pair_stimuli_with_audio
WINDOW_BEFORE = 0.2
WINDOW_AFTER = 1.0
CLIP_PAD = 0.5


def segment_vote(row) -> int | None:
    """Voto 0/1/2 di un segmento in annotazioni.csv (None se non votato)."""
    for v in (0, 1, 2):
        if flag(row.get(f"Voto {v}")):
            return v
    return None


def stimulus_category(row) -> str:
    gt = cell_text(row.get("Esito Paziente Reale"))
    if gt in ("Corretto", "Errato"):
        return gt
    if flag(row.get("Ignora")) or flag(row.get("Off-Task")):
        return "Ignora/Off-task"
    return "Audio 0"


def load_stimuli() -> list:
    stimuli = []
    for exp in sorted(os.listdir(EXPERIMENTS_DIR)):
        exp_dir = os.path.join(EXPERIMENTS_DIR, exp)
        denom_csv = os.path.join(exp_dir, "annotazioni_denominazione.csv")
        if not os.path.isfile(denom_csv):
            continue
        with open(os.path.join(exp_dir, "state.json"), encoding="utf-8") as f:
            state = json.load(f)
        segments = state.get("segments", [])
        timeline = state.get("vision_timeline", [])
        df_den = pd.read_csv(denom_csv)
        df_audio = pd.read_csv(os.path.join(exp_dir, "annotazioni.csv"))
        if len(df_audio) != len(segments):
            raise SystemExit(f"{exp}: annotazioni.csv ha {len(df_audio)} righe ma state.json {len(segments)} segmenti")
        if len(df_den) != len(timeline):
            raise SystemExit(f"{exp}: annotazioni_denominazione.csv ha {len(df_den)} righe ma vision_timeline {len(timeline)}")

        for i, row in df_den.iterrows():
            ts = timeline[i]["timestamp"]
            t_start, t_end = float(ts[0]), float(ts[1])
            w_start, w_end = max(0.0, t_start - WINDOW_BEFORE), t_end + WINDOW_AFTER
            segs = []
            for s_idx, s in enumerate(segments):
                s_start, s_end = float(s["start"]), float(s["end"])
                if max(s_start, w_start) < min(s_end, w_end):
                    a = df_audio.iloc[s_idx]
                    segs.append({
                        "seg_idx": s_idx,
                        "start": s_start,
                        "end": s_end,
                        "whisper": str(s.get("text", "")).strip(),
                        "gt_text": cell_text(a.get("Ground Truth")) or str(a.get("Testo", "")).strip(),
                        "vote": segment_vote(a),
                    })
            stimuli.append({
                "exp": exp,
                "patient": exp.split("_")[0],
                "stim_num": int(row["#"]),
                "t_start": t_start,
                "t_end": t_end,
                "frame": os.path.join(exp_dir, "frames", f"frame_{int(row['#'])}.jpg"),
                "audio_path": os.path.join(exp_dir, "audio.wav"),
                "vlm": str(timeline[i].get("description", "")).strip(),
                "segments": segs,
                "category": stimulus_category(row),
                "rater1": {
                    "esito": cell_text(row.get("Esito Paziente Reale")) or None,
                    "qualita_audio": int(row["Qualita Audio"]),
                    "visione": "Ignora" if flag(row.get("Ignora")) else ("Corretta" if flag(row.get("Visione Corretta")) else "Errata"),
                    "off_task": flag(row.get("Off-Task")),
                },
            })
    return stimuli


def allocate(counts: dict, n: int) -> dict:
    """Ripartizione proporzionale di n tra gli strati (metodo dei resti più grandi)."""
    total = sum(counts.values())
    n = min(n, total)
    raw = {k: n * c / total for k, c in counts.items()}
    alloc = {k: min(counts[k], math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - math.floor(raw[k]), reverse=True):
        if sum(alloc.values()) >= n:
            break
        if alloc[k] < counts[k]:
            alloc[k] += 1
    return alloc


def draw_sample(stimuli: list, targets: dict, rng: random.Random) -> list:
    """Per ogni categoria, ripartisce la quota tra i pazienti in proporzione e sceglie a caso all'interno."""
    picked = []
    for cat, n in targets.items():
        pool = [s for s in stimuli if s["category"] == cat]
        by_patient = {}
        for s in pool:
            by_patient.setdefault(s["patient"], []).append(s)
        alloc = allocate({p: len(v) for p, v in by_patient.items()}, n)
        for p in sorted(by_patient):
            picked += rng.sample(by_patient[p], alloc[p])
    return picked


def cut_clip(src: str, start: float, end: float, dst: str):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
         "-i", src, "-ac", "1", "-ar", "22050", "-c:a", "aac", "-b:a", "64k", dst],
        check=True,
    )


KEY_JSON = os.path.join(OUT_DIR, "chiave_campione.json")


def write_key(meta: dict, key: list):
    with open(KEY_JSON, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": key}, f, ensure_ascii=False, indent=1)
    pd.DataFrame([{"id": k["id"], "exp": k["exp"], "stimolo": k["stim_num"], "categoria": k["category"],
                   "esito": k["rater1"]["esito"], "qualita_audio": k["rater1"]["qualita_audio"],
                   "visione": k["rater1"]["visione"], "off_task": k["rater1"]["off_task"],
                   "n_segmenti": len(k["segments"])} for k in key]
                 ).to_csv(os.path.join(OUT_DIR, "chiave_campione.csv"), index=False)


def refresh_key():
    """Rilegge le mie annotazioni attuali per gli stessi stimoli e segmenti della chiave esistente."""
    with open(KEY_JSON, encoding="utf-8") as f:
        old = json.load(f)
    current = {(s["exp"], s["stim_num"]): s for s in load_stimuli()}
    changes = []
    for k in old["items"]:
        s = current[(k["exp"], k["stim_num"])]
        new_segs = {g["seg_idx"]: g for g in s["segments"]}
        if sorted(new_segs) != sorted(g["seg_idx"] for g in k["segments"]):
            raise SystemExit(f"{k['id']}: i segmenti associati sono cambiati, la chiave non è più allineata al pacchetto")
        if s["rater1"] != k["rater1"]:
            changes.append(f"{k['id']} ({k['exp']} #{k['stim_num']}): {k['rater1']} -> {s['rater1']}")
        for g in k["segments"]:
            n = new_segs[g["seg_idx"]]
            if (n["vote"], n["gt_text"]) != (g["vote"], g["gt_text"]):
                changes.append(f"{g['id']}: voto {g['vote']} -> {n['vote']}, «{g['gt_text']}» -> «{n['gt_text']}»")
            g["vote"], g["gt_text"] = n["vote"], n["gt_text"]
        k["rater1"], k["category"] = s["rater1"], s["category"]
    old["meta"]["key_refreshed"] = date.today().isoformat()
    write_key(old["meta"], old["items"])
    print(f"Chiave aggiornata ({old['meta']['sample_id']}), campione e pacchetto invariati. Modifiche: {len(changes)}")
    for c in changes:
        print("   ", c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-corretto", type=int, default=31)
    ap.add_argument("--n-errato", type=int, default=14)
    ap.add_argument("--n-audio0", type=int, default=10)
    ap.add_argument("--n-ignora", type=int, default=5)
    ap.add_argument("--max-segments", type=int, default=20)
    ap.add_argument("--rater", default="rater2")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh-key", action="store_true", help="aggiorna solo la chiave, a campione fisso")
    ap.add_argument("--new-sample", action="store_true",
                    help="consente di sostituire un campione già esistente con uno diverso")
    args = ap.parse_args()
    if args.refresh_key:
        return refresh_key()

    all_stimuli = load_stimuli()
    # Scene molto lunghe (decine di segmenti) peserebbero in modo sproporzionato sul carico e sul WER
    stimuli = [s for s in all_stimuli if len(s["segments"]) <= args.max_segments]
    long_ones = [f"{s['exp']}#{s['stim_num']} ({len(s['segments'])} seg, {s['category']})"
                 for s in all_stimuli if len(s["segments"]) > args.max_segments]
    print(f"Esclusi dal campionamento (> {args.max_segments} segmenti): {len(long_ones)}")
    for x in long_ones:
        print("   ", x)
    targets = {"Corretto": args.n_corretto, "Errato": args.n_errato,
               "Audio 0": args.n_audio0, "Ignora/Off-task": args.n_ignora}
    rng = random.Random(args.seed)
    sample = draw_sample(stimuli, targets, rng)
    rng.shuffle(sample)  # ordine di presentazione casuale, slegato da video e categoria

    pop = pd.Series([s["category"] for s in stimuli]).value_counts()
    smp = pd.DataFrame([{"categoria": s["category"], "paziente": s["patient"]} for s in sample])
    print(f"Popolazione: {len(all_stimuli)} stimoli  |  Campione: {len(sample)} ({100 * len(sample) / len(all_stimuli):.1f}%)")
    print(pd.DataFrame({"popolazione": pop, "campione": smp["categoria"].value_counts()}).fillna(0).astype(int))
    print(pd.crosstab(smp["categoria"], smp["paziente"], margins=True, margins_name="Tot"))
    if args.dry_run:
        return

    # Identificativo stabile del campione: non cambia se il pacchetto viene rigenerato con gli stessi stimoli
    sample_id = hashlib.sha1("|".join(f"{s['exp']}#{s['stim_num']}" for s in sample).encode()).hexdigest()[:10]
    if os.path.isfile(KEY_JSON) and not args.new_sample:
        with open(KEY_JSON, encoding="utf-8") as f:
            existing = json.load(f)["meta"].get("sample_id")
        if existing and existing != sample_id:
            raise SystemExit(f"Il campione estratto ora ({sample_id}) è diverso da quello esistente ({existing}), "
                             "probabilmente perché sono cambiate le annotazioni. Per aggiornare solo la chiave usa "
                             "--refresh-key; per sostituire davvero il campione usa --new-sample.")

    if os.path.isdir(PACKAGE_DIR):
        shutil.rmtree(PACKAGE_DIR)
    os.makedirs(os.path.join(PACKAGE_DIR, "audio"))
    os.makedirs(os.path.join(PACKAGE_DIR, "img"))

    items, key = [], []
    for n, s in enumerate(sample, 1):
        sid = f"S{n:02d}"
        clip_start = max(0.0, min([s["t_start"] - WINDOW_BEFORE] + [g["start"] for g in s["segments"]]) - CLIP_PAD)
        clip_end = max([s["t_end"] + WINDOW_AFTER] + [g["end"] for g in s["segments"]]) + CLIP_PAD
        cut_clip(s["audio_path"], clip_start, clip_end, os.path.join(PACKAGE_DIR, "audio", f"{sid}.m4a"))
        shutil.copy(s["frame"], os.path.join(PACKAGE_DIR, "img", f"{sid}.jpg"))
        items.append({
            "id": sid,
            "audio": f"audio/{sid}.m4a",
            "img": f"img/{sid}.jpg",
            "clip_duration": round(clip_end - clip_start, 2),
            "scene": [round(s["t_start"] - clip_start, 2), round(s["t_end"] - clip_start, 2)],
            "vlm": s["vlm"],
            "segments": [{"id": f"{sid}.{k}", "start": round(g["start"] - clip_start, 2),
                          "end": round(g["end"] - clip_start, 2), "whisper": g["whisper"]}
                         for k, g in enumerate(s["segments"], 1)],
        })
        key.append({
            "id": sid, "exp": s["exp"], "stim_num": s["stim_num"], "category": s["category"],
            "clip_start_abs": round(clip_start, 2), "rater1": s["rater1"],
            "segments": [{"id": f"{sid}.{k}", "seg_idx": g["seg_idx"], "vote": g["vote"],
                          "whisper": g["whisper"], "gt_text": g["gt_text"]}
                         for k, g in enumerate(s["segments"], 1)],
        })

    meta = {"created": date.today().isoformat(), "sample_id": sample_id, "seed": args.seed, "rater": args.rater,
            "targets": targets, "max_segments": args.max_segments, "population": len(all_stimuli),
            "sampling_frame": len(stimuli), "excluded_long": long_ones, "n": len(sample)}
    with open(os.path.join(PACKAGE_DIR, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.IRR_DATA = ")
        json.dump({"meta": {k: meta[k] for k in ("created", "sample_id", "rater", "n")}, "items": items}, f, ensure_ascii=False, indent=1)
        f.write(";\n")
    shutil.copy(BOARD_HTML, os.path.join(PACKAGE_DIR, "index.html"))

    write_key(meta, key)

    zip_path = os.path.join(OUT_DIR, "IRR_pacchetto_valutatore.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(PACKAGE_DIR):
            for fn in files:
                p = os.path.join(base, fn)
                z.write(p, os.path.join("IRR_pacchetto_valutatore", os.path.relpath(p, PACKAGE_DIR)))
    print(f"Pacchetto: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
