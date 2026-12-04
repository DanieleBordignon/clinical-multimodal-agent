"""
Inter-rater reliability: confronta le valutazioni del secondo valutatore (JSON esportato dalla plancia)
con le annotazioni del primo valutatore (irr/dati/chiave_campione.json).

Uso:
    python irr/analysis.py ~/Downloads/irr_risultati_<valutatore>_....json
    python irr/analysis.py risultati.json --include-partial   # usa anche gli stimoli non completati
    python irr/analysis.py risultati.json --key irr/dati/chiave_campione_pre-discussione.json --report pre-discussione

Output: report a schermo e in irr/dati/report_<valutatore>.md, con l'elenco dei disaccordi.

Dimensioni:
    1. Esito del paziente (Corretto / Errato) sugli stimoli valutabili per entrambi
    2. Valutabilità + esito (Corretto / Errato / Off-task / Non valutabile) su tutti gli stimoli
    3. Descrizione VLM (Corretta / Errata / Ignora)
    4. Qualità audio 0/1/2 per segmento (κ pesato quadratico) e per stimolo (voto peggiore)
    5. Trascrizione: WER tra le due trascrizioni di riferimento e accordo su "Whisper corretto sì/no"
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

IRR_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(IRR_DIR, "dati")
sys.path.insert(0, os.path.dirname(IRR_DIR))  # per importare metrics.py dalla radice del progetto

from metrics import normalize_text_for_asr, wer_cer_counts  # noqa: E402

KEY_PATH = os.path.join(DATA_DIR, "chiave_campione.json")
N_BOOT = 2000
SEED = 2026


# ==========================================
# METRICHE DI ACCORDO
# ==========================================
def percent_agreement(pairs):
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def cohen_kappa(pairs, categories=None, weights=None):
    """κ di Cohen; con weights='quadratic' è il κ pesato per scale ordinali (categorie ordinate)."""
    if not pairs:
        return None
    cats = categories or sorted({x for p in pairs for x in p}, key=str)
    k, n = len(cats), len(pairs)
    idx = {c: i for i, c in enumerate(cats)}
    if weights == "quadratic":
        w = [[1 - ((i - j) / (k - 1)) ** 2 if k > 1 else 1 for j in range(k)] for i in range(k)]
    else:
        w = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    obs = [[0] * k for _ in range(k)]
    for a, b in pairs:
        obs[idx[a]][idx[b]] += 1
    row = [sum(obs[i]) / n for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    po = sum(w[i][j] * obs[i][j] / n for i in range(k) for j in range(k))
    pe = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k))
    if pe == 1:
        return 1.0 if po == 1 else None  # una sola categoria usata da entrambi: κ non definito
    return (po - pe) / (1 - pe)


def gwet_ac1(pairs, categories=None):
    """AC1 di Gwet: meno sensibile del κ alla prevalenza sbilanciata delle categorie."""
    if not pairs:
        return None
    cats = categories or sorted({x for p in pairs for x in p}, key=str)
    k, n = len(cats), len(pairs)
    if k < 2:
        return 1.0
    po = percent_agreement(pairs)
    pi = {c: (sum(a == c for a, _ in pairs) + sum(b == c for _, b in pairs)) / (2 * n) for c in cats}
    pe = sum(p * (1 - p) for p in pi.values()) / (k - 1)
    return (po - pe) / (1 - pe) if pe < 1 else None


def pabak(pairs, k):
    """Kappa corretto per prevalenza e bias (Byrt et al.), generalizzato a k categorie."""
    if not pairs:
        return None
    return (k * percent_agreement(pairs) - 1) / (k - 1)


def bootstrap_ci(pairs, fn, n_boot=N_BOOT, seed=SEED):
    """IC 95% percentile ricampionando le unità con reinserimento."""
    if len(pairs) < 5:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        v = fn([pairs[rng.randrange(len(pairs))] for _ in pairs])
        if v is not None:
            vals.append(v)
    if len(vals) < n_boot * 0.5:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def fmt(v, pct=False):
    if v is None:
        return "n.d."
    return f"{100 * v:.1f}%" if pct else f"{v:.2f}"


def fmt_ci(ci):
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "n.d."


def summary_row(name, pairs, categories, weights=None):
    k = len(categories)
    kap = lambda p: cohen_kappa(p, categories, weights)
    return {
        "dimensione": name, "N": len(pairs),
        "accordo": fmt(percent_agreement(pairs), pct=True),
        "kappa": fmt(kap(pairs)), "IC95 kappa": fmt_ci(bootstrap_ci(pairs, kap)),
        "AC1": fmt(gwet_ac1(pairs, categories)) if weights is None else "—",
        "PABAK": fmt(pabak(pairs, k)) if weights is None else "—",
    }


def confusion(pairs, categories, r1_name, r2_name):
    c = Counter(pairs)
    head = f"| {r1_name} ↓ / {r2_name} → | " + " | ".join(map(str, categories)) + " |"
    sep = "|---|" + "---|" * len(categories)
    rows = [f"| **{a}** | " + " | ".join(str(c[(a, b)]) for b in categories) + " |" for a in categories]
    return "\n".join([head, sep] + rows)


# ==========================================
# ETICHETTE DEI DUE VALUTATORI
# ==========================================
def outcome_r1(k):
    r = k["rater1"]
    if r["off_task"]:
        return "Off-task"
    return r["esito"] if r["esito"] in ("Corretto", "Errato") else "Non valutabile"


def outcome_r2(a):
    if a["esito"] == "Off-task":
        return "Off-task"
    return a["esito"] if a["esito"] in ("Corretto", "Errato") else "Non valutabile"


def stimulus_quality(votes):
    """Come in annotator.pair_stimuli_with_audio: voto peggiore; segmenti non votati o silenzio = 2."""
    v = [x for x in votes if x is not None]
    return min(v) if v else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="JSON esportato dalla plancia")
    ap.add_argument("--key", default=KEY_PATH)
    ap.add_argument("--include-partial", action="store_true", help="usa anche gli stimoli non completati")
    ap.add_argument("--report", help="nome del report (default: report_<valutatore>.md)")
    args = ap.parse_args()

    with open(args.key, encoding="utf-8") as f:
        key = json.load(f)
    with open(args.results, encoding="utf-8") as f:
        res = json.load(f)
    if res.get("format") != "irr-board-v1":
        raise SystemExit("File di risultati non riconosciuto")
    keys = {k["id"]: k for k in key["items"]}
    # Il file deve riferirsi allo stesso campione della chiave: stesso identificativo o, per gli export
    # precedenti all'identificativo, stessi segmenti con lo stesso testo Whisper.
    if res.get("sample_id") and key["meta"].get("sample_id") and res["sample_id"] != key["meta"]["sample_id"]:
        raise SystemExit(f"Campione diverso: risultati {res['sample_id']}, chiave {key['meta']['sample_id']}")
    for a in res["answers"]:
        ks = {s["id"]: s["whisper"] for s in keys.get(a["id"], {}).get("segments", [])}
        if a["id"] not in keys or {s["id"]: s["whisper"] for s in a["segments"]} != ks:
            raise SystemExit(f"Lo stimolo {a['id']} non corrisponde alla chiave: il file viene da un altro campione")
    answers = [a for a in res["answers"] if a["status"] == "done" or (args.include_partial and a["status"] == "partial")]
    rater2 = res.get("rater") or "Valutatore 2"
    r1, r2 = "Valutatore 1", rater2

    out = [f"# Inter-rater reliability – {rater2}", "",
           f"- File: `{os.path.basename(args.results)}` (esportato {res.get('exported_at', '?')[:16].replace('T', ' ')})",
           f"- Stimoli analizzati: **{len(answers)}** su {res['total']}"
           + (" (inclusi i parziali)" if args.include_partial else " (solo quelli completati)"),
           f"- Valutatore 1 = annotazioni in `{os.path.relpath(args.key, os.path.dirname(IRR_DIR))}`; Valutatore 2 = {rater2}", ""]
    if not answers:
        print("\n".join(out + ["Nessuno stimolo completato."]))
        return

    disagreements = []
    where = lambda sid: f"{sid} ({keys[sid]['exp']} #{keys[sid]['stim_num']})"

    # --- Esito e valutabilità ---
    out_pairs = [(outcome_r1(keys[a["id"]]), outcome_r2(a)) for a in answers]
    for a, (x, y) in zip(answers, out_pairs):
        if x != y:
            disagreements.append((where(a["id"]), "Esito / valutabilità", x, y))
    binary = [(x, y) for x, y in out_pairs if x in ("Corretto", "Errato") and y in ("Corretto", "Errato")]
    out_cats = ["Corretto", "Errato", "Off-task", "Non valutabile"]

    # --- VLM ---
    vlm_pairs = [(keys[a["id"]]["rater1"]["visione"], a["visione"]) for a in answers if a["visione"]]
    for a in answers:
        x, y = keys[a["id"]]["rater1"]["visione"], a["visione"]
        if y and x != y:
            disagreements.append((where(a["id"]), "VLM", x, y))
    vlm_cats = ["Corretta", "Errata", "Ignora"]

    # --- Audio e trascrizione per segmento ---
    seg_vote_pairs, asr_rows = [], []
    stim_q_pairs = []
    for a in answers:
        k = keys[a["id"]]
        ksegs = {s["id"]: s for s in k["segments"]}
        for s in a["segments"]:
            ks = ksegs[s["id"]]
            if ks["vote"] is not None and s["vote"] is not None:
                seg_vote_pairs.append((ks["vote"], s["vote"]))
                if ks["vote"] != s["vote"]:
                    disagreements.append((f"{where(a['id'])} seg. {s['id']}", "Qualità audio", ks["vote"], s["vote"]))
            # La trascrizione si confronta solo dove entrambi la ritengono decifrabile
            if ks["vote"] in (1, 2) and s["vote"] in (1, 2):
                ref1, ref2, wh = ks["gt_text"], s["text"], ks["whisper"]
                n1, n2, nw = (normalize_text_for_asr(t) for t in (ref1, ref2, wh))
                asr_rows.append({"seg": s["id"], "sid": a["id"], "ref1": ref1, "ref2": ref2, "whisper": wh,
                                 "c12": wer_cer_counts(ref1, ref2), "c1w": wer_cer_counts(ref1, wh),
                                 "c2w": wer_cer_counts(ref2, wh), "ok1": n1 == nw, "ok2": n2 == nw})
                if n1 != n2:
                    disagreements.append((f"{where(a['id'])} seg. {s['id']}", "Trascrizione", f"«{ref1}»", f"«{ref2}»"))
        q1 = k["rater1"]["qualita_audio"]
        q2 = stimulus_quality([s["vote"] for s in a["segments"]])
        stim_q_pairs.append((q1, q2))

    def corpus(rows, key_):
        w = sum(r[key_]["word_err"] for r in rows)
        n = sum(r[key_]["ref_words"] for r in rows)
        c = sum(r[key_]["char_err"] for r in rows)
        m = sum(r[key_]["ref_chars"] for r in rows)
        return (w / n if n else None), (c / m if m else None)

    asr_ok_pairs = [(r["ok1"], r["ok2"]) for r in asr_rows]

    # --- Tabella riassuntiva ---
    table = [
        summary_row("Esito paziente (Corretto/Errato, valutabili per entrambi)", binary, ["Corretto", "Errato"]),
        summary_row("Esito + valutabilità (4 categorie)", out_pairs, out_cats),
        summary_row("VLM (Corretta/Errata/Ignora)", vlm_pairs, vlm_cats),
        summary_row("Qualità audio per segmento (κ pesato)", seg_vote_pairs, [0, 1, 2], "quadratic"),
        summary_row("Qualità audio per stimolo (κ pesato)", stim_q_pairs, [0, 1, 2], "quadratic"),
        summary_row("Whisper corretto sì/no per segmento", asr_ok_pairs, [True, False]),
    ]
    cols = ["dimensione", "N", "accordo", "kappa", "IC95 kappa", "AC1", "PABAK"]
    out += ["## Riepilogo", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in table]
    out += ["", "κ non definito (n.d.) quando un valutatore usa una sola categoria; IC bootstrap solo con N ≥ 5.", ""]

    wer12, cer12 = corpus(asr_rows, "c12")
    wer1w, _ = corpus(asr_rows, "c1w")
    wer2w, _ = corpus(asr_rows, "c2w")
    out += ["## Trascrizione", "",
            f"Segmenti decifrabili (voto 1 o 2) per entrambi: **{len(asr_rows)}**", "",
            "| confronto | WER | CER |", "|---|---|---|",
            f"| Valutatore 2 vs Valutatore 1 (accordo tra trascrittori) | {fmt(wer12, True)} | {fmt(cer12, True)} |",
            f"| Whisper vs Valutatore 1 | {fmt(wer1w, True)} | — |",
            f"| Whisper vs Valutatore 2 | {fmt(wer2w, True)} | — |", ""]

    out += ["## Matrici di confusione", "", "### Esito + valutabilità", "", confusion(out_pairs, out_cats, r1, r2), "",
            "### VLM", "", confusion(vlm_pairs, vlm_cats, r1, r2), "",
            "### Qualità audio per segmento", "", confusion(seg_vote_pairs, [0, 1, 2], r1, r2), ""]

    out += ["## Disaccordi", ""]
    if disagreements:
        out += [f"| stimolo | dimensione | {r1} | {r2} |", "|---|---|---|---|"]
        out += [f"| {s} | {d} | {x} | {y} |" for s, d, x, y in disagreements]
    else:
        out.append("Nessun disaccordo.")

    report = "\n".join(out)
    print(report)
    name = args.report or rater2.replace(" ", "_")
    path = os.path.join(DATA_DIR, f"report_{name}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nReport salvato in {path}")


if __name__ == "__main__":
    main()
