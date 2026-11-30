# Nasik (ناسك) — Hajj Guidance Assistant

A small, offline, **hybrid rule-based + retrieval** NLP assistant that answers free-form Arabic questions about Hajj.
CS 463 – Natural Language Processing, Taibah University — Layan Khalid Al-harbi (4155463), Asrar Eid Al-Juhani (4155712). Instructor: Dr. Sakhaa Alsaedi.

## How it works
1. **Day extraction (rules):** digits 8–13 (Arabic-Indic digits normalised), ordinal words (الثامن … الثالث عشر), and day names (تروية/عرفة/نحر) accepted only after the word "يوم". A found day returns that day's guidance.
2. **Retrieval:** otherwise, character n-gram TF-IDF (`char_wb`, n = 2–4) + cosine similarity over 10 knowledge-base passages. If the best score is below `MIN_SCORE` (0.29), Nasik answers "no answer" and lists the topics it covers.

## Data — and why there is no "training data"
Nasik is **not trained**: there are no learned weights, no train/test split. The TF-IDF vectorizer is *fitted* on the 10 knowledge-base passages at start-up. The data in `data/` is:

| File | Content |
|---|---|
| `knowledge_base.csv`, `hajj_days.csv` | the hand-written knowledge base (10 passages, 6 day entries) |
| `eval_day_dev.csv` / `eval_day_heldout.csv` | day-extraction questions (20 / 15) |
| `eval_retrieval_dev.csv` / `eval_retrieval_heldout.csv` | retrieval questions (20 / 10) |
| `eval_no_day_heldout.csv` | questions that must *not* yield a day (3) |
| `ood_dev.csv` / `ood_heldout.csv` | out-of-domain questions (13 / 10); dev ones choose the threshold |

The Python modules (`hajj_kb.py`, `evaluate_nasik.py`, `ood_sets.py`) are the source of truth; `export_data.py` regenerates the CSVs.
The knowledge base is hand-written and **must be reviewed against trusted religious sources before real use.**

## Run it
**Google Colab (recommended):** open `Nasik_Tutorial.ipynb`, the first code cell already points to `https://github.com/layankh19-tech/nasik.git` (change it if your repository has another name), then *Runtime → Run all*.

**Locally:**
```bash
pip install -r requirements.txt
python -X utf8 evaluate_nasik.py      # full evaluation (dev + held-out)
python -X utf8 compare_baseline.py    # Nasik vs word-level TF-IDF baseline
python hajj_cli.py                    # command-line chat
python hajj_gui.py                    # tkinter chat window
```

## Main results (reproduced by the notebook)
| | Nasik (char n-gram) | Baseline (word TF-IDF) |
|---|---|---|
| Day extraction (dev / held-out) | 20/20 · 15/15 | same rules |
| Retrieval Top-1, held-out | 90% | 60% |
| Retrieval Hit@3, held-out | 90% | 70% |
| Out-of-domain rejected, held-out | 10/10 | 10/10 |

Both models use the same threshold rule (smallest 2-decimal value above the highest dev out-of-domain score). At Nasik's threshold (0.29), 5 of 10 held-out questions are answered, all correctly, and 5 get "no answer" — the precision/coverage trade-off discussed in the paper.
Test sets are small and hand-written, so these numbers are indicative, not a general benchmark.

## Files
`hajj_nlp.py` system · `hajj_kb.py` knowledge base · `baseline.py` + `compare_baseline.py` comparison · `evaluate_nasik.py` full evaluation · `ood_sets.py` out-of-domain sets · `hajj_gui.py`, `hajj_cli.py` interfaces · `results/` saved outputs and figures.
