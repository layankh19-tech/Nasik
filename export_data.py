# -*- coding: utf-8 -*-
"""Exports the knowledge base and all evaluation sets to CSV files in data/.
The Python modules (hajj_kb.py, evaluate_nasik.py, ood_sets.py) stay the single
source of truth; the CSVs are readable copies for exploration and reuse.
Run:  python export_data.py
"""
import os
import pandas as pd
from hajj_kb import HAJJ_DAYS, KNOWLEDGE_BASE
import evaluate_nasik as ev
from ood_sets import DEV_OOD, HELD_OOD

os.makedirs("data", exist_ok=True)
W = lambda df, name: df.to_csv(f"data/{name}.csv", index=False, encoding="utf-8-sig")

W(pd.DataFrame(KNOWLEDGE_BASE)[["id", "topic", "text"]], "knowledge_base")
W(pd.DataFrame([{"day": d, "text": t} for d, t in HAJJ_DAYS.items()]), "hajj_days")
W(pd.DataFrame(ev.DAY_TESTS, columns=["query", "expected_day", "input_form"]), "eval_day_dev")
W(pd.DataFrame(ev.HELD_DAY_TESTS, columns=["query", "expected_day", "input_form"]), "eval_day_heldout")
W(pd.DataFrame(ev.RETRIEVAL_TESTS, columns=["query", "expected_passage"]), "eval_retrieval_dev")
W(pd.DataFrame(ev.HELD_RETRIEVAL_TESTS, columns=["query", "expected_passage"]), "eval_retrieval_heldout")
W(pd.DataFrame({"query": ev.HELD_NO_DAY_TESTS}), "eval_no_day_heldout")
W(pd.DataFrame({"query": DEV_OOD}), "ood_dev")
W(pd.DataFrame({"query": HELD_OOD}), "ood_heldout")
print("Wrote:", ", ".join(sorted(os.listdir("data"))))
