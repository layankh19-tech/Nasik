
 Nasik (ناسك) — Hajj Guidance Assistant

This is our project for CS 463 – Natural Language Processing at Taibah University,
supervised by Dr. Sakhaa Alsaedi.
We are Layan Khalid Al-Harbi (4155463) and Asrar Eid Al-Juhani (4155712).

We built Nasik, a small assistant that answers Arabic questions about Hajj and works offline. It has two parts. First, it looks for the Hajj day in the question (from 8 to 13) using rules, and if it finds one it gives the guidance for that day. If there is no day, it searches our knowledge base for the closest passage using character n-gram TF-IDF and cosine similarity. If the match is too weak, Nasik says it has no answer instead of guessing.

> **Note:** Nasik is an educational NLP project, not a source of fatwas. We wrote the knowledge base and the test questions ourselves. For real religious rulings, please ask qualified scholars.

## Data

We did not train a model. There are no learned weights and no train/test split. The `data/` folder has our knowledge base (6 day entries and 10 passages) and the questions we used to test it (development, held-out, and out-of-domain).

## Run in Colab

If you want to run the project in Google Colab, open this link:

https://colab.research.google.com/github/layankh19-tech/Nasik/blob/main/Nasik_Tutorial.ipynb

Then press Runtime > Run all. The notebook will download the code from this repo and run everything step by step.

## How to run it

Open `Nasik_Tutorial.ipynb` in Google Colab and click **Runtime → Run all**. The notebook installs the packages, loads the data, runs Nasik, and reproduces our main results.

To run it on your computer:

```bash
pip install -r requirements.txt
python -X utf8 evaluate_nasik.py
python -X utf8 compare_baseline.py
```

## Results

We compared Nasik with the same system using normal word-level TF-IDF. These are the results on our held-out questions:

| | Nasik (character n-gram) | Baseline (word TF-IDF) |
|---|---:|---:|
| Day extraction | 15/15 | same rules |
| Retrieval Top-1 | 90% | 60% |
| Retrieval Hit@3 | 90% | 70% |
| Out-of-domain questions rejected | 10/10 | 10/10 |

Our test sets are small, so these results only give an idea of how it works.

