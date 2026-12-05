# Nasik (ناسك) — Hajj Guidance Assistant

## 1. Project Overview

Nasik (ناسك) is a lightweight, offline Natural Language Processing (NLP) assistant designed to answer free-form Arabic questions about Hajj. It uses a **hybrid approach combining rule-based processing and information retrieval** to understand users' questions and provide relevant guidance.

**Course:** CS 463 – Natural Language Processing  
**University:** Taibah University  
**Students:** Layan Khalid Al-Harbi (4155463) and Asrar Eid Al-Juhani (4155712)  
**Instructor:** Dr. Sakhaa Alsaedi

> **Disclaimer:** Nasik is an educational NLP prototype, not an official source of fatwas. We, Layan Khalid Al-Harbi and Asrar Eid Al-Juhani, personally prepared and wrote the knowledge base and evaluation questions. The content should be reviewed against trusted Islamic sources, and users should consult qualified scholars for actual religious rulings.

## 2. How Nasik Works

Nasik follows a two-stage processing approach:

### 2.1 Rule-Based Day Extraction

The system first checks whether the user's question contains a specific Hajj day. It recognizes:

- Numbers from 8 to 13, including Arabic-Indic digits after normalization.
- Ordinal words, such as الثامن، التاسع، العاشر، الحادي عشر، الثاني عشر، and الثالث عشر.
- Hajj-related day names, such as يوم التروية، يوم عرفة، and يوم النحر, provided they appear after the word "يوم".

If a valid day is identified, Nasik directly retrieves the corresponding guidance for that day.

### 2.2 Information Retrieval

If no specific Hajj day is detected, the system uses a retrieval-based approach to identify the most relevant answer.

It applies:

- **Character n-gram TF-IDF:** Uses character-level features with `char_wb` and n-gram ranges from 2 to 4.
- **Cosine Similarity:** Measures the similarity between the user's question and the available knowledge-base passages.

The system compares the similarity score with a predefined threshold (`MIN_SCORE = 0.29`). If the highest score is below this threshold, Nasik returns a "No Answer" response and displays the topics covered by its knowledge base.

## 3. Knowledge Base and Evaluation Data

### 3.1 Knowledge Base

Nasik does not use a machine-learning training process. There are no learned weights or traditional train/test split.

Instead, its knowledge base consists of manually written content prepared by the project authors.

The TF-IDF vectorizer is fitted on the 10 knowledge-base passages during system initialization.

The project includes the following datasets:

| File | Description |
|---|---|
| `knowledge_base.csv` | Contains the manually written Hajj guidance passages. |
| `hajj_days.csv` | Contains guidance entries for six Hajj days. |
| `eval_day_dev.csv` | 20 development questions for day extraction. |
| `eval_day_heldout.csv` | 15 held-out questions for day extraction. |
| `eval_retrieval_dev.csv` | 20 development questions for retrieval evaluation. |
| `eval_retrieval_heldout.csv` | 10 held-out questions for retrieval evaluation. |
| `eval_no_day_heldout.csv` | 3 questions that should not trigger day extraction. |
| `ood_dev.csv` | 13 out-of-domain development questions used to select the threshold. |
| `ood_heldout.csv` | 10 held-out out-of-domain questions. |

### 3.2 Source Code and Data Generation

The main Python modules are:

- `hajj_kb.py`: Contains the knowledge base and Hajj guidance data.
- `evaluate_nasik.py`: Handles system evaluation.
- `ood_sets.py`: Contains out-of-domain evaluation questions.
- `baseline.py`: Contains the word-level TF-IDF baseline used for comparison.
- `export_data.py`: Generates the CSV dataset files.

These Python modules serve as the primary source of the project's data and implementation.

**Important:** The knowledge base was manually prepared and written by the project authors. It must be reviewed against trusted Islamic references and qualified scholars before being used for actual religious guidance.

## 4. How to Run the Project

### 4.1 Google Colab (Recommended)

1. Open `Nasik_Tutorial.ipynb` in Google Colab.
2. Make sure the repository URL in the first code cell points to the correct GitHub repository.
3. Select **Runtime → Run all** to execute the notebook.

The notebook is configured to use:

`https://github.com/layankh19-tech/nasik.git`

### 4.2 Local Installation

First, install the required dependencies:

```bash
pip install -r requirements.txt
```

Then, run the following commands depending on the required functionality:

**Run the complete evaluation:**

```bash
python -X utf8 evaluate_nasik.py
```

Runs the full evaluation using development and held-out datasets.

**Compare Nasik with the baseline:**

```bash
python -X utf8 compare_baseline.py
```

Compares Nasik's performance with a word-level TF-IDF baseline.

**Run the command-line chat interface:**

```bash
python hajj_cli.py
```

Starts the command-line chat interface.

**Run the graphical user interface:**

```bash
python hajj_gui.py
```

Launches the graphical chat interface using Tkinter.

## 5. Experimental Results

The following results were reproduced using the project notebook.

### 5.1 Performance Comparison

| Evaluation Metric | Nasik (Character n-gram) | Baseline (Word TF-IDF) |
|---|---:|---:|
| Day Extraction – Development | 20/20 (100%) | Same rules |
| Day Extraction – Held-out | 15/15 (100%) | Same rules |
| Retrieval Top-1 – Held-out | 90% | 60% |
| Retrieval Hit@3 – Held-out | 90% | 70% |
| Out-of-Domain Rejection – Held-out | 10/10 (100%) | 10/10 (100%) |

**Top-1:** the correct passage is ranked first. **Hit@3:** the correct passage is among the top three.

### 5.2 Threshold Selection and Evaluation

Both approaches use the same threshold-selection method. The threshold is set to the smallest two-decimal value greater than the highest out-of-domain similarity score observed in the development dataset.

For Nasik, the selected threshold is **0.29**.

At this threshold, the system answered 5 out of 10 held-out questions, and all five answers were correct. The remaining five questions received a "No Answer" response.

This demonstrates the trade-off between **precision and coverage**: the system prioritizes providing reliable answers over answering every question.

### 5.3 Evaluation Limitations

The evaluation datasets are relatively small and manually created. Therefore, the reported results provide an indication of the system's performance on the prepared questions rather than a general benchmark of Arabic NLP performance.

## 6. Conclusion

Nasik demonstrates how a lightweight hybrid NLP system can process free-form Arabic questions about Hajj without requiring an internet connection or a trained machine-learning model.

By combining rule-based day extraction with character-level TF-IDF retrieval, the system provides a simple and efficient approach to identifying relevant Hajj guidance.

Its evaluation shows promising results on our small evaluation sets, particularly in retrieval accuracy and out-of-domain question rejection.

However, the limited size of the knowledge base and evaluation datasets highlights the need for further development, broader testing, and religious review before any real-world use.

