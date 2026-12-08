# -*- coding: utf-8 -*-
"""
تقييم بسيط لمشروع "ناسك" على الكود الفعلي (hajj_nlp.py + hajj_kb.py).

تشغيل (من نفس مجلد المشروع):
    python -X utf8 evaluate_nasik.py

المقاييس:
  1) Day-extraction accuracy        : هل استخرج النظام رقم اليوم الصحيح؟
  2) Correct / wrong / no answer    : نتيجة الأسئلة العامة (بما فيها أخطاء التوجيه لجدول الأيام)
                                      عند حدّين للتشابه: 0.12 (الأصلي) و MIN_SCORE (الحالي)،
                                      مع الدقة بين الأسئلة اللي انجاوبت (precision).
  3) Retrieval-only Top-1 / Hit@3   : دقة البحث الدلالي على الأسئلة اللي فعلاً وصلت له.
  4) Out-of-domain rejection        : كم سؤال غريب رفضه النظام (رد بـ "ما عندي جواب").

ملاحظة: مجموعات الاختبار صغيرة ومكتوبة يدويًا (مو معيار مرجعي كبير).
  - مجموعة "التطوير" (dev): كُتبت قبل التشغيل الأول، وبعد ما شفنا أخطاءها أصلحنا
    مشكلتين بالكود، فأرقامها بعد الإصلاح متفائلة. وأسئلتها الغريبة (13) استُخدمت لاختيار الحد.
  - مجموعة "الاختبار الجديدة" (held-out): كُتبت بعد الإصلاح وقبل تشغيلها، ولم تُستخدم
    لاختيار الحد. (لاحقًا صُححت نصوص الفقرات شرعيًا، وهذا موضّح بالورقة.)
"""

from sklearn.metrics.pairwise import cosine_similarity

from hajj_nlp import HajjAssistant, extract_day, NO_ANSWER_MESSAGE, MIN_SCORE
from ood_sets import DEV_OOD, HELD_OOD
from hajj_kb import HAJJ_DAYS, KNOWLEDGE_BASE

# ---------------------------------------------------------------
# (أ) اختبار استخراج اليوم: (السؤال، اليوم المتوقع، الفئة)
# ---------------------------------------------------------------
DAY_TESTS = [
    # أرقام غربية
    ("انا في اليوم 8 وش اسوي", 8, "western digits"),
    ("وش اسوي يوم 9", 9, "western digits"),
    ("اليوم 10 ايش اسوي", 10, "western digits"),
    ("انا في يوم 11", 11, "western digits"),
    ("اليوم 12 وش المطلوب", 12, "western digits"),
    ("اليوم 13 ايش اسوي", 13, "western digits"),
    # أرقام عربية-هندية
    ("اليوم ٩ وش أسوي", 9, "Arabic-Indic digits"),
    ("انا في يوم ١٠", 10, "Arabic-Indic digits"),
    ("اليوم ١٢ وش اسوي", 12, "Arabic-Indic digits"),
    # أعداد ترتيبية بالكلمات
    ("اليوم الثامن وش اسوي", 8, "ordinal words"),
    ("انا في اليوم التاسع", 9, "ordinal words"),
    ("اليوم العاشر ايش اسوي", 10, "ordinal words"),
    ("اليوم الحادي عشر وش اسوي", 11, "ordinal words"),
    ("اليوم الثاني عشر", 12, "ordinal words"),
    ("اليوم الثالث عشر ايش اسوي", 13, "ordinal words"),
    # أسماء الأيام
    ("اليوم يوم التروية وش اسوي", 8, "day names"),
    ("اليوم يوم عرفة", 9, "day names"),
    ("وش اسوي يوم النحر", 10, "day names"),
    # صيغ كتابة غير رسمية
    ("اليوم يوم عرفه", 9, "informal spelling"),
    ("وش اسوي اليوم تاسع", 9, "informal spelling"),
]

# ---------------------------------------------------------------
# (ب) اختبار الاسترجاع: (السؤال، معرّف الفقرة المتوقعة)
# ---------------------------------------------------------------
RETRIEVAL_TESTS = [
    ("نسيت أرمي الجمرات اليوم وش الحكم؟", "rami_forgotten"),
    ("اذا فاتني الرمي في وقته هل علي شي؟", "rami_forgotten"),
    ("هل طواف الوداع واجب؟", "tawaf_wada"),
    ("رجعت لبلدي وما طفت طواف الوداع وش أسوي؟", "tawaf_wada"),
    ("وش الممنوعات على المحرم؟", "ihram_rules"),
    ("هل يجوز اتطيب وانا محرم؟", "ihram_rules"),
    ("جاتني الدورة وانا في الحج هل اكمل المناسك؟", "women_hajj"),
    ("المرأة الحائض هل تطوف بالبيت؟", "women_hajj"),
    ("ابغى احج عن امي الكبيرة في السن", "proxy_hajj"),
    ("هل يصح الحج عن شخص مات؟", "proxy_hajj"),
    ("متى يبدأ وقت الوقوف بعرفة؟", "arafah_timing"),
    ("لو وصلت عرفة متأخر بعد الفجر هل يفوتني الحج؟", "arafah_timing"),
    ("هل المبيت في مزدلفة واجب؟", "muzdalifah"),
    ("متى نطلع من مزدلفة للضعفة؟", "muzdalifah"),
    ("وش حكم الهدي على المتمتع؟", "hady_sacrifice"),
    ("متى اذبح الهدي؟", "hady_sacrifice"),
    ("بأي ترتيب ارمي الجمرات الثلاث؟", "jamarat_order"),
    ("كم حصاة لكل جمرة؟", "jamarat_order"),
    ("وش الفرق بين ركن الحج وواجب الحج؟", "missed_a_pillar"),
    ("لو تركت واجب من الواجبات هل يبطل حجي؟", "missed_a_pillar"),
]


# ---------------------------------------------------------------
# مجموعة اختبار جديدة (held-out): كُتبت قبل تشغيل النسخة المصلَّحة ولم تُعدَّل بعدها
# ---------------------------------------------------------------
HELD_DAY_TESTS = [
    ("وش المطلوب مني اليوم ٨", 8, "Arabic-Indic digits"),
    ("انا في يوم التروية ايش اسوي", 8, "day names"),
    ("اليوم الثامن من ذي الحجة وش اسوي", 8, "ordinal words"),
    ("اليوم التاسع وانا في المخيم", 9, "ordinal words"),
    ("بكرة يوم عرفه وش اسوي", 9, "informal spelling"),
    ("ايش اسوي اليوم ١٠", 10, "Arabic-Indic digits"),
    ("اليوم العاشر وش الاعمال", 10, "ordinal words"),
    ("يوم النحر ايش اسوي", 10, "day names"),
    ("وش المطلوب باليوم الحادي عشر", 11, "ordinal words"),
    ("اليوم ١١ وش اسوي", 11, "Arabic-Indic digits"),
    ("اليوم الثاني عشر هل اتعجل", 12, "ordinal words"),
    ("وش اسوي في يوم 12", 12, "western digits"),
    ("اليوم الثالث عشر", 13, "ordinal words"),
    ("انا في اليوم ١٣ وش اسوي", 13, "Arabic-Indic digits"),
    ("انا اليوم في التاسع", 9, "ordinal words"),
]

# أسئلة ما فيها يوم حج: المتوقع ألا يُستخرج منها أي يوم
HELD_NO_DAY_TESTS = [
    "هل معرفة احكام الحج شرط؟",
    "الساعة التاسعة صباحا وين اقابلكم؟",
    "كم الوقت بين عرفة ومزدلفة؟",
]

HELD_RETRIEVAL_TESTS = [
    ("ما رميت الجمرات في وقتها وش اسوي", "rami_forgotten"),
    ("هل اطوف طواف الوداع قبل ما اسافر", "tawaf_wada"),
    ("وش اللي ما اقدر اسويه وانا لابس الاحرام", "ihram_rules"),
    ("المراة اذا جاها الحيض وهي حاجة تكمل حجها؟", "women_hajj"),
    ("ابي احج بدل ابوي الكبير", "proxy_hajj"),
    ("متى ينتهي وقت الوقوف بعرفة", "arafah_timing"),
    ("وين نبيت بعد ما ننزل من عرفة؟", "muzdalifah"),
    ("هل الهدي واجب علي لو حجيت متمتع؟", "hady_sacrifice"),
    ("من اي جمرة ابدأ الرمي؟", "jamarat_order"),
    ("الفرق بين ركن الحج وواجباته", "missed_a_pillar"),
]



def eval_day(assistant, tests, title):
    print("=" * 60)
    print(title)
    print("=" * 60)
    correct = 0
    per_cat = {}
    for q, expected, cat in tests:
        got = extract_day(q)
        ok = (got == expected) and (assistant.answer(q) == HAJJ_DAYS[expected])
        correct += ok
        per_cat.setdefault(cat, [0, 0])
        per_cat[cat][0] += ok
        per_cat[cat][1] += 1
        print(f"[{'OK ' if ok else 'ERR'}] expected={expected:<2} got={got!s:<5} | {q}")
    print(f"\nDay-extraction accuracy: {correct}/{len(tests)} = {correct/len(tests):.1%}")
    for cat, (c, n) in per_cat.items():
        print(f"   - {cat:<22}: {c}/{n}")
    print()


def eval_no_day(tests, title):
    print("=" * 60)
    print(title)
    print("=" * 60)
    fp = 0
    for q in tests:
        got = extract_day(q)
        wrong = got is not None
        fp += wrong
        print(f"[{'ERR' if wrong else 'OK '}] extracted={got!s:<5} | {q}")
    print(f"\nFalse day detections: {fp}/{len(tests)}\n")


def _rank(assistant, q):
    """يرجع (قائمة معرّفات مرتبة، درجات) للسؤال بدون أي حد أدنى."""
    ids = [e["id"] for e in KNOWLEDGE_BASE]
    q_vec = assistant.vectorizer.transform([q])
    scores = cosine_similarity(q_vec, assistant.doc_vectors)[0]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in order], [float(scores[i]) for i in order]


OLD_TAU = 0.12  # الحد الأصلي قبل إضافة الرفض


def eval_retrieval(assistant, tests, title):
    formatted = {e["id"]: f"({e['topic']})\n{e['text']}" for e in KNOWLEDGE_BASE}
    print("=" * 60)
    print(title)
    print("=" * 60)
    taus = (OLD_TAU, MIN_SCORE)
    res = {t: {"correct": 0, "wrong": 0, "none": 0} for t in taus}
    misrouted = reached = ret_top1 = ret_hit3 = 0
    for q, expected_id in tests:
        day = extract_day(q)
        routed_to_day = day is not None and day in HAJJ_DAYS
        answer = assistant.answer(q)
        ranked_ids, ranked_scores = _rank(assistant, q)
        if routed_to_day:
            misrouted += 1
            status = f"MISROUTED->day{day}"
            for t in taus:
                res[t]["wrong"] += 1
        else:
            reached += 1
            top1 = ranked_ids[0] == expected_id
            hit3 = expected_id in ranked_ids[:3]
            ret_top1 += top1
            ret_hit3 += hit3
            status = f"top1={'Y' if top1 else 'N'} hit3={'Y' if hit3 else 'N'} s={ranked_scores[0]:.2f}"
            for t in taus:
                if ranked_scores[0] < t:
                    res[t]["none"] += 1
                elif top1:
                    res[t]["correct"] += 1
                else:
                    res[t]["wrong"] += 1
        outcome = "OK " if answer == formatted[expected_id] else ("---" if answer == NO_ANSWER_MESSAGE else "ERR")
        print(f"[{outcome}] {status:<26} exp={expected_id:<16} | {q}")
        # فحص ذاتي: نتيجة answer() الفعلية لازم تطابق الحساب من الدرجات عند الحد الحالي
        if not routed_to_day:
            expect = "OK " if (ranked_scores[0] >= MIN_SCORE and ranked_ids[0] == expected_id) else \
                     ("---" if ranked_scores[0] < MIN_SCORE else "ERR")
            assert outcome == expect, "self-check failed"
    n = len(tests)
    print()
    for t in taus:
        r = res[t]
        answered = r["correct"] + r["wrong"]
        prec = f"{r['correct']}/{answered} = {r['correct']/answered:.1%}" if answered else "n/a"
        print(f"threshold {t:.2f}: correct {r['correct']}/{n}, wrong answer {r['wrong']}/{n}, "
              f"no answer {r['none']}/{n} | precision among answered: {prec}")
    print(f"Queries wrongly routed to day-lookup: {misrouted}/{n}")
    if reached:
        print(f"Retrieval-only Top-1 (on {reached} queries): {ret_top1}/{reached} = {ret_top1/reached:.1%}")
        print(f"Retrieval-only Hit@3 (on {reached} queries): {ret_hit3}/{reached} = {ret_hit3/reached:.1%}")
    print()


def eval_ood(assistant, queries, title):
    print("=" * 60)
    print(title)
    print("=" * 60)
    taus = (OLD_TAU, MIN_SCORE)
    rejected = {t: 0 for t in taus}
    for q in queries:
        day = extract_day(q)
        routed_to_day = day is not None and day in HAJJ_DAYS
        _, sc = _rank(assistant, q)
        for t in taus:
            rejected[t] += (not routed_to_day) and sc[0] < t
        actual_rej = assistant.answer(q) == NO_ANSWER_MESSAGE
        assert actual_rej == ((not routed_to_day) and sc[0] < MIN_SCORE), "self-check failed"
        print(f"[{'OK ' if actual_rej else 'ERR'}] {'no answer' if actual_rej else 'ANSWERED  '} s={sc[0]:.2f} | {q}")
    n = len(queries)
    for t in taus:
        print(f"threshold {t:.2f}: out-of-domain queries rejected {rejected[t]}/{n} = {rejected[t]/n:.1%}")
    print()


def main():
    assistant = HajjAssistant()
    eval_day(assistant, DAY_TESTS, "A) DEV SET - DAY EXTRACTION (20 queries)")
    eval_retrieval(assistant, RETRIEVAL_TESTS, "B) DEV SET - RETRIEVAL (20 queries)")
    eval_day(assistant, HELD_DAY_TESTS, "C) HELD-OUT SET - DAY EXTRACTION (15 queries)")
    eval_no_day(HELD_NO_DAY_TESTS, "D) HELD-OUT SET - QUERIES WITHOUT A HAJJ DAY (3 queries)")
    eval_retrieval(assistant, HELD_RETRIEVAL_TESTS, "E) HELD-OUT SET - RETRIEVAL (10 queries)")
    eval_ood(assistant, DEV_OOD, "F) DEV SET - OUT-OF-DOMAIN QUERIES (13 queries; used to choose the threshold)")
    eval_ood(assistant, HELD_OOD, "G) HELD-OUT SET - OUT-OF-DOMAIN QUERIES (10 queries)")


if __name__ == "__main__":
    main()
