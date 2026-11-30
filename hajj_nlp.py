# -*- coding: utf-8 -*-
"""
النواة البرمجية لمساعد الحاج (NLP):
1) مسار سريع: لو السؤال بصيغة "اليوم كذا وش أسوي؟" يرد من جدول الأيام مباشرة.
2) مسار عام: لو السؤال غير ذلك، يبحث بالمعنى (TF-IDF + تشابه جيبي) في قاعدة معرفة
   أوسع (فتاوى/أحكام عامة عن الحج) ويرجع أقرب إجابة.
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hajj_kb import HAJJ_DAYS, KNOWLEDGE_BASE

# أعداد ترتيبية (بدون "ال" التعريف) -> رقم اليوم
ORDINAL_TO_NUM = {
    "ثامن": 8,
    "تاسع": 9,
    "عاشر": 10,
    "حادي عشر": 11,
    "ثاني عشر": 12,
    "ثالث عشر": 13,
}

# أسماء الأيام -> رقم اليوم. تُعتبر اسم يوم فقط إذا جاءت بعد كلمة "يوم"
# (مثل: "يوم عرفة")، عشان أسئلة زي "متى يبدأ الوقوف بعرفة؟" ما تروح لجدول
# الأيام بالغلط وتروح للبحث في قاعدة المعرفة.
DAY_NAME_TO_NUM = {
    "تروية": 8,
    "عرفة": 9,
    "نحر": 10,
}

# أقل درجة تشابه نقبل عندها جواب البحث. أقل منها نعتبر السؤال خارج نطاق قاعدة المعرفة
# ونرد بأنه ما عندنا جواب (بدل ما نرجع أقرب فقرة غلط). اخترنا القيمة من مجموعة
# التطوير: أصغر قيمة (بمنزلتين عشريتين) فوق أعلى درجة لسؤال غريب فيها (0.285). أُعيد اختيارها
# بعد مراجعة نصوص قاعدة المعرفة لأن تغيّر النصوص يغيّر درجات التشابه.
MIN_SCORE = 0.29

NO_ANSWER_MESSAGE = (
    "عذرًا، ما عندي جواب واضح لهذا السؤال في قاعدة المعرفة الحالية. "
    "أقدر أساعدك في تعليمات أيام الحج (من ٨ إلى ١٣ ذي الحجة)، وفي أحكام مثل: "
    "رمي الجمرات، طواف الوداع، محظورات الإحرام، أحكام المرأة، الحج عن الغير، "
    "الوقوف بعرفة، المبيت بمزدلفة، والهدي. جرّب تصيغ سؤالك بطريقة ثانية."
)

def _normalize(text: str) -> str:
    """تطبيع بسيط للنص العربي: توحيد الأرقام، الألف، التاء المربوطة، الألف المقصورة،
    وحذف التشكيل والتطويل."""
    text = text.strip()
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text)  # تشكيل + تطويل
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    return text


# بادئات شائعة قبل الكلمة (و، ف، ب، ل) + "ال" التعريف
_PREFIX = r"(?<!\w)(?:[وفبل])?(?:ال)?"


def extract_day(text: str):
    """يحاول استخراج رقم يوم الحج (8-13) من نص حر (بعد التطبيع)."""
    norm = _normalize(text)

    # 1) رقم مكتوب بالأرقام (8-13)
    match = re.search(r"\b(8|9|10|11|12|13)\b", norm)
    if match:
        return int(match.group(1))

    # 2) عدد ترتيبي بالكلمات (الثامن، التاسع ...) مع حدود كلمة واضحة
    #    (عشان "التاسعة" بمعنى الساعة ما تنحسب يوم تاسع)
    for word, num in ORDINAL_TO_NUM.items():
        key = r"\s+".join(word.split())
        if re.search(_PREFIX + key + r"(?!\w)", norm):
            return num

    # 3) اسم يوم (عرفة، النحر، التروية) بشرط وجود كلمة "يوم" قبله
    for name, num in DAY_NAME_TO_NUM.items():
        name = _normalize(name)  # نطبّع المفتاح بنفس دالة التطبيع (مثلاً ة -> ه)
        if re.search(r"(?<!\w)(?:[وفبل])?(?:ال)?يوم\s+(?:يوم\s+)?(?:ال)?" + name + r"(?!\w)", norm):
            return num

    return None


class HajjAssistant:
    def __init__(self):
        self.docs = [item["text"] for item in KNOWLEDGE_BASE]
        # نستخدم n-grams حرفية بدل الكلمات الكاملة، لأن العربي فيه تصريف كثير
        # (نسيت/نسي، أرمي/الرمي، الجمرة/الجمرات...) والـ char n-grams تتحمل هذا
        # الاختلاف أفضل من مطابقة الكلمات الكاملة، بدون الحاجة لمُجذّع (stemmer).
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.doc_vectors = self.vectorizer.fit_transform(self.docs)

    def _search_kb(self, query: str, top_k: int = 1, min_score: float = MIN_SCORE):
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.doc_vectors)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked[:top_k]:
            if scores[i] >= min_score:
                results.append((KNOWLEDGE_BASE[i], scores[i]))
        return results

    def answer(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "تفضل، اكتب سؤالك عن مناسك الحج."

        # 1) المسار السريع: سؤال عن يوم محدد
        day = extract_day(text)
        if day is not None and day in HAJJ_DAYS:
            return HAJJ_DAYS[day]

        # 2) المسار العام: بحث بالمعنى في قاعدة المعرفة
        results = self._search_kb(text, top_k=1)
        if results:
            item, score = results[0]
            return f"({item['topic']})\n{item['text']}"

        return NO_ANSWER_MESSAGE


if __name__ == "__main__":
    assistant = HajjAssistant()
    tests = [
        "انا اليوم التاسع ايش اسوي",
        "اليوم يوم عرفة وش أسوي",
        "انا في يوم 10",
        "نسيت أرمي الجمرة أمس وش أسوي؟",
        "هل يجوز للحائض الطواف؟",
        "أبي أحج عن أبوي المتوفي، هل يجوز؟",
        "متى ابدأ الوقوف بعرفة بالضبط؟",
    ]
    for t in tests:
        print("السؤال:", t)
        print("الجواب:", assistant.answer(t))
        print("-" * 40)
