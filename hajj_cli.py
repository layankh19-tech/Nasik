# -*- coding: utf-8 -*-
"""
واجهة سطر أوامر بسيطة لمساعد الحاج (بديل لـ tkinter لو ما كان متوفر عندك).
تشغيل: python3 hajj_cli.py
اكتب "خروج" لإنهاء المحادثة.
"""

from hajj_nlp import HajjAssistant


def main():
    assistant = HajjAssistant()
    print("المساعد: السلام عليكم، اسألني عن أي يوم من أيام الحج أو أي سؤال عام عن المناسك.")
    print("(اكتب 'خروج' لإنهاء المحادثة)\n")

    while True:
        question = input("أنت: ").strip()
        if question in ("خروج", "exit", "quit"):
            print("المساعد: في أمان الله.")
            break
        if not question:
            continue
        answer = assistant.answer(question)
        print(f"المساعد: {answer}\n")


if __name__ == "__main__":
    main()
