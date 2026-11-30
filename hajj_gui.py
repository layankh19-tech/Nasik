# -*- coding: utf-8 -*-
"""
واجهة "ناسك" - مساعد الحاج الشخصي
تشغيل: python3 hajj_gui.py
"""

import tkinter as tk
from tkinter import scrolledtext

from hajj_nlp import HajjAssistant

assistant = HajjAssistant()

# ---------- الألوان ----------
BEIGE_BG = "#F3E9D2"        # خلفية النافذة (بيج)
GREEN = "#0B6E4F"           # لون المساعد الشخصي (أخضر)
GREEN_BOX_BG = "#E4EFE6"    # خلفية فاتحة لمربع الترحيب
BLACK_BOX_BG = "#1C1C1C"    # مربع كتابة السؤال (أسود)
BLACK_BOX_FG = "#FFFFFF"    # نص أبيض داخل المربع الأسود
GOLD = "#C9A227"            # لون الإجابة (ذهبي)
DARK_TEXT = "#2B2B2B"       # نص عام غامق فوق البيج

FONT_TITLE = ("Segoe UI", 30, "bold")
FONT_SUBTITLE = ("Segoe UI", 12, "bold")
FONT_MAIN = ("Segoe UI", 12)
FONT_LABEL = ("Segoe UI", 10, "bold")


def send_message(event=None):
    question = entry.get().strip()
    if not question:
        return
    entry.delete(0, tk.END)

    chat_box.configure(state="normal")
    chat_box.insert(tk.END, f"أنت: {question}\n", "user")
    answer = assistant.answer(question)
    chat_box.insert(tk.END, f"ناسك: {answer}\n\n", "bot")
    chat_box.configure(state="disabled")
    chat_box.see(tk.END)


root = tk.Tk()
root.title("ناسك - مساعدك الشخصي في مناسك الحج")
root.configure(bg=BEIGE_BG)
root.minsize(420, 380)

win_w = 600
win_h = 500
screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()
pos_x = (screen_w - win_w) // 2
pos_y = (screen_h - win_h) // 2
root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")

# ---------- عنوان "ناسك" بالمنتصف ----------
title_label = tk.Label(
    root,
    text="ناسك",
    font=FONT_TITLE,
    bg=BEIGE_BG,
    fg=DARK_TEXT,
)
title_label.pack(pady=(16, 4))

# ---------- مربع الترحيب (أخضر) ----------
welcome_box = tk.Frame(root, bg=GREEN_BOX_BG, highlightbackground=GREEN, highlightthickness=1)
welcome_box.pack(padx=20, pady=(0, 10), fill=tk.X)

welcome_label = tk.Label(
    welcome_box,
    text="🕋 أنا مساعدك الشخصي، اسألني عن أي يوم أو حكم من أحكام الحج",
    font=FONT_SUBTITLE,
    bg=GREEN_BOX_BG,
    fg=GREEN,
    wraplength=540,
    justify="right",
)
welcome_label.pack(padx=14, pady=10)

# ---------- مربع كتابة السؤال (أسود) -- نثبّته بالأسفل أولًا ----------
input_row = tk.Frame(root, bg=BEIGE_BG)
input_row.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=(0, 16))

input_label = tk.Label(
    root,
    text="اكتب سؤالك هنا",
    font=FONT_LABEL,
    bg=BEIGE_BG,
    fg=DARK_TEXT,
    anchor="e",
)
input_label.pack(side=tk.BOTTOM, fill=tk.X, padx=22, pady=(0, 4))

entry = tk.Entry(
    input_row,
    font=FONT_MAIN,
    justify="right",
    bg=BLACK_BOX_BG,
    fg=BLACK_BOX_FG,
    insertbackground=BLACK_BOX_FG,
    relief=tk.FLAT,
)
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=10, padx=(0, 8))
entry.bind("<Return>", send_message)
entry.focus()

send_btn = tk.Button(
    input_row,
    text="إرسال",
    command=send_message,
    font=("Segoe UI", 11, "bold"),
    bg=GOLD,
    fg="#ffffff",
    activebackground="#b48f1f",
    activeforeground="#ffffff",
    relief=tk.FLAT,
    padx=18,
    cursor="hand2",
)
send_btn.pack(side=tk.RIGHT, ipady=8)

# ---------- منطقة المحادثة (تاخذ المساحة المتبقية) ----------
chat_frame = tk.Frame(root, bg=BEIGE_BG)
chat_frame.pack(padx=20, pady=(0, 8), fill=tk.BOTH, expand=True)

chat_box = scrolledtext.ScrolledText(
    chat_frame,
    wrap=tk.WORD,
    state="disabled",
    font=FONT_MAIN,
    bg=BEIGE_BG,
    relief=tk.FLAT,
    borderwidth=0,
    padx=6,
    pady=6,
)
chat_box.pack(fill=tk.BOTH, expand=True)
chat_box.tag_configure("user", foreground=DARK_TEXT, justify="right", spacing3=4, font=FONT_MAIN)
chat_box.tag_configure("bot", foreground=GOLD, justify="right", spacing3=12,
                        font=("Segoe UI", 12, "bold"))

chat_box.configure(state="normal")
chat_box.insert(
    tk.END,
    "ناسك: السلام عليكم، اسألني عن أي يوم من أيام الحج (مثل: اليوم التاسع وش أسوي)، "
    "أو أي سؤال عام عن المناسك.\n\n",
    "bot",
)
chat_box.configure(state="disabled")

root.mainloop()