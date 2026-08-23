# ============================================================
# Be Max – دستیار صوتی پزشکی
# ============================================================
# پیش‌نیازها (یک‌بار نصب کنید):
#   pip install SpeechRecognition sounddevice soundfile numpy edge-tts pygame
#   pip install langchain-openai langgraph langchain-core
#
# نکته: tkinter معمولاً همراه پایتون نصب است؛ در لینوکس اگر نبود:
#   sudo apt-get install python3-tk
# ============================================================

import asyncio
import queue
import time
import tkinter as tk
from datetime import datetime

import edge_tts
import numpy as np
import pygame
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    # مسیر جدید (LangChain >= 1.0)
    from langchain.agents import create_agent as create_react_agent
except ImportError:
    # سازگاری با نسخه‌های قدیمی‌تر
    from langgraph.prebuilt import create_react_agent

# ============================================================
# تنظیمات کلی
# ============================================================

FS = 16000

# --- تنظیمات تشخیص کف‌زدن (Clap) ---
CLAP_THRESHOLD = 9000       # آستانه‌ی دامنه‌ی صدا (۰ تا ۳۲۷۶۷). اگه با دست‌زدن فعال نمی‌شد کمترش کنید،
                            # اگه با صداهای دیگه (مثل بستن در) اشتباهی فعال می‌شد بیشترش کنید
CLAP_COUNT_REQUIRED = 2    # تعداد کف‌زدن پشت‌سرهم لازم برای فعال‌سازی
CLAP_WINDOW = 1.5          # کف‌زدن‌ها باید داخل این بازه‌ی زمانی (ثانیه) اتفاق بیفتند
CLAP_MIN_GAP = 0.15        # حداقل فاصله بین دو تشخیص، تا یک کف‌زدن دوبار شمرده نشه

# جمله‌هایی که یعنی کاربر می‌گوید مشکلش حل شده
RESOLVED_PHRASES = [
    "مشکلم حل شد",
    "مشکل حل شد",
    "حل شد",
    "دیگه مشکلی ندارم",
    "متشکرم حل شد",
    "خیلی ممنون حل شد",
]

# --- توجه: این دو مقدار در کد اصلی جابه‌جا بودند؛ اینجا اصلاح شده‌اند ---
# آدرس Base URL سرویس شما
BASE_URL = (
    "https://arvancloudai.ir/gateway/models/GPT-5.5/"
    "wXJfV_Ml0pdOwc2B5TNWnB2Xe375NTmTVb_FY432bWKYjJE1Cu4_jMQ2sny5rU6tE7"
    "GdOynJTLN1o_OGpGS2FzhC7dcxGhj4b31bMt4h4Vnyh_I71AL2xJa2H15HNeFMnezoz"
    "OyVDs53RF4XwLZX5qhNpWYDjuLf1TatEmrtFJT8Kjjk56IVHnLzxAPIkgIsOotNtsyg"
    "mHHTsJMN_j37nBx5HxvizubAtpYdUsWBNftp88aE/v1"
)
API_KEY = "882ce5db-5c6a-5269-93c1-2cae03f972e8"  # کلید API شما، بدون پیشوند "apikey "

TTS_VOICE = "fa-IR-DilaraNeural"

recognizer = sr.Recognizer()

# ============================================================
# ابزارهای Agent (Tools)
# ============================================================


@tool
def calculator(expression: str) -> str:
    """محاسبه عبارت‌های ریاضی ساده. مثال ورودی: 25 * 48"""
    allowed_chars = set("0123456789+-*/(). ")
    if not expression or not all(c in allowed_chars for c in expression):
        return "عبارت ریاضی نامعتبر است."
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception:
        return "عبارت ریاضی نامعتبر است."


@tool
def get_time(_: str = "") -> str:
    """دریافت ساعت فعلی سیستم."""
    return datetime.now().strftime("%H:%M:%S")


# ============================================================
# مدل و Agent
# ============================================================

llm = ChatOpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    model="gpt-5.5",  # در صورت نیاز نام مدل را مطابق سرویس خودتان تغییر دهید
)

SYSTEM_PROMPT = """
تو Be Max هستی؛ یک دستیار پزشکی هوشمند و دوستانه.

شخصیت:
- آرام
- دقیق
- کوتاه و طبیعی
- حرفه‌ای

قوانین:
1. همیشه به زبان کاربر پاسخ بده.
2. پاسخ‌ها کوتاه باشند چون قرار است با TTS خوانده شوند.
3. اطلاعات پزشکی را جعل نکن.
4. تشخیص قطعی پزشکی نده.
5. در شرایط اورژانسی، کاربر را به دریافت کمک پزشکی فوری راهنمایی کن.
6. اگر برای پاسخ به محاسبه نیاز داری، از calculator استفاده کن.
7. اگر کاربر ساعت را پرسید، از get_time استفاده کن.
8. اگر Tool لازم نیست، مستقیماً پاسخ بده.
"""

# اسم پارامتر پرامپت سیستمی بین نسخه‌های مختلف فرق می‌کنه:
# - langchain.agents.create_agent (جدید)      -> system_prompt
# - langgraph.prebuilt.create_react_agent (قدیمی) -> prompt
try:
    agent = create_react_agent(model=llm, tools=[calculator, get_time], system_prompt=SYSTEM_PROMPT)
except TypeError:
    agent = create_react_agent(model=llm, tools=[calculator, get_time], prompt=SYSTEM_PROMPT)

# سه مکالمه آخر (۶ پیام: کاربر+دستیار)
chat_history = []


def analyze(text: str) -> str:
    """ارسال متن کاربر به Agent و دریافت پاسخ."""
    global chat_history

    messages = chat_history[-6:] + [{"role": "user", "content": text}]

    result = agent.invoke({"messages": messages})
    answer = result["messages"][-1].content

    chat_history.append({"role": "user", "content": text})
    chat_history.append({"role": "assistant", "content": answer})
    chat_history = chat_history[-6:]

    return answer


# ============================================================
# صدا: شنیدن (STT)
# ============================================================


def wait_for_claps() -> None:
    """
    با استفاده از یک استریم صوتی زنده (کم‌تأخیر)، منتظر می‌ماند تا
    CLAP_COUNT_REQUIRED کف‌زدن پشت‌سرهم (در بازه‌ی CLAP_WINDOW ثانیه) رخ دهد.
    این تابع تا شنیدن الگوی کامل بلاک می‌ماند و سپس برمی‌گردد.
    """
    print(f"👏 منتظر {CLAP_COUNT_REQUIRED} کف‌زدن پشت‌سرهم برای فعال‌سازی...")

    event_queue: "queue.Queue[float]" = queue.Queue()
    last_peak_time = [0.0]

    def audio_callback(indata, frames, time_info, status):
        if status:
            print("⚠️ وضعیت استریم صدا:", status)

        volume = float(np.max(np.abs(indata)))
        now = time.time()

        if volume > CLAP_THRESHOLD and (now - last_peak_time[0]) > CLAP_MIN_GAP:
            last_peak_time[0] = now
            event_queue.put(now)

    with sd.InputStream(samplerate=FS, channels=1, dtype="int16", callback=audio_callback):
        clap_times = []

        while True:
            try:
                t = event_queue.get(timeout=CLAP_WINDOW)
            except queue.Empty:
                # مدت زیادی صدایی نیومد؛ شمارش رو صفر می‌کنیم
                clap_times = []
                continue

            clap_times.append(t)
            # فقط کف‌زدن‌هایی که داخل بازه‌ی زمانی مجاز هستن رو نگه می‌داریم
            clap_times = [ct for ct in clap_times if t - ct <= CLAP_WINDOW]

            print(f"👏 کف‌زدن شناسایی شد ({len(clap_times)}/{CLAP_COUNT_REQUIRED})")

            if len(clap_times) >= CLAP_COUNT_REQUIRED:
                print("🚀 الگوی کف‌زدن کامل شد! فعال‌سازی...")
                return


def listen_full_sentence() -> str:
    """
    با یک استریم صوتی پیوسته (نه با باز و بستن مکرر ضبط) صحبت کاربر را
    می‌گیرد. اول نویز محیط را می‌سنجد، بعد تا SILENCE_LIMIT ثانیه سکوت
    ادامه‌ی ضبط می‌دهد، سپس متن را برمی‌گرداند.

    نکته‌ی مهم: نسخه‌ی قبلی هر ۰.۱ ثانیه یک استریم جدید باز/بسته می‌کرد که
    روی درایورهای قدیمی‌تر ویندوز (MME) بعد از استفاده از یک استریم دیگر
    (مثل تشخیص کف‌زدن) می‌تواند در sd.wait() برای همیشه گیر کند. این نسخه
    فقط یک استریم باز می‌کند، دقیقاً مثل wait_for_claps که مشکلی نداشت.
    """
    chunk_duration = 0.1
    blocksize = int(chunk_duration * FS)
    silence_limit = 3.0
    calibration_blocks = 6  # تقریباً ۰.۶ ثانیه‌ی اول برای سنجش نویز محیط
    silence_margin = 250
    max_wait_for_speech = 10.0

    chunks = []
    ambient_samples = []
    state = {
        "calibrated": False,
        "silence_threshold": None,
        "started_speaking": False,
        "silence_time": 0.0,
        "waited_time": 0.0,
        "max_volume": 0.0,
        "done": False,
    }

    def audio_callback(indata, frames, time_info, status):
        if status:
            print("⚠️ وضعیت استریم صدا:", status)

        if state["done"]:
            return

        chunks.append(indata.copy())
        volume = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
        state["max_volume"] = max(state["max_volume"], volume)

        # --- مرحله‌ی کالیبراسیون نویز محیط ---
        if not state["calibrated"]:
            ambient_samples.append(volume)
            if len(ambient_samples) >= calibration_blocks:
                ambient_rms = float(np.mean(ambient_samples))
                state["silence_threshold"] = ambient_rms + silence_margin
                state["calibrated"] = True
                print(f"🔧 نویز محیط: {ambient_rms:.0f}  |  آستانه‌ی صحبت: {state['silence_threshold']:.0f}")
            return

        # --- مرحله‌ی تشخیص صحبت/سکوت ---
        if volume > state["silence_threshold"]:
            state["started_speaking"] = True
            state["silence_time"] = 0.0
        elif state["started_speaking"]:
            state["silence_time"] += chunk_duration
        else:
            state["waited_time"] += chunk_duration

        if state["started_speaking"] and state["silence_time"] >= silence_limit:
            state["done"] = True
        elif not state["started_speaking"] and state["waited_time"] > max_wait_for_speech:
            state["done"] = True

    print("🎙️ شروع ضبط... (صحبت کنید)")

    with sd.InputStream(samplerate=FS, channels=1, dtype="int16", blocksize=blocksize, callback=audio_callback):
        while not state["done"]:
            sd.sleep(50)

    if not state["started_speaking"]:
        print(f"⚠️ هیچ صدایی بالاتر از آستانه شنیده نشد (بیشترین سطح ثبت‌شده: {state['max_volume']:.0f})")

    if not chunks:
        return ""

    audio_data = np.concatenate(chunks)
    sf.write("voice.wav", audio_data, FS, subtype="PCM_16")

    print(f"⏹️ ضبط تمام شد (بیشترین سطح صدا: {state['max_volume']:.0f}). در حال تبدیل صدا به متن...")

    with sr.AudioFile("voice.wav") as source:
        audio_data = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio_data, language="fa-IR")
        print("📝 متن:", text)
        return text
    except sr.UnknownValueError:
        print("❌ صدا قابل تشخیص نبود.")
        return ""
    except sr.RequestError as e:
        print("❌ خطای Google Speech:", e)
        return ""


# ============================================================
# صدا: گفتن (TTS)
# ============================================================

pygame.mixer.init()


def speak(text: str) -> None:
    async def _speak():
        communicate = edge_tts.Communicate(text=text, voice=TTS_VOICE)
        await communicate.save("speech.mp3")

    asyncio.run(_speak())

    pygame.mixer.music.load("speech.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

    pygame.mixer.music.unload()


# ============================================================
# رابط کاربری (Tkinter)
# ============================================================

BG_COLOR = "#10131a"
CARD_COLOR = "#1a1f2b"
ACCENT_COLOR = "#4fd1c5"
TEXT_COLOR = "#eef1f6"
SUBTEXT_COLOR = "#8892a6"
FONT_NAME = "Vazirmatn"  # اگر نصب نیست، به‌صورت خودکار به فونت پیش‌فرض سیستم فال‌بک می‌شود


class BeMaxWindow:
    """پنجره‌ی کوچک و تمیز که هنگام فعال شدن دستیار باز می‌شود."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Be Max")
        self.root.geometry("420x320")
        self.root.configure(bg=BG_COLOR)
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)
        self.root.withdraw()  # در ابتدا مخفی

        self._build_ui()

    def _build_ui(self):
        outer = tk.Frame(self.root, bg=BG_COLOR)
        outer.pack(expand=True, fill="both", padx=16, pady=16)

        card = tk.Frame(outer, bg=CARD_COLOR)
        card.pack(expand=True, fill="both")

        # نقطه‌ی وضعیت (سبز = فعال)
        top_row = tk.Frame(card, bg=CARD_COLOR)
        top_row.pack(fill="x", padx=20, pady=(18, 4))

        self.dot_canvas = tk.Canvas(top_row, width=14, height=14, bg=CARD_COLOR, highlightthickness=0)
        self.dot = self.dot_canvas.create_oval(2, 2, 12, 12, fill=ACCENT_COLOR, outline="")
        self.dot_canvas.pack(side="right")

        title_label = tk.Label(
            top_row, text="Be Max", font=(FONT_NAME, 13, "bold"), fg=TEXT_COLOR, bg=CARD_COLOR
        )
        title_label.pack(side="right", padx=8)

        # وضعیت فعلی (مثلاً "در حال گوش دادن...")
        self.status_label = tk.Label(
            card, text="آماده", font=(FONT_NAME, 11), fg=ACCENT_COLOR, bg=CARD_COLOR, justify="right"
        )
        self.status_label.pack(fill="x", padx=20, pady=(6, 14))

        # متنی که کاربر گفته
        tk.Label(
            card, text="شما گفتید:", font=(FONT_NAME, 9), fg=SUBTEXT_COLOR, bg=CARD_COLOR, anchor="e"
        ).pack(fill="x", padx=20)

        self.user_label = tk.Label(
            card,
            text="—",
            font=(FONT_NAME, 11),
            fg=TEXT_COLOR,
            bg=CARD_COLOR,
            wraplength=360,
            justify="right",
            anchor="e",
        )
        self.user_label.pack(fill="x", padx=20, pady=(2, 14))

        # پاسخ دستیار
        tk.Label(
            card, text="Be Max:", font=(FONT_NAME, 9), fg=SUBTEXT_COLOR, bg=CARD_COLOR, anchor="e"
        ).pack(fill="x", padx=20)

        self.answer_label = tk.Label(
            card,
            text="—",
            font=(FONT_NAME, 11),
            fg=ACCENT_COLOR,
            bg=CARD_COLOR,
            wraplength=360,
            justify="right",
            anchor="e",
        )
        self.answer_label.pack(fill="x", padx=20, pady=(2, 10))

    # ---------- عملیات نمایشی ----------

    def show(self):
        self.root.deiconify()
        self.root.lift()
        self.refresh()

    def hide(self):
        self.root.withdraw()
        self.refresh()

    def set_status(self, text: str, color: str = ACCENT_COLOR):
        self.status_label.config(text=text, fg=color)
        self.refresh()

    def set_user_text(self, text: str):
        self.user_label.config(text=text if text else "—")
        self.refresh()

    def set_answer_text(self, text: str):
        self.answer_label.config(text=text if text else "—")
        self.refresh()

    def refresh(self):
        self.root.update_idletasks()
        self.root.update()


def speak_and_show(win: BeMaxWindow, text: str):
    """پاسخ را هم در UI نشان می‌دهد و هم با صدا می‌خواند."""
    win.set_answer_text(text)
    win.set_status("در حال صحبت...", ACCENT_COLOR)
    speak(text)


def ask_user(win: BeMaxWindow) -> str:
    """یک جمله از کاربر می‌گیرد و در UI نشان می‌دهد."""
    win.set_status("در حال گوش دادن...", "#f6ad55")
    text = listen_full_sentence()
    win.set_user_text(text)
    return text


def is_resolved(text: str) -> bool:
    return any(phrase in text for phrase in RESOLVED_PHRASES)


def extract_rating(text: str) -> str:
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        num = int(digits)
        if 1 <= num <= 10:
            return str(num)
    # اعداد فارسی نوشتاری رایج
    persian_numbers = {
        "یک": "1", "دو": "2", "سه": "3", "چهار": "4", "پنج": "5",
        "شش": "6", "هفت": "7", "هشت": "8", "نه": "9", "ده": "10",
    }
    for word, num in persian_numbers.items():
        if word in text:
            return num
    return "نامشخص"


# ============================================================
# جریان یک نوبت مکالمه‌ی کامل با کاربر
# ============================================================


def run_session(win: BeMaxWindow):
    win.show()
    win.set_user_text("—")
    win.set_answer_text("—")

    speak_and_show(win, "سلام، من بی مکس هستم. چه مشکلی دارید؟")

    user_text = ask_user(win)

    while True:
        if not user_text:
            speak_and_show(win, "متوجه نشدم، لطفاً دوباره بگویید.")
            user_text = ask_user(win)
            continue

        if is_resolved(user_text):
            break

        win.set_status("در حال فکر کردن...", "#f6ad55")
        try:
            answer = analyze(user_text)
        except Exception as e:
            print("❌ خطای Agent:", e)
            answer = "متأسفم، مشکلی در پردازش پیش آمد. لطفاً دوباره تلاش کنید."

        speak_and_show(win, answer)
        user_text = ask_user(win)

    # --- جمع‌بندی و امتیازدهی ---
    speak_and_show(win, "خوشحالم که مشکلتون حل شد. لطفاً از ۱ تا ۱۰ به این گفتگو امتیاز بدهید.")
    rating_text = ask_user(win)
    rating = extract_rating(rating_text)

    if rating != "نامشخص":
        speak_and_show(win, f"ممنون از امتیاز {rating} شما. روز خوبی داشته باشید!")
    else:
        speak_and_show(win, "ممنون از وقتی که گذاشتید. روز خوبی داشته باشید!")

    win.set_status("پایان مکالمه", SUBTEXT_COLOR)
    win.refresh()
    time.sleep(1.5)
    win.hide()


# ============================================================
# حلقه‌ی اصلی
# ============================================================


def main():
    pygame.init()
    win = BeMaxWindow()

    # همه‌چیز عمداً در یک ترد (synchronous) اجرا می‌شود. win.refresh()
    # خودش root.update() را صدا می‌زند تا پنجره در همان تردی که ضبط و
    # پخش صدا انجام می‌شود به‌روزرسانی شود. فراخوانی متدهای Tkinter از
    # تردهای مختلف (مثلاً با threading.Thread) امن نیست و باعث می‌شود
    # پنجره اصلاً باز نشود؛ به همین دلیل اینجا از آن استفاده نمی‌کنیم.
    #
    # تشخیص کف‌زدن (wait_for_claps) از sd.InputStream استفاده می‌کند که
    # صدا را در پس‌زمینه‌ی خودِ PortAudio می‌خواند، نه یک ترد پایتونی
    # دستی، و هیچ تماسی با Tkinter ندارد؛ پس مشکلی ایجاد نمی‌کند.
    while True:
        wait_for_claps()
        run_session(win)


if __name__ == "__main__":
    main()