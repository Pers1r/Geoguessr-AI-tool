"""
GeoGuessr AI Assistant  —  powered by Google Gemini (free tier)
================================================================
Requirements:
    pip install customtkinter pillow google-genai

Get a FREE API key (no credit card needed):
    https://aistudio.google.com  →  "Get API key"

Usage:
    python geoguessr_assistant.py
"""

import customtkinter as ctk
from PIL import Image, ImageGrab
import threading
import time
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types


# ── Appearance ────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Constants ─────────────────────────────────────────────────────────────────
SESSION_DIR         = Path("geo_session_images")
SCREENSHOT_INTERVAL = 5    # seconds between screenshots
AI_SEND_INTERVAL    = 15   # seconds between AI queries
MAX_IMAGES_PER_CALL = 4    # most-recent screenshots merged into one image
IMG_SEND_WIDTH      = 1280 # resize width before sending
AI_MODEL            = "gemini-2.5-flash"

# ── Colours ───────────────────────────────────────────────────────────────────
C_BG      = "#0f1117"
C_PANEL   = "#181d27"
C_CARD    = "#1e2433"
C_BORDER  = "#2a3045"
C_ACCENT  = "#00d4aa"
C_ACCENT2 = "#f5a623"
C_TEXT    = "#e8eaf0"
C_MUTED   = "#6b7590"
C_DANGER  = "#e05c5c"
C_SUCCESS = "#4ecb71"

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert GeoGuessr location analyst with deep knowledge of
geography, architecture, vegetation, road markings, signage, language scripts, car
licence plates, utility pole styles, and any other visual clues in Google Street View.

Your task:
- Identify the most likely countries visible in the screenshots.
- Each country appears ONLY ONCE in the output.
- If the scene looks urban, list the most likely cities for that country with their
  own probabilities (cities within one country must sum to 1.0).
- If the scene is rural or suburban, return an empty cities list.

STRICT OUTPUT RULES:
- Return ONLY a valid JSON array. No markdown, no explanation, no extra text.
- Schema per element:
  {
    "country": "<full English country name>",
    "probability": <float 0.0-1.0>,
    "cities": [
      {"city": "<city name>", "probability": <float 0.0-1.0>},
      ...
    ]
  }
- Top-level probabilities must sum to 1.0.
- Maximum 5 country entries, sorted by probability descending.
- Maximum 3 city entries per country, sorted by probability descending.
- cities array must be [] when rural/uncertain.
- If previous guesses are provided, refine them with the new evidence.

Example (urban guess):
[
  {
    "country": "Japan",
    "probability": 0.70,
    "cities": [
      {"city": "Tokyo", "probability": 0.60},
      {"city": "Osaka", "probability": 0.25},
      {"city": "Kyoto", "probability": 0.15}
    ]
  },
  {
    "country": "South Korea",
    "probability": 0.30,
    "cities": [
      {"city": "Seoul", "probability": 0.80},
      {"city": "Busan", "probability": 0.20}
    ]
  }
]

Example (rural guess):
[
  {"country": "Finland", "probability": 0.75, "cities": []},
  {"country": "Estonia", "probability": 0.25, "cities": []}
]"""


# ── Image helpers ─────────────────────────────────────────────────────────────

def ensure_session_dir():
    SESSION_DIR.mkdir(exist_ok=True)


def clear_session_dir():
    if SESSION_DIR.exists():
        shutil.rmtree(SESSION_DIR)
    SESSION_DIR.mkdir()


def image_to_pil(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if img.width > IMG_SEND_WIDTH:
        ratio = IMG_SEND_WIDTH / img.width
        img   = img.resize((IMG_SEND_WIDTH, int(img.height * ratio)), Image.LANCZOS)
    return img


def merge_images(paths: list[str]) -> Image.Image:
    """Stack multiple screenshots vertically into a single image."""
    images = [image_to_pil(p) for p in paths]
    if len(images) == 1:
        return images[0]
    w            = max(img.width  for img in images)
    h            = sum(img.height for img in images)
    merged       = Image.new("RGB", (w, h), color=(20, 20, 20))
    y = 0
    for img in images:
        merged.paste(img, (0, y))
        y += img.height
    return merged


# ── Response parser ───────────────────────────────────────────────────────────

def parse_ai_response(text: str) -> list[dict]:
    """Robustly extract and validate the JSON array from Gemini's response."""

    def _extract(raw: str) -> list[dict]:
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("Not a list")
        result = []
        for item in data:
            if "country" not in item or "probability" not in item:
                continue
            cities = []
            for c in item.get("cities", []):
                if "city" in c and "probability" in c:
                    cities.append({
                        "city":        str(c["city"]),
                        "probability": float(c["probability"]),
                    })
            result.append({
                "country":     str(item["country"]),
                "probability": float(item["probability"]),
                "cities":      cities,
            })
        return result

    # Try 1: whole response is already valid JSON
    try:
        return _extract(text.strip())
    except Exception:
        pass

    # Try 2: strip markdown fences then parse
    cleaned = re.sub(r"```[\w]*", "", text).replace("`", "").strip()
    try:
        return _extract(cleaned)
    except Exception:
        pass

    # Try 3: grab from first [ to last ]
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end > start:
        try:
            return _extract(text[start:end + 1])
        except Exception:
            pass

    raise ValueError(f"Could not extract JSON from: {text[:300]}")


# ── AI call ───────────────────────────────────────────────────────────────────

def submit_to_ai(
    api_key: str,
    image_paths: list[str],
    previous_guesses: list[dict],
) -> list[dict]:
    client = genai.Client(api_key=api_key)
    merged = merge_images(image_paths[-MAX_IMAGES_PER_CALL:])

    prompt_lines = [
        f"Merged image contains {min(len(image_paths), MAX_IMAGES_PER_CALL)} GeoGuessr screenshot(s).",
    ]
    if previous_guesses:
        prompt_lines.append(
            f"\nPrevious round analysis:\n{json.dumps(previous_guesses, indent=2)}"
            "\n\nRefine using the new merged image."
        )
    else:
        prompt_lines.append("\nFirst analysis of this round.")
    prompt_lines.append("\nReturn ONLY the JSON array.")

    response = client.models.generate_content(
        model=AI_MODEL,
        contents=[merged, "\n".join(prompt_lines)],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=2048,
        ),
    )

    return parse_ai_response(response.text)


# ── Main window ───────────────────────────────────────────────────────────────

class GeoApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("GeoGuessr AI Assistant")
        self.geometry("500x820")
        self.resizable(False, False)
        self.configure(fg_color=C_BG)

        self._running    = False
        self._thread     = None
        self._guesses    = []
        self._img_paths  = []
        self._shot_count = 0
        self._ai_count   = 0
        self._show_key   = False

        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):

        # ── Header ──────────────────────────────────────────────────────────
        header = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=64)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="◉", font=("Courier New", 24),
                     text_color=C_ACCENT).place(x=16, y=18)
        ctk.CTkLabel(header, text="GeoGuessr  AI",
                     font=("Courier New", 18, "bold"),
                     text_color=C_TEXT).place(x=48, y=20)
        self._status_dot = ctk.CTkLabel(
            header, text="●  IDLE",
            font=("Courier New", 10), text_color=C_MUTED)
        self._status_dot.place(relx=1.0, x=-14, y=22, anchor="ne")

        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")

        # ── API key ──────────────────────────────────────────────────────────
        key_frame = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=58)
        key_frame.pack(fill="x")
        key_frame.pack_propagate(False)

        ctk.CTkLabel(key_frame,
                     text="GOOGLE AI STUDIO KEY  —  free at aistudio.google.com",
                     font=("Courier New", 8), text_color=C_MUTED).place(x=14, y=6)

        self._api_key_var = ctk.StringVar()
        self._api_entry = ctk.CTkEntry(
            key_frame, textvariable=self._api_key_var,
            placeholder_text="AIza…", show="•",
            font=("Courier New", 11),
            fg_color=C_CARD, border_color=C_BORDER, text_color=C_TEXT,
            width=368, height=28,
        )
        self._api_entry.place(x=14, y=24)

        ctk.CTkButton(
            key_frame, text="👁", width=34, height=28,
            fg_color=C_CARD, hover_color=C_BORDER,
            font=("Courier New", 13),
            command=self._toggle_key_visibility,
        ).place(x=386, y=24)

        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")

        # ── Preview ──────────────────────────────────────────────────────────
        preview_wrap = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=128)
        preview_wrap.pack(fill="x")
        preview_wrap.pack_propagate(False)

        self._preview_lbl = ctk.CTkLabel(
            preview_wrap, text="[ No screenshot yet ]",
            font=("Courier New", 10), text_color=C_MUTED,
            fg_color=C_CARD, corner_radius=6,
            width=472, height=110,
        )
        self._preview_lbl.place(relx=0.5, rely=0.5, anchor="center")

        # ── Stats ────────────────────────────────────────────────────────────
        stats = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=46)
        stats.pack(fill="x")
        stats.pack_propagate(False)

        self._var_shots  = ctk.StringVar(value="0")
        self._var_rounds = ctk.StringVar(value="0")
        self._var_next   = ctk.StringVar(value="—")

        for label, var, pos in [
            ("SCREENSHOTS",   self._var_shots,  0.18),
            ("AI QUERIES",    self._var_rounds, 0.50),
            ("NEXT QUERY IN", self._var_next,   0.82),
        ]:
            f = ctk.CTkFrame(stats, fg_color="transparent")
            f.place(relx=pos, rely=0.5, anchor="center")
            ctk.CTkLabel(f, text=label, font=("Courier New", 8),
                         text_color=C_MUTED).pack()
            ctk.CTkLabel(f, textvariable=var, font=("Courier New", 14, "bold"),
                         text_color=C_ACCENT).pack()

        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")

        # ── Error banner ─────────────────────────────────────────────────────
        self._error_frame = ctk.CTkFrame(self, fg_color="#3a1a1a",
                                         corner_radius=0, height=0)
        self._error_frame.pack(fill="x")
        self._error_frame.pack_propagate(False)
        self._error_lbl = ctk.CTkLabel(
            self._error_frame, text="",
            font=("Courier New", 9), text_color=C_DANGER,
            wraplength=476, justify="left",
        )
        self._error_lbl.pack(padx=12, pady=4, anchor="w")

        # ── Results header ────────────────────────────────────────────────────
        rh = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=30)
        rh.pack(fill="x")
        rh.pack_propagate(False)
        ctk.CTkLabel(rh, text="  COUNTRY PREDICTIONS",
                     font=("Courier New", 10, "bold"),
                     text_color=C_MUTED, anchor="w").place(x=0, y=6)

        # ── Results scroll ────────────────────────────────────────────────────
        self._results_frame = ctk.CTkScrollableFrame(
            self, fg_color=C_BG, corner_radius=0,
            scrollbar_button_color=C_BORDER,
            scrollbar_button_hover_color=C_ACCENT,
        )
        self._results_frame.pack(fill="both", expand=True)

        ctk.CTkLabel(
            self._results_frame,
            text="Start a session to see predictions here.",
            font=("Courier New", 10), text_color=C_MUTED,
        ).pack(pady=30)

        # ── Bottom control ────────────────────────────────────────────────────
        ctrl = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=72)
        ctrl.pack(fill="x", side="bottom")
        ctrl.pack_propagate(False)

        self._start_btn = ctk.CTkButton(
            ctrl,
            text="▶  START SESSION",
            font=("Courier New", 13, "bold"),
            fg_color=C_ACCENT, hover_color="#00b890",
            text_color="#0f1117",
            width=300, height=42, corner_radius=8,
            command=self._toggle,
        )
        self._start_btn.place(relx=0.5, rely=0.5, anchor="center")

    # ── Key visibility ────────────────────────────────────────────────────────

    def _toggle_key_visibility(self):
        self._show_key = not self._show_key
        self._api_entry.configure(show="" if self._show_key else "•")

    # ── Start / Stop ──────────────────────────────────────────────────────────

    def _toggle(self):
        if not self._running:
            self._start()
        else:
            self._stop()

    def _start(self):
        if not self._api_key_var.get().strip():
            self._show_error("Please enter your Google AI Studio API key before starting.")
            return
        self._hide_error()
        self._running    = True
        self._shot_count = 0
        self._ai_count   = 0
        self._img_paths  = []
        self._guesses    = []
        self._api_entry.configure(state="disabled")
        clear_session_dir()
        self._clear_results()
        self._update_status("RUNNING", C_SUCCESS)
        self._start_btn.configure(text="■  STOP SESSION",
                                  fg_color=C_DANGER, hover_color="#c04040",
                                  text_color=C_TEXT)
        threading.Thread(target=self._session_loop, daemon=True).start()
        self._tick_countdown(AI_SEND_INTERVAL)

    def _stop(self):
        self._running = False
        self._update_status("IDLE", C_MUTED)
        self._api_entry.configure(state="normal")
        self._start_btn.configure(text="▶  START SESSION",
                                  fg_color=C_ACCENT, hover_color="#00b890",
                                  text_color="#0f1117")
        self._var_next.set("—")
        clear_session_dir()
        self._img_paths = []

    # ── Session loop ──────────────────────────────────────────────────────────

    def _session_loop(self):
        api_key      = self._api_key_var.get().strip()
        last_ai_time = time.time()

        while self._running:
            path = self._take_screenshot()
            if path:
                self._img_paths.append(path)
                self._shot_count += 1
                self.after(0, self._var_shots.set, str(self._shot_count))
                self.after(0, self._update_preview, path)

            if time.time() - last_ai_time >= AI_SEND_INTERVAL and self._img_paths:
                self._ai_count += 1
                self.after(0, self._var_rounds.set, str(self._ai_count))
                self.after(0, self._update_status, "QUERYING AI…", C_ACCENT2)
                self.after(0, self._hide_error)

                try:
                    results       = submit_to_ai(api_key, list(self._img_paths), list(self._guesses))
                    self._guesses = results
                    self.after(0, self._render_results, results)
                    self.after(0, self._update_status, "RUNNING", C_SUCCESS)
                except Exception as exc:
                    msg = str(exc)
                    if "API_KEY_INVALID" in msg or ("invalid" in msg.lower() and "key" in msg.lower()):
                        msg = "Invalid API key — check it at aistudio.google.com."
                    elif "quota" in msg.lower() or "429" in msg or "rate" in msg.lower():
                        msg = "Rate limit hit — waiting before retry."
                        time.sleep(30)
                    elif "permission" in msg.lower() or "403" in msg:
                        msg = "Permission denied — enable the Gemini API in your Google project."
                    self.after(0, self._show_error, msg)
                    self.after(0, self._update_status, "ERROR", C_DANGER)

                last_ai_time = time.time()

            time.sleep(SCREENSHOT_INTERVAL)

    # ── Screenshot ────────────────────────────────────────────────────────────

    def _take_screenshot(self) -> str | None:
        try:
            ensure_session_dir()
            path = SESSION_DIR / f"shot_{datetime.now().strftime('%H%M%S_%f')}.png"
            ImageGrab.grab().save(path)
            return str(path)
        except Exception as exc:
            print(f"[Screenshot error] {exc}")
            return None

    # ── Countdown ─────────────────────────────────────────────────────────────

    def _tick_countdown(self, remaining: int):
        if not self._running:
            return
        self._var_next.set(f"{remaining}s")
        self.after(1000, self._tick_countdown, remaining - 1 if remaining > 0 else AI_SEND_INTERVAL)

    # ── Results ───────────────────────────────────────────────────────────────

    def _clear_results(self):
        for w in self._results_frame.winfo_children():
            w.destroy()
        ctk.CTkLabel(self._results_frame, text="Collecting screenshots…",
                     font=("Courier New", 10), text_color=C_MUTED).pack(pady=30)

    def _render_results(self, results: list[dict]):
        for w in self._results_frame.winfo_children():
            w.destroy()

        if not results:
            ctk.CTkLabel(self._results_frame, text="No results received.",
                         font=("Courier New", 10), text_color=C_MUTED).pack(pady=30)
            return

        for i, entry in enumerate(results):
            country  = entry.get("country", "Unknown")
            prob     = entry.get("probability", 0.0)
            pct      = int(prob * 100)
            cities   = entry.get("cities", [])
            rank_col = C_ACCENT if i == 0 else (C_ACCENT2 if i == 1 else C_MUTED)

            # ── Card height: base + city rows ────────────────────────────────
            # Layout inside card:
            #   y=0..20  : top padding / rank + country + pct
            #   y=22..30 : prob bar
            #   y=32+    : city rows (14px each)
            CARD_BASE   = 42           # height with no cities
            CITY_ROW_H  = 16           # height per city line
            card_h      = CARD_BASE + len(cities) * CITY_ROW_H + (6 if cities else 0)

            card = ctk.CTkFrame(
                self._results_frame,
                fg_color=C_CARD, corner_radius=6,
                border_width=1,
                border_color=C_ACCENT if i == 0 else C_BORDER,
                height=card_h,
            )
            card.pack(fill="x", padx=10, pady=3)
            card.pack_propagate(False)

            # Rank badge
            ctk.CTkLabel(card, text=f"#{i+1}",
                         font=("Courier New", 10, "bold"),
                         text_color=rank_col, width=30).place(x=6, y=6)

            # Country name
            ctk.CTkLabel(card, text=country,
                         font=("Courier New", 12, "bold"),
                         text_color=C_TEXT, anchor="w").place(x=38, y=4)

            # Percentage
            ctk.CTkLabel(card, text=f"{pct}%",
                         font=("Courier New", 10, "bold"),
                         text_color=rank_col).place(relx=1.0, x=-10, y=5, anchor="ne")

            # Probability bar — always on row 2, no overlap possible
            BAR_X = 38
            BAR_Y = 24
            BAR_W = 420
            ctk.CTkFrame(card, fg_color=C_BORDER, corner_radius=3,
                         height=6, width=BAR_W).place(x=BAR_X, y=BAR_Y)
            ctk.CTkFrame(card, fg_color=rank_col, corner_radius=3,
                         height=6, width=max(3, int(BAR_W * prob))).place(x=BAR_X, y=BAR_Y)

            # City rows — below the bar, never touching it
            if cities:
                city_y = BAR_Y + 12
                for j, city_entry in enumerate(cities):
                    city_name = city_entry.get("city", "")
                    city_prob = city_entry.get("probability", 0.0)
                    city_pct  = int(city_prob * 100)

                    # Dot + city name
                    ctk.CTkLabel(card,
                                 text=f"  {'●' if j == 0 else '○'}  {city_name}",
                                 font=("Courier New", 9),
                                 text_color=C_ACCENT if j == 0 else C_MUTED,
                                 anchor="w").place(x=38, y=city_y)

                    # City probability
                    ctk.CTkLabel(card, text=f"{city_pct}%",
                                 font=("Courier New", 9),
                                 text_color=C_ACCENT if j == 0 else C_MUTED,
                                 ).place(relx=1.0, x=-10, y=city_y, anchor="ne")

                    city_y += CITY_ROW_H

    # ── Preview ───────────────────────────────────────────────────────────────

    def _update_preview(self, path: str):
        try:
            img = Image.open(path)
            img.thumbnail((472, 110))
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(472, 110))
            self._preview_lbl.configure(image=ctk_img, text="")
            self._preview_lbl._image_ref = ctk_img
        except Exception:
            pass

    # ── Status / error ────────────────────────────────────────────────────────

    def _update_status(self, text: str, colour: str):
        self._status_dot.configure(text=f"●  {text}", text_color=colour)

    def _show_error(self, msg: str):
        self._error_lbl.configure(text=f"⚠  {msg}")
        self._error_frame.configure(height=36)

    def _hide_error(self):
        self._error_lbl.configure(text="")
        self._error_frame.configure(height=0)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = GeoApp()
    app.mainloop()