"""
GeoGuessr AI Assistant  —  powered by Google Gemini (free tier)
================================================================
Requirements:
    pip install customtkinter pillow google-genai tkintermapview

Get a FREE API key (no credit card needed):
    https://aistudio.google.com  →  "Get API key"
"""

import customtkinter as ctk
from PIL import Image, ImageGrab
import threading
import time
import json
import re
import math
import shutil
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types

try:
    import tkintermapview
    MAP_AVAILABLE = True
except ImportError:
    MAP_AVAILABLE = False

# ── Appearance ────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Paths ─────────────────────────────────────────────────────────────────────
SESSION_DIR    = Path("geo_session_images")
KEY_FILE       = Path("geo_api_key.json")
IMG_SEND_WIDTH = 1280

# ── Colours ───────────────────────────────────────────────────────────────────
C_BG      = "#0f1117"
C_PANEL   = "#181d27"
C_CARD    = "#1e2433"
C_BORDER  = "#2a3045"
C_ACCENT  = "#00d4aa"
C_ACCENT2 = "#f5a623"
C_ACCENT3 = "#a78bfa"
C_TEXT    = "#e8eaf0"
C_MUTED   = "#6b7590"
C_DANGER  = "#e05c5c"
C_SUCCESS = "#4ecb71"
C_LEARN   = "#60a5fa"   # blue tint for learning mode

RANK_COLOURS = [C_ACCENT, C_ACCENT2, C_ACCENT3, C_MUTED, C_MUTED]

# ── Mode definitions ──────────────────────────────────────────────────────────
C_TEST    = "#c084fc"   # purple for testing mode

MODES = {
    "classic": {
        "label":         "Classic",
        "icon":          "🌍",
        "colour":        C_ACCENT,
        "ai_interval":   30,
        "shot_interval": 5,
        "send_all":      False,
        "desc":          "Balanced 30s queries. Default experience.",
        "prompt_extra":  "",
    },
    "extreme": {
        "label":         "Extreme",
        "icon":          "⚡",
        "colour":        C_DANGER,
        "ai_interval":   30,
        "shot_interval": 5,
        "send_all":      True,
        "desc":          "30s queries. Every screenshot is sent. AI aims for maximum precision.",
        "prompt_extra": (
            "\n\nMODE: EXTREME — The user is competing for 5000 points. "
            "Use ALL provided screenshots to build the most precise possible guess. "
            "The first image is the spawn point — the actual target location. "
            "Later images show exploration but the guess should be the spawn location. "
            "Commit to the most specific location you can identify. Be aggressive."
        ),
    },
    "tournament": {
        "label":         "Tournament",
        "icon":          "🏆",
        "colour":        C_ACCENT2,
        "ai_interval":   15,
        "shot_interval": 5,
        "send_all":      True,
        "desc":          "Instant first guess on first screenshot. All screenshots sent for refinement.",
        "prompt_extra": (
            "\n\nMODE: TOURNAMENT — The first image is the spawn point (the target location). "
            "Later images show exploration. Use all screenshots to refine your guess. "
            "Always guess the spawn location as precisely as the evidence allows."
        ),
    },
    "learning": {
        "label":         "Learning",
        "icon":          "📚",
        "colour":        C_LEARN,
        "ai_interval":   30,
        "shot_interval": 5,
        "send_all":      False,
        "desc":          "Same as Classic. Take your time, then use Why? to understand the AI's reasoning.",
        "prompt_extra":  "",
    },
    "slow": {
        "label":         "Slow",
        "icon":          "🌿",
        "colour":        "#6ee7b7",
        "ai_interval":   60,
        "shot_interval": 5,
        "send_all":      False,
        "desc":          "60s queries. Explore at your own pace without pressure.",
        "prompt_extra": (
            "\n\nMODE: SLOW — The user is exploring leisurely. "
            "Provide thoughtful, considered guesses. No rush."
        ),
    },
    "testing": {
        "label":         "Testing",
        "icon":          "🧪",
        "colour":        C_TEST,
        "ai_interval":   30,
        "shot_interval": 5,
        "send_all":      False,
        "desc":          "Full control over every parameter. Configure and test different approaches.",
        "prompt_extra":  "",
    },
}

# Testing mode config — stored separately so it survives mode switches
TESTING_CFG_DEFAULTS = {
    "send_spawn":        True,
    "fire_first":        False,
    "send_all":          False,
    "recent_n":          4,
    "merge_group":       1,       # 1 = no merging, each image separate; 0 = all into one
    "ai_interval":       30,
    "shot_interval":     5,
}
PROMPT_BASE = """You are an expert GeoGuessr analyst with deep knowledge of geography,
architecture, vegetation, road signs, language scripts, licence plates, utility poles,
and all other visual clues visible in Google Street View.

Analyse the screenshot(s) and return BOTH a country list AND map coordinates in a
single JSON object with two keys: "list" and "map".

── LIST rules ──────────────────────────────────────────────────────────────────
- Maximum 5 country entries, sorted by probability descending.
- Probabilities must sum to 1.0.
- For EVERY entry provide the nearest/most likely city or town (even rural areas).
- "near": true  → rural/suburban, near that city but not inside it.
- "near": false → appears to be inside the city itself.

── MAP rules ───────────────────────────────────────────────────────────────────
- Maximum 4 location entries, sorted by probability descending.
- Probabilities must sum to 1.0.
- "radius_km": ~15-50 for confident city, ~100-400 for regional/country guesses.
- lat/lng must be the geographic centre of your best guess area.

── STRICT OUTPUT ────────────────────────────────────────────────────────────────
Return ONLY a valid JSON object. No markdown, no explanation, no extra text.

Schema:
{
  "list": [
    {"country": "<full English name>", "probability": <0.0-1.0>, "city": "<city/town>", "near": <bool>}
  ],
  "map": [
    {"lat": <float>, "lng": <float>, "radius_km": <float>, "label": "<City, Country>", "probability": <0.0-1.0>}
  ]
}

Example:
{
  "list": [
    {"country": "Japan",       "probability": 0.70, "city": "Tokyo", "near": false},
    {"country": "South Korea", "probability": 0.30, "city": "Seoul", "near": true}
  ],
  "map": [
    {"lat": 35.68, "lng": 139.69, "radius_km": 40,  "label": "Tokyo, Japan",        "probability": 0.70},
    {"lat": 37.57, "lng": 126.98, "radius_km": 150, "label": "Seoul area, S.Korea", "probability": 0.30}
  ]
}"""

PROMPT_EXPLAIN = """You are an expert GeoGuessr analyst. The user has just seen your
location guess and wants to understand WHY you made that guess.

Explain your reasoning clearly, covering:
1. The most important visual clues you noticed (language, signs, vegetation, road markings,
   architecture, car plates, utility poles, sky colour, terrain, etc.)
2. Why those clues point to the specific country and city you guessed.
3. What other clues you were unsure about (what made you consider the other candidates).
4. Any tips the user can use to identify this location type in future rounds.

Be specific, educational, and engaging. Write in paragraphs, not bullet points.
Address the user directly."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def ensure_session_dir():
    SESSION_DIR.mkdir(exist_ok=True)

def clear_session_dir():
    if SESSION_DIR.exists():
        for f in SESSION_DIR.iterdir():
            try:
                f.unlink()
            except Exception:
                pass
    else:
        SESSION_DIR.mkdir()

def save_api_key(key: str):
    try:
        KEY_FILE.write_text(json.dumps({"key": key}))
    except Exception:
        pass

def load_api_key() -> str:
    try:
        return json.loads(KEY_FILE.read_text()).get("key", "")
    except Exception:
        return ""

def image_to_pil(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if img.width > IMG_SEND_WIDTH:
        ratio = IMG_SEND_WIDTH / img.width
        img   = img.resize((IMG_SEND_WIDTH, int(img.height * ratio)), Image.LANCZOS)
    return img

def merge_images(paths: list[str]) -> Image.Image:
    """Stack a list of images vertically into one."""
    images = [image_to_pil(p) for p in paths]
    if len(images) == 1:
        return images[0]
    w = max(i.width for i in images)
    h = sum(i.height for i in images)
    out = Image.new("RGB", (w, h), (20, 20, 20))
    y = 0
    for img in images:
        out.paste(img, (0, y))
        y += img.height
    return out


def build_ai_image(all_paths: list[str], send_all: bool, recent_n: int,
                   send_spawn: bool = True) -> tuple[Image.Image, str]:
    """
    Standard mode: returns one merged image + description string.
    send_spawn=True  → first image always included, labeled as spawn point
    send_all=True    → spawn + ALL remaining
    send_all=False   → spawn + last recent_n
    """
    if not all_paths:
        raise ValueError("No screenshots available")

    spawn = all_paths[0]
    rest  = all_paths[1:]

    if send_all:
        recent = rest
    else:
        recent = rest[-recent_n:] if len(rest) > recent_n else rest

    to_send = ([spawn] if send_spawn else []) + recent
    if not to_send:
        to_send = [spawn]   # fallback — always send at least one

    merged = merge_images(to_send)

    if len(to_send) == 1:
        if send_spawn:
            desc = "1 screenshot (spawn point only — no exploration yet)."
        else:
            desc = "1 screenshot (exploration image)."
    else:
        spawn_note = "Image 1 is the SPAWN POINT (actual target). " if send_spawn else ""
        desc = (
            f"{len(to_send)} screenshots merged. {spawn_note}"
            f"Images show the location and surrounding area."
        )
    return merged, desc


def build_ai_parts_testing(all_paths: list[str], cfg: dict) -> tuple[list, str]:
    """
    Testing mode: returns a list of PIL images (multiple parts for one API call)
    and a description. Respects all testing config flags.

    cfg keys: send_spawn, fire_first, send_all, recent_n, merge_group
    merge_group: 1 = each image separate, 0 = all into one strip, N = groups of N
    """
    if not all_paths:
        raise ValueError("No screenshots available")

    spawn = all_paths[0]
    rest  = all_paths[1:]

    # Decide which recents to include
    if cfg.get("send_all", False):
        recent = rest
    else:
        n = cfg.get("recent_n", 4)
        recent = rest[-n:] if len(rest) > n else rest

    # Build the image list
    parts_paths = []
    if cfg.get("send_spawn", True):
        parts_paths.append([spawn])   # spawn always alone as its own part

    merge_group = cfg.get("merge_group", 1)

    if merge_group == 0:
        # All recents merged into one strip
        if recent:
            parts_paths.append(recent)
    elif merge_group == 1:
        # Each image as its own separate part
        for p in recent:
            parts_paths.append([p])
    else:
        # Groups of merge_group
        for i in range(0, len(recent), merge_group):
            parts_paths.append(recent[i:i + merge_group])

    if not parts_paths:
        parts_paths = [[spawn]]   # fallback

    # Convert each group into one PIL image
    pil_parts = [merge_images(group) for group in parts_paths]

    # Build description
    total_imgs = sum(len(g) for g in parts_paths)
    n_parts    = len(pil_parts)
    spawn_note = "Image part 1 is the SPAWN POINT. " if cfg.get("send_spawn", True) else ""
    desc = (
        f"{total_imgs} screenshots sent as {n_parts} image part(s). "
        f"{spawn_note}"
        f"Merge group size: {'all-in-one' if merge_group == 0 else ('individual' if merge_group == 1 else str(merge_group))}."
    )
    return pil_parts, desc


def circle_polygon(lat, lng, radius_km, n=48):
    pts = []
    for i in range(n):
        angle = math.radians(i * 360 / n)
        dlat  = (radius_km / 111.32) * math.cos(angle)
        dlng  = (radius_km / (111.32 * math.cos(math.radians(lat)))) * math.sin(angle)
        pts.append((lat + dlat, lng + dlng))
    pts.append(pts[0])
    return pts


# ── Response parsers ──────────────────────────────────────────────────────────

def parse_combined_response(text: str) -> dict:
    raw = None
    for attempt in [text.strip(), re.sub(r"```[\w]*", "", text).replace("`", "").strip()]:
        try:
            d = json.loads(attempt)
            if isinstance(d, dict):
                raw = d
                break
        except Exception:
            pass
    if raw is None:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            try:
                raw = json.loads(text[s:e + 1])
            except Exception:
                pass
    if raw is None:
        raise ValueError(f"No JSON object found in: {text[:300]}")

    list_out = []
    for item in raw.get("list", []):
        if "country" not in item or "probability" not in item:
            continue
        list_out.append({
            "country":     str(item["country"]),
            "probability": float(item["probability"]),
            "city":        str(item.get("city", "")),
            "near":        bool(item.get("near", False)),
        })

    map_out = []
    for item in raw.get("map", []):
        if not all(k in item for k in ("lat", "lng", "radius_km", "label", "probability")):
            continue
        map_out.append({
            "lat":         float(item["lat"]),
            "lng":         float(item["lng"]),
            "radius_km":   float(item["radius_km"]),
            "label":       str(item["label"]),
            "probability": float(item["probability"]),
        })

    return {"list": list_out, "map": map_out}


# ── AI calls ──────────────────────────────────────────────────────────────────

def submit_to_ai(api_key, image_paths, previous_guesses, recent_n, model, mode_key,
                 testing_cfg: dict = None) -> dict:
    """
    recent_n: how many recent screenshots to send (besides spawn). Ignored when send_all=True.
    testing_cfg: dict of testing settings, only used when mode_key == 'testing'
    """
    mode   = MODES[mode_key]
    extra  = mode["prompt_extra"]
    system = PROMPT_BASE + extra

    client = genai.Client(api_key=api_key,
                          http_options=types.HttpOptions(timeout=90_000))

    if mode_key == "testing" and testing_cfg:
        pil_parts, img_desc = build_ai_parts_testing(image_paths, testing_cfg)
        contents = pil_parts + ["\n".join([
            f"Analysing GeoGuessr screenshots. {img_desc}",
        ])]
    else:
        merged, img_desc = build_ai_image(
            image_paths,
            send_all=mode["send_all"],
            recent_n=recent_n,
        )
        contents = [merged]

    prompt_parts = [f"Analysing GeoGuessr screenshots. {img_desc}"]
    if previous_guesses and (previous_guesses.get("list") or previous_guesses.get("map")):
        prompt_parts.append(
            f"\nPrevious analysis:\n{json.dumps(previous_guesses, indent=2)}"
            "\nRefine with the new screenshot evidence."
        )
    else:
        prompt_parts.append("\nFirst analysis of this round.")
    prompt_parts.append("\nReturn ONLY the JSON object with 'list' and 'map' keys.")

    if mode_key == "testing" and testing_cfg:
        contents = pil_parts + ["\n".join(prompt_parts)]
    else:
        contents = [merged, "\n".join(prompt_parts)]

    cfg = dict(system_instruction=system, temperature=0.2, max_output_tokens=3000)
    try:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    except Exception:
        pass

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**cfg),
    )
    return parse_combined_response(response.text)


def fetch_explanation(api_key, image_paths, guesses, question, history, model) -> str:
    """
    Fetch a learning explanation or continue a chat about the current guess.
    history = [{"role": "user"/"assistant", "text": "..."}]
    Uses Gemini multi-turn format correctly.
    """
    client = genai.Client(api_key=api_key,
                          http_options=types.HttpOptions(timeout=90_000))

    img = image_to_pil(image_paths[-1]) if image_paths else None
    ctx = (
        f"Here is the AI's current location guess:\n"
        f"{json.dumps(guesses.get('list', [])[:2], indent=2)}\n\n"
    )

    contents = []

    if not history:
        # First message: image + context + question
        parts = []
        if img:
            parts.append(img)
        parts.append(ctx + question)
        contents = parts   # single-turn, pass as list directly
    else:
        # Multi-turn: rebuild full conversation using types.Content
        # First turn includes image + context
        first_parts = []
        if img:
            first_parts.append(img)
        first_parts.append(ctx + history[0]["text"])
        contents.append(types.Content(role="user", parts=[
            types.Part.from_text(p) if isinstance(p, str) else types.Part.from_image(p)  # type: ignore
            for p in first_parts
        ]))

        for turn in history[1:]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(types.Content(
                role=role,
                parts=[types.Part.from_text(turn["text"])],
            ))

        # Current question
        contents.append(types.Content(
            role="user",
            parts=[types.Part.from_text(question)],
        ))

    cfg = dict(system_instruction=PROMPT_EXPLAIN, temperature=0.7, max_output_tokens=1500)
    try:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    except Exception:
        pass

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**cfg),
    )
    return response.text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# SETTINGS WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class SettingsWindow(ctk.CTkToplevel):

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Settings")
        self.geometry("520x560")
        self.resizable(False, False)
        self.configure(fg_color=C_BG)
        self.transient(parent)
        self.grab_set()

        self._parent = parent
        self._build()

    def _build(self):
        # ── Header ──────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="⚙  SETTINGS",
                     font=("Courier New", 15, "bold"), text_color=C_TEXT).place(x=16, y=14)
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")

        # ── Two-column body ──────────────────────────────────────────────────
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=12, pady=10)

        # Left column — scrollable mode list
        left = ctk.CTkFrame(body, fg_color="transparent", width=180)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="SESSION MODE",
                     font=("Courier New", 8, "bold"), text_color=C_MUTED,
                     anchor="w").pack(fill="x", pady=(0, 6))

        self._mode_list_frame = ctk.CTkScrollableFrame(
            left, fg_color=C_CARD, corner_radius=8, width=170,
            scrollbar_button_color=C_BORDER,
            scrollbar_button_hover_color=C_ACCENT,
        )
        self._mode_list_frame.pack(fill="both", expand=True)

        self._mode_btns = {}
        for key, m in MODES.items():
            self._mode_btns[key] = self._make_mode_row(key, m)

        # Custom modes button at bottom of list
        ctk.CTkButton(
            self._mode_list_frame,
            text="＋  Custom Mode",
            font=("Courier New", 10),
            fg_color="transparent", hover_color=C_BORDER,
            text_color=C_MUTED, border_width=1, border_color=C_BORDER,
            height=32, corner_radius=6,
            state="disabled",
        ).pack(fill="x", padx=4, pady=(6, 2))

        # Divider
        ctk.CTkFrame(body, fg_color=C_BORDER, width=1).pack(side="left", fill="y", padx=10)

        # Right column — description + model + other settings
        right = ctk.CTkFrame(body, fg_color="transparent")
        right.pack(side="left", fill="both", expand=True)

        # Mode description card
        ctk.CTkLabel(right, text="ABOUT THIS MODE",
                     font=("Courier New", 8, "bold"), text_color=C_MUTED,
                     anchor="w").pack(fill="x", pady=(0, 6))

        self._desc_card = ctk.CTkFrame(right, fg_color=C_CARD, corner_radius=8, height=90)
        self._desc_card.pack(fill="x")
        self._desc_card.pack_propagate(False)

        self._desc_icon  = ctk.CTkLabel(self._desc_card, text="",
                                         font=("Courier New", 22))
        self._desc_icon.place(x=12, y=16)
        self._desc_title = ctk.CTkLabel(self._desc_card, text="",
                                         font=("Courier New", 13, "bold"),
                                         text_color=C_TEXT, anchor="w")
        self._desc_title.place(x=46, y=10)
        self._desc_text  = ctk.CTkLabel(self._desc_card, text="",
                                         font=("Courier New", 9),
                                         text_color=C_MUTED,
                                         wraplength=250, justify="left", anchor="nw")
        self._desc_text.place(x=46, y=32)

        ctk.CTkFrame(right, fg_color=C_BORDER, height=1).pack(fill="x", pady=(10, 0))

        # Model
        ctk.CTkLabel(right, text="AI MODEL",
                     font=("Courier New", 8, "bold"), text_color=C_MUTED,
                     anchor="w").pack(fill="x", pady=(10, 4))
        self._model_var = ctk.StringVar(value=self._parent._model)
        ctk.CTkOptionMenu(
            right, variable=self._model_var,
            values=["gemini-2.5-flash", "gemini-3-flash-preview",
                    "gemini-2.5-flash-lite", "gemini-2.0-flash"],
            width=250, height=28,
            fg_color=C_CARD, button_color=C_BORDER,
            text_color=C_TEXT, font=("Courier New", 10),
            command=lambda v: setattr(self._parent, "_model", v),
        ).pack(anchor="w")

        ctk.CTkFrame(right, fg_color=C_BORDER, height=1).pack(fill="x", pady=(10, 0))

        # Intervals (read-only)
        ctk.CTkLabel(right, text="INTERVALS  (set by mode)",
                     font=("Courier New", 8, "bold"), text_color=C_MUTED,
                     anchor="w").pack(fill="x", pady=(10, 4))
        irow = ctk.CTkFrame(right, fg_color="transparent")
        irow.pack(anchor="w")
        self._ai_lbl   = ctk.CTkLabel(irow, text="", font=("Courier New", 10),
                                       text_color=C_TEXT)
        self._ai_lbl.pack(side="left", padx=(0, 16))
        self._shot_lbl = ctk.CTkLabel(irow, text="", font=("Courier New", 10),
                                       text_color=C_TEXT)
        self._shot_lbl.pack(side="left")

        ctk.CTkFrame(right, fg_color=C_BORDER, height=1).pack(fill="x", pady=(10, 0))

        # Screenshots per query
        ctk.CTkLabel(right, text="RECENT SCREENSHOTS PER QUERY",
                     font=("Courier New", 8, "bold"), text_color=C_MUTED,
                     anchor="w").pack(fill="x", pady=(10, 4))
        ctk.CTkLabel(right, text="(Classic/Slow/Learning: spawn + this many recent)\n"
                                  "(Extreme/Tournament: spawn + ALL, this is ignored)",
                     font=("Courier New", 7), text_color=C_MUTED,
                     anchor="w", justify="left").pack(anchor="w")
        self._imgs_var = ctk.StringVar(value=str(self._parent._recent_n))
        ctk.CTkSegmentedButton(
            right, values=["2", "4", "6", "8"],
            variable=self._imgs_var,
            width=160, height=26,
            fg_color=C_CARD, selected_color=C_ACCENT,
            selected_hover_color="#00b890",
            unselected_color=C_CARD, unselected_hover_color=C_BORDER,
            text_color="#0f1117", font=("Courier New", 10),
            command=lambda v: setattr(self._parent, "_recent_n", int(v)),
        ).pack(anchor="w")

        # Init description for current mode
        self._refresh_desc()
        self._refresh_interval_labels()

    def _make_mode_row(self, key: str, m: dict) -> ctk.CTkButton:
        """Create a compact list-row button for a mode."""
        selected = (key == self._parent._active_mode)
        btn = ctk.CTkButton(
            self._mode_list_frame,
            text=f"{m['icon']}  {m['label']}",
            font=("Courier New", 11, "bold"),
            height=36, corner_radius=6,
            anchor="w",
            fg_color=m["colour"] if selected else "transparent",
            hover_color=m["colour"],
            text_color="#0f1117" if selected else C_TEXT,
            border_width=0,
            command=lambda k=key: self._select_mode(k),
        )
        btn.pack(fill="x", padx=4, pady=2)
        return btn

    def _select_mode(self, key: str):
        if key == "testing":
            # Open config window — applying it will set the mode
            self._open_testing_config()
            return

        self._parent._active_mode   = key
        m = MODES[key]
        self._parent._ai_interval   = m["ai_interval"]
        self._parent._shot_interval = m["shot_interval"]

        for k, btn in self._mode_btns.items():
            mk  = MODES[k]
            sel = (k == key)
            btn.configure(
                fg_color=mk["colour"] if sel else "transparent",
                text_color="#0f1117" if sel else C_TEXT,
            )

        self._refresh_desc()
        self._refresh_interval_labels()
        self._parent._update_mode_badge()

    def _open_testing_config(self):
        p = self._parent
        if p._testing_win and p._testing_win.winfo_exists():
            p._testing_win.focus()
            return
        p._testing_win = TestingConfigWindow(p)

    def _refresh_desc(self):
        key = self._parent._active_mode
        m   = MODES[key]
        self._desc_icon.configure(text=m["icon"], text_color=m["colour"])
        self._desc_title.configure(text=m["label"], text_color=m["colour"])
        self._desc_text.configure(text=m["desc"])

    def _refresh_interval_labels(self):
        m = MODES[self._parent._active_mode]
        self._ai_lbl.configure(text=f"AI query every  {m['ai_interval']}s")
        self._shot_lbl.configure(text=f"Screenshot every  {m['shot_interval']}s")


# ══════════════════════════════════════════════════════════════════════════════
# TESTING CONFIG WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class TestingConfigWindow(ctk.CTkToplevel):
    """
    Opens when user clicks Testing in the mode list.
    All testing parameters in one window. Apply sets them live.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.title("🧪  Testing Mode — Configuration")
        self.geometry("480x620")
        self.resizable(False, False)
        self.configure(fg_color=C_BG)
        self.transient(parent)

        self.grab_set()

        self._parent = parent
        # Work on a copy so Cancel discards changes
        self._cfg = dict(parent._testing_cfg)
        self._build()

    # ── helpers ───────────────────────────────────────────────────────────────

    def _section(self, text: str):
        ctk.CTkFrame(self._body, fg_color=C_BORDER, height=1).pack(fill="x", pady=(10, 0))
        ctk.CTkLabel(self._body, text=text,
                     font=("Courier New", 8, "bold"), text_color=C_MUTED,
                     anchor="w").pack(fill="x", pady=(6, 2))

    def _row(self, label: str, widget_fn):
        f = ctk.CTkFrame(self._body, fg_color="transparent")
        f.pack(fill="x", pady=3)
        ctk.CTkLabel(f, text=label, font=("Courier New", 10),
                     text_color=C_TEXT, width=220, anchor="w").pack(side="left")
        widget_fn(f)
        return f

    # ── build ─────────────────────────────────────────────────────────────────

    def _build(self):
        # Header
        hdr = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="🧪  Testing Mode",
                     font=("Courier New", 15, "bold"), text_color=C_TEST).place(x=16, y=14)
        ctk.CTkLabel(hdr, text="Configure every parameter",
                     font=("Courier New", 9), text_color=C_MUTED).place(x=16, y=34)
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")

        # Scrollable body
        self._body = ctk.CTkScrollableFrame(
            self, fg_color=C_BG, corner_radius=0,
            scrollbar_button_color=C_BORDER,
            scrollbar_button_hover_color=C_TEST,
        )
        self._body.pack(fill="both", expand=True, padx=16)

        # ── Image selection ───────────────────────────────────────────────────
        self._section("IMAGE SELECTION")

        # Send spawn
        self._spawn_var = ctk.BooleanVar(value=self._cfg["send_spawn"])
        self._row("Include spawn (1st screenshot)", lambda f: ctk.CTkCheckBox(
            f, text="", variable=self._spawn_var, width=30,
            fg_color=C_TEST, hover_color="#a855f7", checkmark_color="#0f1117",
            command=lambda: self._cfg.update(send_spawn=self._spawn_var.get()),
        ).pack(side="left"))

        # Fire first immediately
        self._fire_var = ctk.BooleanVar(value=self._cfg["fire_first"])
        self._row("Send first query immediately", lambda f: ctk.CTkCheckBox(
            f, text="", variable=self._fire_var, width=30,
            fg_color=C_TEST, hover_color="#a855f7", checkmark_color="#0f1117",
            command=lambda: self._cfg.update(fire_first=self._fire_var.get()),
        ).pack(side="left"))

        # Send all
        self._all_var = ctk.BooleanVar(value=self._cfg["send_all"])
        self._row("Send ALL screenshots (ignore slider)", lambda f: ctk.CTkCheckBox(
            f, text="", variable=self._all_var, width=30,
            fg_color=C_TEST, hover_color="#a855f7", checkmark_color="#0f1117",
            command=self._on_send_all_toggle,
        ).pack(side="left"))

        # Recent N slider
        self._section("RECENT SCREENSHOTS TO SEND  (ignored if Send All is on)")
        self._recent_val = ctk.CTkLabel(self._body,
                                         text=f"{self._cfg['recent_n']}",
                                         font=("Courier New", 13, "bold"),
                                         text_color=C_TEST)
        self._recent_val.pack(anchor="w")

        self._recent_slider = ctk.CTkSlider(
            self._body, from_=0, to=30, number_of_steps=30,
            width=380, fg_color=C_BORDER, progress_color=C_TEST,
            button_color=C_TEST, button_hover_color="#a855f7",
            command=self._on_recent_slide,
        )
        self._recent_slider.set(self._cfg["recent_n"])
        self._recent_slider.pack(anchor="w", pady=(2, 0))

        # ── Merge group ───────────────────────────────────────────────────────
        self._section("MERGE GROUP SIZE  (how many recents merged into one image)")

        merge_hint = ctk.CTkLabel(self._body,
                                   text="1 = each image separate  |  0 (All) = everything in one strip  |  N = groups of N",
                                   font=("Courier New", 7), text_color=C_MUTED, anchor="w")
        merge_hint.pack(fill="x")

        merge_row = ctk.CTkFrame(self._body, fg_color="transparent")
        merge_row.pack(fill="x", pady=(4, 0))

        self._merge_val = ctk.CTkLabel(merge_row,
                                        text=self._merge_display(self._cfg["merge_group"]),
                                        font=("Courier New", 13, "bold"),
                                        text_color=C_TEST, width=60)
        self._merge_val.pack(side="left")

        self._merge_slider = ctk.CTkSlider(
            merge_row, from_=0, to=15, number_of_steps=15,
            width=290, fg_color=C_BORDER, progress_color=C_TEST,
            button_color=C_TEST, button_hover_color="#a855f7",
            command=self._on_merge_slide,
        )
        self._merge_slider.set(self._cfg["merge_group"])
        self._merge_slider.pack(side="left", padx=(8, 8))

        ctk.CTkButton(
            merge_row, text="All", width=46, height=26,
            font=("Courier New", 10, "bold"),
            fg_color=C_CARD, hover_color=C_TEST,
            text_color=C_TEXT, corner_radius=6,
            command=lambda: self._set_merge(0),
        ).pack(side="left")

        # ── Timing ────────────────────────────────────────────────────────────
        self._section("AI QUERY INTERVAL (seconds)")
        self._ai_val = ctk.CTkLabel(self._body,
                                     text=f"{self._cfg['ai_interval']}s",
                                     font=("Courier New", 13, "bold"),
                                     text_color=C_TEST)
        self._ai_val.pack(anchor="w")

        self._ai_slider = ctk.CTkSlider(
            self._body, from_=5, to=120, number_of_steps=23,
            width=380, fg_color=C_BORDER, progress_color=C_TEST,
            button_color=C_TEST, button_hover_color="#a855f7",
            command=self._on_ai_slide,
        )
        self._ai_slider.set(self._cfg["ai_interval"])
        self._ai_slider.pack(anchor="w", pady=(2, 0))

        self._section("SCREENSHOT INTERVAL (seconds)")
        self._shot_val = ctk.CTkLabel(self._body,
                                       text=f"{self._cfg['shot_interval']}s",
                                       font=("Courier New", 13, "bold"),
                                       text_color=C_TEST)
        self._shot_val.pack(anchor="w")
        self._shot_slider = ctk.CTkSlider(
            self._body, from_=1, to=30, number_of_steps=29,
            width=380, fg_color=C_BORDER, progress_color=C_TEST,
            button_color=C_TEST, button_hover_color="#a855f7",
            command=self._on_shot_slide,
        )
        self._shot_slider.set(self._cfg["shot_interval"])
        self._shot_slider.pack(anchor="w", pady=(2, 0))

        # ── Footer ────────────────────────────────────────────────────────────
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")
        footer = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=56)
        footer.pack(fill="x")
        footer.pack_propagate(False)

        # Save as Custom (placeholder)
        ctk.CTkButton(
            footer, text="💾  Save as Custom Mode",
            font=("Courier New", 10),
            fg_color=C_CARD, hover_color=C_BORDER,
            text_color=C_MUTED, border_width=1, border_color=C_BORDER,
            width=190, height=34, corner_radius=8,
            state="disabled",
        ).place(x=12, rely=0.5, anchor="w")

        ctk.CTkButton(
            footer, text="Cancel", width=80, height=34,
            font=("Courier New", 11),
            fg_color=C_CARD, hover_color=C_BORDER,
            text_color=C_MUTED, corner_radius=8,
            command=self.destroy,
        ).place(relx=1.0, x=-104, rely=0.5, anchor="e")

        ctk.CTkButton(
            footer, text="✓  Apply", width=90, height=34,
            font=("Courier New", 11, "bold"),
            fg_color=C_TEST, hover_color="#a855f7",
            text_color="#0f1117", corner_radius=8,
            command=self._apply,
        ).place(relx=1.0, x=-12, rely=0.5, anchor="e")

    # ── slider callbacks ──────────────────────────────────────────────────────

    def _on_recent_slide(self, v):
        n = int(v)
        self._cfg["recent_n"] = n
        self._recent_val.configure(text=str(n))

    def _on_merge_slide(self, v):
        n = int(v)
        self._cfg["merge_group"] = n
        self._merge_val.configure(text=self._merge_display(n))

    def _set_merge(self, n: int):
        self._cfg["merge_group"] = n
        self._merge_slider.set(n)
        self._merge_val.configure(text=self._merge_display(n))

    def _on_ai_slide(self, v):
        # Snap to nearest 5
        n = max(5, round(int(v) / 5) * 5)
        self._cfg["ai_interval"] = n
        self._ai_val.configure(text=f"{n}s")

    def _on_shot_slide(self, v):
        n = int(v)
        self._cfg["shot_interval"] = n
        self._shot_val.configure(text=f"{n}s")

    def _on_send_all_toggle(self):
        v = self._all_var.get()
        self._cfg["send_all"] = v
        self._recent_slider.configure(state="disabled" if v else "normal")

    def _merge_display(self, n: int) -> str:
        if n == 0:
            return "All"
        if n == 1:
            return "1 (sep)"
        return str(n)

    # ── apply ─────────────────────────────────────────────────────────────────

    def destroy(self):
        super().destroy()
        # Give the modal lock back to the Settings window so the main app stays locked
        sw = self._parent._settings_win
        if sw and sw.winfo_exists():
            sw.grab_set()

    def _apply(self):
        self._parent._testing_cfg      = dict(self._cfg)
        self._parent._active_mode      = "testing"
        self._parent._ai_interval      = self._cfg["ai_interval"]
        self._parent._shot_interval    = self._cfg["shot_interval"]
        self._parent._update_mode_badge()
        # Refresh settings window mode list if open
        sw = self._parent._settings_win
        if sw and sw.winfo_exists():
            for k, btn in sw._mode_btns.items():
                sel = (k == "testing")
                mk  = MODES[k]
                btn.configure(
                    fg_color=mk["colour"] if sel else "transparent",
                    text_color="#0f1117" if sel else C_TEXT,
                )
            sw._refresh_desc()
            sw._refresh_interval_labels()
        self.destroy()






class LearningWindow(ctk.CTkToplevel):

    def __init__(self, parent, api_key, image_paths, guesses, model):
        super().__init__(parent)
        self.title("Why is the AI guessing this?")
        self.geometry("560x680")
        self.resizable(True, True)
        self.configure(fg_color=C_BG)
        self.transient(parent)

        self._api_key     = api_key
        self._image_paths = image_paths
        self._guesses     = guesses
        self._model       = model
        self._history     = []   # [{"role": "user"/"assistant", "text": "..."}]
        self._thinking    = False

        self._build()
        # Auto-fetch initial explanation
        self._send("Explain why you guessed this location. What visual clues did you see?",
                   auto=True)

    def _build(self):
        # Header
        hdr = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=52)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text=f"📚  Learning Mode  —  Why this guess?",
                     font=("Courier New", 13, "bold"), text_color=C_LEARN).place(x=14, y=16)
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")

        # Chat area
        self._chat_frame = ctk.CTkScrollableFrame(
            self, fg_color=C_BG, corner_radius=0,
            scrollbar_button_color=C_BORDER,
            scrollbar_button_hover_color=C_LEARN,
        )
        self._chat_frame.pack(fill="both", expand=True, padx=0)

        # Input bar
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")
        input_bar = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=62)
        input_bar.pack(fill="x", side="bottom")
        input_bar.pack_propagate(False)

        self._input_var = ctk.StringVar()
        self._input_entry = ctk.CTkEntry(
            input_bar,
            textvariable=self._input_var,
            placeholder_text="Ask a follow-up question…",
            font=("Courier New", 11),
            fg_color=C_CARD, border_color=C_BORDER, text_color=C_TEXT,
            width=420, height=34,
        )
        self._input_entry.place(x=12, y=14)
        self._input_entry.bind("<Return>", lambda e: self._on_send())

        self._send_btn = ctk.CTkButton(
            input_bar, text="Send", width=70, height=34,
            font=("Courier New", 11, "bold"),
            fg_color=C_LEARN, hover_color="#3b82f6", text_color="#0f1117",
            corner_radius=6,
            command=self._on_send,
        )
        self._send_btn.place(x=438, y=14)

    def _on_send(self):
        q = self._input_var.get().strip()
        if not q or self._thinking:
            return
        self._input_var.set("")
        self._send(q)

    def _send(self, question: str, auto: bool = False):
        self._thinking = True
        self._send_btn.configure(state="disabled", text="…")
        if not auto:
            self._add_bubble(question, role="user")
        self._add_bubble("Thinking…", role="thinking")
        threading.Thread(
            target=self._fetch, args=(question,), daemon=True
        ).start()

    def _fetch(self, question: str):
        try:
            reply = fetch_explanation(
                self._api_key,
                self._image_paths,
                self._guesses,
                question,
                self._history,
                self._model,
            )
            self._history.append({"role": "user",      "text": question})
            self._history.append({"role": "assistant",  "text": reply})
            self.after(0, self._replace_thinking, reply)
        except Exception as exc:
            self.after(0, self._replace_thinking, f"⚠ Error: {str(exc)[:200]}")
        finally:
            self.after(0, self._done_thinking)

    def _add_bubble(self, text: str, role: str):
        is_user    = role == "user"
        is_think   = role == "thinking"
        bg         = "#1e3a5f" if is_user else C_CARD
        text_col   = C_TEXT if not is_think else C_MUTED
        anchor_side = "e" if is_user else "w"
        padx       = (60, 12) if is_user else (12, 60)

        bubble = ctk.CTkFrame(self._chat_frame, fg_color=bg, corner_radius=10)
        bubble.pack(anchor=anchor_side, padx=padx, pady=4, fill="x")

        lbl = ctk.CTkLabel(
            bubble, text=text,
            font=("Courier New", 10),
            text_color=text_col,
            wraplength=380, justify="left", anchor="w",
        )
        lbl.pack(padx=12, pady=8, anchor="w")

        if is_think:
            self._thinking_bubble = (bubble, lbl)

        # Scroll to bottom
        self.after(50, self._scroll_bottom)
        return bubble, lbl

    def _replace_thinking(self, text: str):
        """Replace the 'Thinking…' bubble with the actual response."""
        try:
            bubble, lbl = self._thinking_bubble
            lbl.configure(text=text, text_color=C_TEXT)
            self._thinking_bubble = None
        except Exception:
            self._add_bubble(text, role="assistant")
        self.after(50, self._scroll_bottom)

    def _done_thinking(self):
        self._thinking = False
        self._send_btn.configure(state="normal", text="Send")

    def _scroll_bottom(self):
        try:
            self._chat_frame._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

class GeoApp(ctk.CTk):

    DEF_MODEL   = "gemini-2.5-flash"

    def __init__(self):
        super().__init__()
        self.title("GeoGuessr AI Assistant")
        self.geometry("500x860")
        self.resizable(False, False)
        self.configure(fg_color=C_BG)

        # Runtime state
        self._running       = False
        self._guesses       = {"list": [], "map": []}
        self._img_paths     = []
        self._shot_count    = 0
        self._ai_count      = 0
        self._show_key      = False
        self._mode          = "list"          # view mode: list / map
        self._active_mode   = "classic"       # session mode
        self._map_polygons  = []
        self._map_markers   = []
        self._settings_win  = None
        self._learn_win     = None
        self._testing_win   = None
        self._testing_cfg   = dict(TESTING_CFG_DEFAULTS)

        # Pulled from active mode
        self._ai_interval   = MODES["classic"]["ai_interval"]
        self._shot_interval = MODES["classic"]["shot_interval"]
        self._recent_n      = 4     # recent screenshots to send (besides spawn) for classic/slow/learning
        self._model         = self.DEF_MODEL

        self._build_ui()

        saved = load_api_key()
        if saved:
            self._api_key_var.set(saved)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ═══════════════════════════════════════════════════════════════════════════
    # UI BUILD
    # ═══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        self._build_header()
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")
        self._build_api_key_row()
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")
        self._build_preview()
        self._build_stats()
        ctk.CTkFrame(self, fg_color=C_BORDER, height=1).pack(fill="x")
        self._build_error_banner()
        self._build_results_header()
        self._build_list_panel()
        self._build_map_panel()
        self._build_control_bar()
        self._switch_view("list")

    # ── Header ────────────────────────────────────────────────────────────────

    def _build_header(self):
        hdr = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=60)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        ctk.CTkLabel(hdr, text="◉", font=("Courier New", 22),
                     text_color=C_ACCENT).place(x=14, y=17)
        ctk.CTkLabel(hdr, text="GeoGuessr  AI",
                     font=("Courier New", 17, "bold"),
                     text_color=C_TEXT).place(x=44, y=18)

        self._status_dot = ctk.CTkLabel(hdr, text="●  IDLE",
                                        font=("Courier New", 10), text_color=C_MUTED)
        self._status_dot.place(relx=1.0, x=-14, y=10, anchor="ne")

        # Mode badge (shows active session mode)
        self._mode_badge = ctk.CTkLabel(
            hdr, text="🌍  Classic",
            font=("Courier New", 9, "bold"),
            text_color=MODES["classic"]["colour"],
        )
        self._mode_badge.place(relx=1.0, x=-14, y=28, anchor="ne")

        # LIST / MAP switch
        mode_frame = ctk.CTkFrame(hdr, fg_color=C_CARD, corner_radius=6,
                                  width=120, height=28)
        mode_frame.place(relx=0.5, rely=0.5, anchor="center")
        mode_frame.pack_propagate(False)

        self._btn_list = ctk.CTkButton(
            mode_frame, text="LIST", width=56, height=24,
            font=("Courier New", 10, "bold"),
            fg_color=C_ACCENT, hover_color="#00b890", text_color="#0f1117",
            corner_radius=4, command=lambda: self._switch_view("list"),
        )
        self._btn_list.place(x=2, y=2)

        self._btn_map = ctk.CTkButton(
            mode_frame, text="MAP", width=56, height=24,
            font=("Courier New", 10, "bold"),
            fg_color="transparent", hover_color=C_BORDER, text_color=C_MUTED,
            corner_radius=4, command=lambda: self._switch_view("map"),
        )
        self._btn_map.place(x=62, y=2)

        # Settings button
        ctk.CTkButton(
            hdr, text="⚙", width=28, height=26,
            fg_color="transparent", hover_color=C_BORDER,
            font=("Courier New", 15), text_color=C_MUTED,
            command=self._open_settings,
        ).place(x=14, y=17)

    # ── API key ───────────────────────────────────────────────────────────────

    def _build_api_key_row(self):
        kf = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=54)
        kf.pack(fill="x")
        kf.pack_propagate(False)
        ctk.CTkLabel(kf, text="GOOGLE AI STUDIO KEY  —  free at aistudio.google.com",
                     font=("Courier New", 8), text_color=C_MUTED).place(x=14, y=5)
        self._api_key_var = ctk.StringVar()
        self._api_entry = ctk.CTkEntry(
            kf, textvariable=self._api_key_var,
            placeholder_text="AIza…", show="•",
            font=("Courier New", 11),
            fg_color=C_CARD, border_color=C_BORDER, text_color=C_TEXT,
            width=362, height=28,
        )
        self._api_entry.place(x=14, y=22)
        ctk.CTkButton(
            kf, text="👁", width=32, height=28,
            fg_color=C_CARD, hover_color=C_BORDER,
            font=("Courier New", 13),
            command=self._toggle_key_visibility,
        ).place(x=380, y=22)

    # ── Preview ───────────────────────────────────────────────────────────────

    def _build_preview(self):
        pw = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=118)
        pw.pack(fill="x")
        pw.pack_propagate(False)
        self._preview_lbl = ctk.CTkLabel(
            pw, text="[ No screenshot yet ]",
            font=("Courier New", 10), text_color=C_MUTED,
            fg_color=C_CARD, corner_radius=6, width=472, height=102,
        )
        self._preview_lbl.place(relx=0.5, rely=0.5, anchor="center")

    # ── Stats ─────────────────────────────────────────────────────────────────

    def _build_stats(self):
        sf = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=44)
        sf.pack(fill="x")
        sf.pack_propagate(False)
        self._var_shots  = ctk.StringVar(value="0")
        self._var_rounds = ctk.StringVar(value="0")
        self._var_next   = ctk.StringVar(value="—")
        for label, var, pos in [
            ("SCREENSHOTS",   self._var_shots,  0.18),
            ("AI QUERIES",    self._var_rounds, 0.50),
            ("NEXT QUERY IN", self._var_next,   0.82),
        ]:
            f = ctk.CTkFrame(sf, fg_color="transparent")
            f.place(relx=pos, rely=0.5, anchor="center")
            ctk.CTkLabel(f, text=label, font=("Courier New", 7),
                         text_color=C_MUTED).pack()
            ctk.CTkLabel(f, textvariable=var, font=("Courier New", 13, "bold"),
                         text_color=C_ACCENT).pack()

    # ── Error banner ──────────────────────────────────────────────────────────

    def _build_error_banner(self):
        self._error_frame = ctk.CTkFrame(self, fg_color="#3a1a1a",
                                         corner_radius=0, height=0)
        self._error_frame.pack(fill="x")
        self._error_frame.pack_propagate(False)
        self._error_lbl = ctk.CTkLabel(
            self._error_frame, text="",
            font=("Courier New", 9), text_color=C_DANGER,
            wraplength=474, justify="left",
        )
        self._error_lbl.pack(padx=12, pady=4, anchor="w")

    # ── Results header ────────────────────────────────────────────────────────

    def _build_results_header(self):
        rh = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=28)
        rh.pack(fill="x")
        rh.pack_propagate(False)
        self._results_hdr_lbl = ctk.CTkLabel(
            rh, text="  COUNTRY PREDICTIONS",
            font=("Courier New", 9, "bold"), text_color=C_MUTED, anchor="w")
        self._results_hdr_lbl.place(x=0, y=5)

    # ── List panel ────────────────────────────────────────────────────────────

    def _build_list_panel(self):
        self._list_panel = ctk.CTkScrollableFrame(
            self, fg_color=C_BG, corner_radius=0,
            scrollbar_button_color=C_BORDER,
            scrollbar_button_hover_color=C_ACCENT,
        )
        ctk.CTkLabel(self._list_panel,
                     text="Start a session to see predictions here.",
                     font=("Courier New", 10), text_color=C_MUTED).pack(pady=30)

    # ── Map panel ─────────────────────────────────────────────────────────────

    def _build_map_panel(self):
        self._map_panel = ctk.CTkFrame(self, fg_color=C_BG, corner_radius=0)
        if MAP_AVAILABLE:
            self._map_widget = tkintermapview.TkinterMapView(
                self._map_panel, corner_radius=0)
            self._map_widget.pack(fill="both", expand=True)
            self._map_widget.set_position(20, 0)
            self._map_widget.set_zoom(2)
            self._map_widget.set_tile_server(
                "https://a.tile.openstreetmap.org/{z}/{x}/{y}.png")
            self._map_legend = ctk.CTkFrame(
                self._map_panel, fg_color=C_PANEL, corner_radius=0, height=0)
            self._map_legend.pack(fill="x", side="bottom")
            self._map_legend.pack_propagate(False)
        else:
            ctk.CTkLabel(self._map_panel,
                         text="Map unavailable.\nRun:  pip install tkintermapview",
                         font=("Courier New", 11), text_color=C_MUTED).pack(expand=True)

    # ── Control bar ───────────────────────────────────────────────────────────

    def _build_control_bar(self):
        self._ctrl_frame = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=66)
        self._ctrl_frame.pack(fill="x", side="bottom")
        self._ctrl_frame.pack_propagate(False)

        self._start_btn = ctk.CTkButton(
            self._ctrl_frame,
            text="▶  START SESSION",
            font=("Courier New", 13, "bold"),
            fg_color=C_ACCENT, hover_color="#00b890",
            text_color="#0f1117",
            width=290, height=40, corner_radius=8,
            command=self._toggle,
        )
        self._start_btn.place(relx=0.5, rely=0.5, anchor="center")

        # Why? button — only visible in learning mode
        self._why_btn = ctk.CTkButton(
            self._ctrl_frame,
            text="💡  Why?",
            font=("Courier New", 11, "bold"),
            fg_color=C_LEARN, hover_color="#3b82f6",
            text_color="#0f1117",
            width=90, height=40, corner_radius=8,
            command=self._open_learning,
        )
        # placed at right, hidden by default
        self._why_btn.place(relx=1.0, x=-12, rely=0.5, anchor="e")
        self._why_btn.place_forget()

    # ═══════════════════════════════════════════════════════════════════════════
    # VIEW SWITCHING (list / map)
    # ═══════════════════════════════════════════════════════════════════════════

    def _switch_view(self, mode: str):
        if self._mode == mode:
            return
        self._mode = mode
        if mode == "list":
            self._btn_list.configure(fg_color=C_ACCENT, text_color="#0f1117")
            self._btn_map.configure(fg_color="transparent", text_color=C_MUTED)
            self._results_hdr_lbl.configure(text="  COUNTRY PREDICTIONS")
            self._map_panel.pack_forget()
            self._list_panel.pack(fill="both", expand=True,
                                  before=self._ctrl_frame)
        else:
            self._btn_map.configure(fg_color=C_ACCENT, text_color="#0f1117")
            self._btn_list.configure(fg_color="transparent", text_color=C_MUTED)
            self._results_hdr_lbl.configure(text="  MAP  —  circles show confidence area")
            self._list_panel.pack_forget()
            self._map_panel.pack(fill="both", expand=True,
                                 before=self._ctrl_frame)
            if not MAP_AVAILABLE:
                self._show_error("Install tkintermapview:  pip install tkintermapview")

    # ═══════════════════════════════════════════════════════════════════════════
    # MODE BADGE
    # ═══════════════════════════════════════════════════════════════════════════

    def _update_mode_badge(self):
        m = MODES[self._active_mode]
        self._mode_badge.configure(
            text=f"{m['icon']}  {m['label']}",
            text_color=m["colour"],
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # SETTINGS
    # ═══════════════════════════════════════════════════════════════════════════

    def _open_settings(self):
        if self._settings_win and self._settings_win.winfo_exists():
            self._settings_win.focus()
            return
        self._settings_win = SettingsWindow(self)

    # ═══════════════════════════════════════════════════════════════════════════
    # LEARNING WINDOW
    # ═══════════════════════════════════════════════════════════════════════════

    def _open_learning(self):
        if not self._guesses["list"]:
            self._show_error("No guess yet — start a session first.")
            return
        if self._learn_win and self._learn_win.winfo_exists():
            self._learn_win.focus()
            return
        self._learn_win = LearningWindow(
            self,
            self._api_key_var.get().strip(),
            list(self._img_paths),
            self._guesses,
            self._model,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # SESSION CONTROL
    # ═══════════════════════════════════════════════════════════════════════════

    def _toggle(self):
        if not self._running:
            self._start()
        else:
            self._stop()

    def _start(self):
        if not self._api_key_var.get().strip():
            self._show_error("Please enter your Google AI Studio API key.")
            return
        self._hide_error()
        save_api_key(self._api_key_var.get().strip())
        self._running     = True
        self._shot_count  = 0
        self._ai_count    = 0
        self._img_paths   = []
        self._guesses     = {"list": [], "map": []}
        self._api_entry.configure(state="disabled")
        clear_session_dir()
        self._clear_list()
        self._clear_map()
        m = MODES[self._active_mode]
        self._update_status(f"RUNNING  [{m['label']}]", C_SUCCESS)
        self._start_btn.configure(text="■  STOP SESSION",
                                  fg_color=C_DANGER, hover_color="#c04040",
                                  text_color=C_TEXT)
        # Show Why? button only in learning mode, but it stays visible after stop
        if self._active_mode == "learning":
            self._why_btn.place(relx=1.0, x=-12, rely=0.5, anchor="e")

        threading.Thread(target=self._session_loop, daemon=True).start()
        self._tick_countdown(self._ai_interval)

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
        # Why? button stays visible after stop so user can review the last guess

    # ── Session loop ──────────────────────────────────────────────────────────

    def _session_loop(self):
        api_key       = self._api_key_var.get().strip()
        is_tournament = self._active_mode == "tournament"
        is_testing    = self._active_mode == "testing"
        t_cfg         = dict(self._testing_cfg) if is_testing else None

        # Fire immediately if tournament OR testing with fire_first on
        fire_first = is_tournament or (is_testing and t_cfg.get("fire_first", False))
        last_ai_time    = time.time() if not fire_first else time.time() - self._ai_interval
        first_shot_done = False

        while self._running:
            path = self._take_screenshot()
            if path:
                self._img_paths.append(path)
                self._shot_count += 1
                self.after(0, self._var_shots.set, str(self._shot_count))
                self.after(0, self._update_preview, path)

            # Tournament / testing fire_first: trigger on very first screenshot
            should_query = time.time() - last_ai_time >= self._ai_interval
            if fire_first and not first_shot_done and self._img_paths:
                should_query = True

            if should_query and self._img_paths:
                first_shot_done = True
                self._ai_count += 1
                self.after(0, self._var_rounds.set, str(self._ai_count))
                self.after(0, self._update_status,
                           f"QUERYING AI…  [{MODES[self._active_mode]['label']}]",
                           C_ACCENT2)
                self.after(0, self._hide_error)
                try:
                    results = submit_to_ai(
                        api_key,
                        list(self._img_paths),
                        self._guesses,
                        self._recent_n,
                        self._model,
                        self._active_mode,
                        testing_cfg=t_cfg,
                    )
                    self._guesses = results
                    self.after(0, self._render, results)
                    self.after(0, self._update_status,
                               f"RUNNING  [{MODES[self._active_mode]['label']}]",
                               C_SUCCESS)
                except Exception as exc:
                    msg = str(exc)
                    print(f"[AI error] {msg}")
                    if "API_KEY_INVALID" in msg or ("invalid" in msg.lower() and "key" in msg.lower()):
                        msg = "Invalid API key — check aistudio.google.com."
                    elif "quota" in msg.lower() or "429" in msg or "rate" in msg.lower():
                        msg = "Rate limit hit — waiting 30s."
                        time.sleep(30)
                    elif "deadline" in msg.lower() or "timeout" in msg.lower() or "504" in msg:
                        msg = "Request timed out. Will retry next interval."
                    elif "permission" in msg.lower() or "403" in msg:
                        msg = "Permission denied — enable Gemini API."
                    else:
                        msg = f"Error: {msg[:120]}"
                    self.after(0, self._show_error, msg)
                    self.after(0, self._update_status, "ERROR", C_DANGER)
                last_ai_time = time.time()

            time.sleep(self._shot_interval)

    # ── Screenshot ────────────────────────────────────────────────────────────

    def _take_screenshot(self) -> str | None:
        try:
            ensure_session_dir()
            path = SESSION_DIR / f"shot_{datetime.now().strftime('%H%M%S_%f')}.png"
            ImageGrab.grab().save(path)
            return str(path)
        except Exception as e:
            print(f"[Screenshot] {e}")
            return None

    # ── Countdown ─────────────────────────────────────────────────────────────

    def _tick_countdown(self, remaining: int):
        if not self._running:
            return
        self._var_next.set(f"{remaining}s")
        nxt = remaining - 1 if remaining > 0 else self._ai_interval
        self.after(1000, self._tick_countdown, nxt)

    # ═══════════════════════════════════════════════════════════════════════════
    # RENDERING
    # ═══════════════════════════════════════════════════════════════════════════

    def _render(self, results: dict):
        self._render_list(results.get("list", []))
        self._render_map(results.get("map", []))

    # ── List ──────────────────────────────────────────────────────────────────

    def _clear_list(self):
        for w in self._list_panel.winfo_children():
            w.destroy()
        ctk.CTkLabel(self._list_panel, text="Collecting screenshots…",
                     font=("Courier New", 10), text_color=C_MUTED).pack(pady=30)

    def _render_list(self, results: list[dict]):
        for w in self._list_panel.winfo_children():
            w.destroy()
        if not results:
            ctk.CTkLabel(self._list_panel, text="No results.",
                         font=("Courier New", 10), text_color=C_MUTED).pack(pady=30)
            return

        for i, entry in enumerate(results):
            country  = entry.get("country", "Unknown")
            prob     = entry.get("probability", 0.0)
            pct      = int(prob * 100)
            city     = entry.get("city", "")
            near     = entry.get("near", False)
            rank_col = RANK_COLOURS[i] if i < len(RANK_COLOURS) else C_MUTED
            is_top   = i == 0

            city_label = f"{city}  (Near)" if (city and near) else city
            has_city   = bool(city_label)
            card_h     = (72 if has_city else 54) if is_top else (60 if has_city else 44)

            card = ctk.CTkFrame(
                self._list_panel,
                fg_color=C_CARD if not is_top else "#1a2535",
                corner_radius=8, height=card_h,
                border_width=2 if is_top else 1,
                border_color=rank_col if is_top else C_BORDER,
            )
            card.pack(fill="x", padx=8, pady=(6 if is_top else 3, 0))
            card.pack_propagate(False)

            if is_top:
                ctk.CTkFrame(card, fg_color=rank_col, corner_radius=0,
                             width=4).place(x=0, y=0, relheight=1.0)

            LEFT = 16 if is_top else 10
            ctk.CTkLabel(card, text="★" if is_top else f"#{i+1}",
                         font=("Courier New", 14 if is_top else 10, "bold"),
                         text_color=rank_col).place(x=LEFT, y=6)
            ctk.CTkLabel(card, text=country,
                         font=("Courier New", 14 if is_top else 11, "bold"),
                         text_color=C_TEXT, anchor="w").place(
                             x=LEFT + (22 if is_top else 20), y=4)
            ctk.CTkLabel(card, text=f"{pct}%",
                         font=("Courier New", 13 if is_top else 10, "bold"),
                         text_color=rank_col).place(relx=1.0, x=-12, y=5, anchor="ne")

            BAR_X = LEFT + (22 if is_top else 20)
            BAR_Y = 26 if is_top else 21
            BAR_W = 440 - BAR_X
            BAR_H = 6 if is_top else 4
            ctk.CTkFrame(card, fg_color=C_BORDER, corner_radius=3,
                         height=BAR_H, width=BAR_W).place(x=BAR_X, y=BAR_Y)
            ctk.CTkFrame(card, fg_color=rank_col, corner_radius=3,
                         height=BAR_H, width=max(BAR_H, int(BAR_W * prob))).place(x=BAR_X, y=BAR_Y)

            if has_city:
                icon     = "≈" if near else "📍"
                near_col = C_MUTED if near else rank_col
                ctk.CTkLabel(card, text=f"{icon}  {city_label}",
                             font=("Courier New", 10 if is_top else 9),
                             text_color=near_col, anchor="w").place(
                                 x=BAR_X, y=BAR_Y + BAR_H + 8)

    # ── Map ───────────────────────────────────────────────────────────────────

    def _clear_map(self):
        if not MAP_AVAILABLE:
            return
        for p in self._map_polygons:
            try:
                p.delete()
            except Exception:
                pass
        for m in self._map_markers:
            try:
                m.delete()
            except Exception:
                pass
        self._map_polygons = []
        self._map_markers  = []
        try:
            for w in self._map_legend.winfo_children():
                w.destroy()
            self._map_legend.configure(height=0)
        except Exception:
            pass

    def _render_map(self, results: list[dict]):
        if not MAP_AVAILABLE:
            return
        self._clear_map()
        if not results:
            return
        for i, entry in enumerate(results):
            lat   = entry.get("lat", 0.0)
            lng   = entry.get("lng", 0.0)
            r_km  = entry.get("radius_km", 100.0)
            label = entry.get("label", "?")
            prob  = entry.get("probability", 0.0)
            pct   = int(prob * 100)
            col   = RANK_COLOURS[i] if i < len(RANK_COLOURS) else C_MUTED

            pts  = circle_polygon(lat, lng, r_km)
            poly = self._map_widget.set_polygon(
                pts, outline_color=col, fill_color="", border_width=2, name=label)
            self._map_polygons.append(poly)

            marker = self._map_widget.set_marker(
                lat, lng, text=f"#{i+1} {pct}%",
                marker_color_circle=col, marker_color_outside=col, text_color=C_TEXT)
            self._map_markers.append(marker)

        top  = results[0]
        self._map_widget.set_position(top["lat"], top["lng"])
        r    = top.get("radius_km", 100)
        zoom = max(2, min(13, int(13 - math.log2(max(r, 1)))))
        self._map_widget.set_zoom(zoom)

        self._map_legend.configure(height=28 + 20 * len(results))
        for w in self._map_legend.winfo_children():
            w.destroy()
        for i, entry in enumerate(results):
            col = RANK_COLOURS[i] if i < len(RANK_COLOURS) else C_MUTED
            ctk.CTkLabel(
                self._map_legend,
                text=f"  #{i+1}  {entry.get('label','?')}  —  "
                     f"{int(entry.get('probability',0)*100)}%  "
                     f"(±{int(entry.get('radius_km',0))} km)",
                font=("Courier New", 9), text_color=col, anchor="w",
            ).pack(anchor="w", padx=10)

    # ═══════════════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════════════

    def _toggle_key_visibility(self):
        self._show_key = not self._show_key
        self._api_entry.configure(show="" if self._show_key else "•")

    def _update_preview(self, path: str):
        try:
            img = Image.open(path)
            img.thumbnail((472, 102))
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(472, 102))
            self._preview_lbl.configure(image=ctk_img, text="")
            self._preview_lbl._image_ref = ctk_img
        except Exception:
            pass

    def _update_status(self, text: str, colour: str):
        self._status_dot.configure(text=f"●  {text}", text_color=colour)

    def _show_error(self, msg: str):
        self._error_lbl.configure(text=f"⚠  {msg}")
        self._error_frame.configure(height=34)

    def _hide_error(self):
        self._error_lbl.configure(text="")
        self._error_frame.configure(height=0)

    def _on_close(self):
        self._running = False
        try:
            clear_session_dir()
        except Exception:
            pass
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = GeoApp()
    app.mainloop()