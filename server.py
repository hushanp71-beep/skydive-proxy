import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests

app = FastAPI(title="Skydive Vision & Planner Proxy")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

HTTP_SESSION = requests.Session()


class PlanRequest(BaseModel):
    command: str
    uid: Optional[str] = None
    deviceId: Optional[str] = None
    activeWindowTitle: Optional[str] = None
    openWindows: Optional[List[str]] = None
    installedApps: Optional[List[str]] = None
    recentHistory: Optional[List[Dict[str, str]]] = None
    tone: Optional[str] = "friendly"


class VisionRequest(BaseModel):
    prompt: str
    imageBase64: str
    mimeType: str = "image/jpeg"
    uid: Optional[str] = None
    deviceId: Optional[str] = None
    activeWindowTitle: Optional[str] = None
    openWindows: Optional[List[str]] = None
    installedApps: Optional[List[str]] = None
    recentHistory: Optional[List[Dict[str, str]]] = None
    screenWidth: Optional[int] = None
    screenHeight: Optional[int] = None
    cursorX: Optional[int] = None
    cursorY: Optional[int] = None
    stepNumber: Optional[int] = None
    previousActions: Optional[List[str]] = None
    isGuideMode: Optional[bool] = None
    tone: Optional[str] = "friendly"


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "Skydive Vision & Planner Proxy",
        "endpoints": ["/health", "/plan", "/vision-step", "/analyze"],
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "has_server_key": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
    }


def _tone_instruction(tone: Optional[str]) -> str:
    t = (tone or "friendly").strip().lower()
    if t == "formal":
        return (
            "Tone: polite, crisp, respectful ('aap' style in Hinglish or polite English). "
            "Never use 'bhai', 'bro', 'yaar', or 'boss'."
        )
    if t == "normal":
        return (
            "Tone: clear, natural, everyday helpful assistant. "
            "Avoid slang like 'bhai', 'bro', or 'boss'."
        )
    return (
        "Tone: warm, natural friend-like tone matching the user's language "
        "(casual Romanized Hindi if user writes Hinglish, casual English if English). "
        "Keep it short (1 sentence). NEVER use robotic phrasing or the word 'boss'."
    )


def _parse_json_safe(raw_text: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return fallback


def _call_gemini(payload: Dict[str, Any], timeout: int = 35, retry_waits=(0.8, 1.6, 0.0)) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503, detail="Server GEMINI_API_KEY not configured"
        )

    resp = None
    for wait in retry_waits:
        try:
            resp = HTTP_SESSION.post(
                f"{GEMINI_URL}?key={GEMINI_API_KEY}",
                json=payload,
                timeout=timeout,
            )
            if resp.status_code in (429, 502, 503, 504) and wait > 0:
                print(f"[GEMINI] {resp.status_code}, retrying in {wait}s...", flush=True)
                time.sleep(wait)
                continue
            break
        except requests.RequestException as e:
            if wait > 0:
                time.sleep(wait)
                continue
            raise HTTPException(status_code=502, detail=f"Gemini request failed: {e}")

    if resp is None:
        raise HTTPException(status_code=502, detail="No response from Gemini")
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    return resp.json()


def _extract_text(data: Dict[str, Any]) -> tuple[str, Optional[str]]:
    candidates = data.get("candidates") or []
    if not candidates:
        block_reason = (data.get("promptFeedback") or {}).get(
            "blockReason", "No response"
        )
        return "", str(block_reason)
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return (parts[0].get("text", "") if parts else ""), None


def _build_plan_prompt(req: PlanRequest) -> str:
    open_wins = (req.openWindows or [])[:18]
    installed = (req.installedApps or [])[:80]
    history = (req.recentHistory or [])[-5:]

    return f"""You are Flash, an intelligent Windows laptop desktop agent planner.
Convert ANY natural command (Hinglish, English, Hindi, voice-to-text typos, slang) into STRICT JSON (no markdown).
{_tone_instruction(req.tone)}
Always reply in the same language style as the user's command (use Latin letters for Hinglish, never Devanagari unless the user used Devanagari).

Context:
- Active Window: {req.activeWindowTitle or 'Desktop'}
- Open Windows: {json.dumps(open_wins, ensure_ascii=False)}
- Installed Apps (sample): {json.dumps(installed, ensure_ascii=False)}
- Recent History (oldest to newest): {json.dumps(history, ensure_ascii=False)}
- User Command: {req.command}

Return JSON with this exact schema:
{{
  "mode": "execute" | "vision" | "ask" | "reply",
  "reply": "Short natural human reply confirming action or answering user",
  "needs_confirm": false,
  "confirm_reason": "",
  "vision_goal": "",
  "steps": []
}}

Modes:
- "execute": use "steps" (1 to 5 ordered steps). Fastest!
- "vision": use when user refers to what is currently visible on screen ("screen par kya khula hai", "ye button click kar", "save par click kar", "green wala app khol", "kahan hai dikha"). Put full clear instruction in "vision_goal" (and guide_only=true only if user asks to highlight/show where without clicking).
- "ask": use when the target is genuinely ambiguous (e.g., "wo doosra app khol" when multiple apps are open). Put a short clarifying question in "reply".
- "reply": greetings, casual chat, or "kya kar sakte ho" questions. Put natural answer in "reply".

Allowed step objects inside "steps":
- {{"action":"open_app","app":"Exact app or site name"}}
- {{"action":"open_and_do","app":"App name","goal":"What to do inside that app after opening"}}
- {{"action":"close_app","app":"App name"}}
- {{"action":"close_all_apps"}}
- {{"action":"minimize_all"}}
- {{"action":"web_search","engine":"google"|"youtube"|"pinterest","query":"clean search query"}}
- {{"action":"youtube_play","query":"song or video name"}}
- {{"action":"open_url","url":"https://..."}}
- {{"action":"media","cmd":"playpause"|"next"|"prev"|"stop"}}
- {{"action":"volume","level":50}} OR {{"action":"volume","dir":"up"|"down"|"mute"}}
- {{"action":"brightness","level":60}} OR {{"action":"brightness","dir":"up"|"down"}}
- {{"action":"scroll","amount":-600}} (positive = up, negative = down)
- {{"action":"window","cmd":"minimize"|"maximize"|"snap_left"|"snap_right"|"switch_tab"|"new_tab"|"close_tab"|"reopen_tab"|"close_all_tabs"|"close_active"|"new_desktop"|"next_desktop"|"prev_desktop"|"fullscreen"}}
- {{"action":"power","cmd":"shutdown"|"restart"|"cancel"|"sleep"|"hibernate"|"lock"|"sign_out","seconds":15}}
- {{"action":"system","cmd":"stats_all"|"stats_battery"|"stats_ram"|"stats_disk"|"screenshot"|"clipboard"|"task_manager"|"recycle_open"|"recycle_empty"|"wifi"|"bluetooth"|"sound"|"display"|"night_light"|"latest_download"|"latest_screenshot"}}
- {{"action":"open_folder","folder":"Downloads"|"Documents"|"Pictures"|"Videos"|"Music"|"Desktop"}}
- {{"action":"mode_preset","mode":"gaming"|"editing"|"coding"|"study"|"movie"}}
- {{"action":"shortcut","cmd":"select_all"|"copy"|"paste"|"undo"|"redo"|"save"|"save_all"|"refresh"|"back"|"enter"|"split"|"discord_mute"|"record_toggle"}}
- {{"action":"type_text","text":"exact text","press_enter":false}}
- {{"action":"wait","seconds":2}}
- {{"action":"vision","goal":"clear instruction for screen action","guide_only":false}}

Critical rules:
1. "chrome open kar ke search kar firebase" -> web_search(engine="google", query="firebase"). NEVER web-search for local apps!
2. "screen par jo lively wallpaper app hai open kar" -> open_app(app="Lively Wallpaper") if likely installed; if unsure or fuzzy ("ye icon", "green app"), use mode="vision".
3. "WhatsApp khol aur Ricky ko hello bhej" -> open_and_do(app="WhatsApp", goal="Ricky ko hello message bhejo") and needs_confirm=true.
4. "ab isko band kar de" -> use Recent History / Active Window to pick close_app(app="...").
5. "sab apps band kar aur laptop shutdown kar" -> [close_all_apps, power(cmd="shutdown", seconds=15)] and needs_confirm=true.
6. "song band kar" -> media(cmd="playpause"). "volume chala" -> volume(dir="up"). "screen ko band kar" -> power(cmd="lock").
7. Always set needs_confirm=true for: shutdown, restart, sign_out, close_all_apps, recycle_empty, deleting files, uninstalling, sending messages/DMs/emails, payments/purchases.
8. Fix obvious Hinglish voice typos ("bhaj"="bhej", "sabee"="sab", "firestore" is a Google web search not Microsoft Store).
"""


@app.post("/plan")
def plan(req: PlanRequest):
    print(
        f"[PLAN] uid={req.uid} win={req.activeWindowTitle!r} cmd={req.command!r} tone={req.tone}",
        flush=True,
    )
    payload = {
        "contents": [{"parts": [{"text": _build_plan_prompt(req)}]}],
        "generationConfig": {"response_mime_type": "application/json"},
    }
    data = _call_gemini(payload, timeout=20, retry_waits=(0.6, 1.2, 0.0))
    raw_text, block_reason = _extract_text(data)
    if block_reason:
        return {
            "mode": "reply",
            "reply": "Is command ko safety check ne rok diya. Kuch aur bol ke try kar lo.",
            "needs_confirm": False,
            "confirm_reason": "",
            "vision_goal": "",
            "steps": [],
        }

    fallback = {
        "mode": "vision",
        "reply": "Screen dekh kar check kar raha hoon.",
        "needs_confirm": False,
        "confirm_reason": "",
        "vision_goal": req.command,
        "steps": [],
    }
    result = _parse_json_safe(raw_text, fallback)
    if result.get("mode") not in ("execute", "vision", "ask", "reply"):
        result["mode"] = "vision"
        result.setdefault("vision_goal", req.command)
    if not isinstance(result.get("steps"), list):
        result["steps"] = []
    result.setdefault("needs_confirm", False)
    result.setdefault("confirm_reason", "")
    result.setdefault("vision_goal", req.command if result["mode"] == "vision" else "")
    result.setdefault("reply", "Ho gaya.")
    return result


def _build_vision_prompt(req: VisionRequest) -> str:
    final_prompt = req.prompt
    extra_lines = []
    if "Active Window:" not in final_prompt and req.activeWindowTitle:
        extra_lines.append(f"Active Window: {req.activeWindowTitle}")
    if req.openWindows and "Open Windows:" not in final_prompt:
        extra_lines.append(f"Open Windows: {req.openWindows[:15]}")
    if req.recentHistory and "Recent History:" not in final_prompt:
        extra_lines.append(f"Recent History: {req.recentHistory[-4:]}")
    if req.screenWidth and req.screenHeight and "Screen Resolution:" not in final_prompt:
        extra_lines.append(f"Screen Resolution: {req.screenWidth}x{req.screenHeight}")
    if req.cursorX is not None and req.cursorY is not None and "Cursor:" not in final_prompt:
        extra_lines.append(f"Cursor: ({req.cursorX}, {req.cursorY})")
    if req.stepNumber is not None and "Step:" not in final_prompt:
        extra_lines.append(f"Step: {req.stepNumber}")
    if req.previousActions and "previous_actions:" not in final_prompt:
        extra_lines.append(f"previous_actions: {req.previousActions[-6:]}")
    if req.isGuideMode and "GUIDE MODE ACTIVE" not in final_prompt:
        extra_lines.append("GUIDE MODE ACTIVE: highlight only, do not click or type.")
    if "Tone:" not in final_prompt:
        extra_lines.append(_tone_instruction(req.tone))
    if extra_lines:
        final_prompt = f"{final_prompt}\n\n" + "\n".join(extra_lines)
    return final_prompt


def _run_gemini_vision(req: VisionRequest):
    print(
        f"[VISION] uid={req.uid} device={req.deviceId} step={req.stepNumber} "
        f"win={req.activeWindowTitle!r} guide={req.isGuideMode}",
        flush=True,
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _build_vision_prompt(req)},
                    {
                        "inline_data": {
                            "mime_type": req.mimeType,
                            "data": req.imageBase64,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"response_mime_type": "application/json"},
    }
    data = _call_gemini(payload, timeout=40, retry_waits=(0.8, 1.6, 0.0))
    raw_text, block_reason = _extract_text(data)
    if block_reason:
        return {
            "action": "answer",
            "answer": f"Screen result safety check ne rok diya ({block_reason}).",
            "reason": block_reason,
        }
    return _parse_json_safe(
        raw_text,
        {"action": "answer", "answer": raw_text.strip() or "Screen dekh liya.", "reason": "Text response"},
    )


@app.post("/vision-step")
def vision_step(req: VisionRequest):
    return _run_gemini_vision(req)


@app.post("/analyze")
def analyze(req: VisionRequest):
    return _run_gemini_vision(req)
