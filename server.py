import json
import os
import re
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests

app = FastAPI(title="Skydive Vision Proxy")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

HTTP_SESSION = requests.Session()


class VisionRequest(BaseModel):
    prompt: str
    imageBase64: str
    mimeType: str = "image/jpeg"
    uid: Optional[str] = None
    deviceId: Optional[str] = None
    activeWindowTitle: Optional[str] = None
    screenWidth: Optional[int] = None
    screenHeight: Optional[int] = None
    cursorX: Optional[int] = None
    cursorY: Optional[int] = None
    stepNumber: Optional[int] = None
    previousActions: Optional[List[str]] = None
    isGuideMode: Optional[bool] = None


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "Skydive Vision Proxy",
        "endpoints": ["/health", "/vision-step", "/analyze"],
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "has_server_key": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
    }


def _parse_json_safe(raw_text: str) -> dict:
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

    return {"action": "answer", "answer": raw_text.strip(), "reason": "Text response"}


def _build_prompt(req: VisionRequest) -> str:
    final_prompt = req.prompt
    if "Active Window:" not in final_prompt:
        extra_lines = []
        if req.activeWindowTitle:
            extra_lines.append(f"Active Window: {req.activeWindowTitle}")
        if req.screenWidth and req.screenHeight:
            extra_lines.append(f"Screen Resolution: {req.screenWidth}x{req.screenHeight}")
        if req.cursorX is not None and req.cursorY is not None:
            extra_lines.append(f"Cursor: ({req.cursorX}, {req.cursorY})")
        if req.stepNumber is not None:
            extra_lines.append(f"Step: {req.stepNumber}")
        if req.previousActions:
            extra_lines.append(f"previous_actions: {req.previousActions[-6:]}")
        if req.isGuideMode:
            extra_lines.append("GUIDE MODE ACTIVE: highlight only, do not click or type.")
        if extra_lines:
            final_prompt = f"{final_prompt}\n\n" + "\n".join(extra_lines)
    return final_prompt


def _run_gemini_vision(req: VisionRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503, detail="Server GEMINI_API_KEY not configured"
        )

    print(
        f"[VISION] uid={req.uid} device={req.deviceId} step={req.stepNumber} "
        f"win={req.activeWindowTitle!r} guide={req.isGuideMode}",
        flush=True,
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _build_prompt(req)},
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

    resp = None
    for wait in (0.8, 1.6, 0.0):
        try:
            resp = HTTP_SESSION.post(
                f"{GEMINI_URL}?key={GEMINI_API_KEY}",
                json=payload,
                timeout=40,
            )
            if resp.status_code in (429, 502, 503, 504) and wait > 0:
                print(f"[VISION] Gemini {resp.status_code}, retrying in {wait}s...", flush=True)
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

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        block_reason = (data.get("promptFeedback") or {}).get(
            "blockReason", "No response"
        )
        return {
            "action": "answer",
            "answer": f"Vision model returned no result ({block_reason}).",
            "reason": str(block_reason),
        }

    parts = (candidates[0].get("content") or {}).get("parts") or []
    raw_text = parts[0].get("text", "{}") if parts else "{}"
    return _parse_json_safe(raw_text)


@app.post("/vision-step")
def vision_step(req: VisionRequest):
    return _run_gemini_vision(req)


@app.post("/analyze")
def analyze(req: VisionRequest):
    return _run_gemini_vision(req)
