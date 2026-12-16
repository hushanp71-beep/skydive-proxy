import json
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests

app = FastAPI(title="Skydive Vision Proxy")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)


class VisionRequest(BaseModel):
    prompt: str
    imageBase64: str
    mimeType: str = "image/jpeg"


@app.get("/health")
def health():
    return {"ok": True, "has_server_key": bool(GEMINI_API_KEY)}


@app.post("/vision-step")
def vision_step(req: VisionRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503, detail="Server GEMINI_API_KEY not configured"
        )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": req.prompt},
                    {
                        "inline_data": {
                            "mime_type": req.mimeType,
                            "data": req.imageBase64,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        },
    }

    resp = requests.post(
        f"{GEMINI_URL}?key={GEMINI_API_KEY}",
        json=payload,
        timeout=45,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    data = resp.json()
    raw_text = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return {"raw": raw_text}