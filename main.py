import time
import uuid
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import OLLAMA_BASE_URL, DEFAULT_MODEL

app = FastAPI(title="LLM API (OpenAI-compatible)")


# --- Request models ---

class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None


# --- Response models ---

class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage


# --- Endpoint ---

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    model = request.model or DEFAULT_MODEL
    messages = [{"role": m.role, "content": m.content}
                for m in request.messages]

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {},
    }
    if request.temperature is not None:
        payload["options"]["temperature"] = request.temperature
    if request.max_tokens is not None:
        payload["options"]["num_predict"] = request.max_tokens

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=120.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Ollama error: {e}")

    data = resp.json()
    reply = data["message"]

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=data["model"],
        choices=[
            Choice(
                index=0,
                message=Message(role=reply["role"], content=reply["content"]),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_tokens=data.get("prompt_eval_count", 0) +
            data.get("eval_count", 0),
        ),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8456, reload=True)
