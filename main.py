from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import httpx
import os

# Upstream LLM generate endpoint (override via env).
LLM_GENERATE_URL = os.environ.get("LLM_GENERATE_URL", "http://localhost:8080/api/generate")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/generate")
async def proxy_generate(request: Request):
    data = await request.json()
    async with httpx.AsyncClient() as client:
        response = await client.post(
            LLM_GENERATE_URL,
            json=data,
            timeout=60.0
        )
        return response.json()

@app.get("/health")
async def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)
