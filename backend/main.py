from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tutor_engine import ask_tutor

app = FastAPI(title="UPSC Tutor AI")

# ✅ Enable CORS (important for browser-based apps)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # later restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Question(BaseModel):
    question: str

@app.get("/")
def home():
    return {"status": "UPSC Tutor API running"}

@app.post("/ask")
def ask(q: Question):
    result = ask_tutor(q.question)
    return result
