import json
import faiss
import numpy as np
import torch
import re
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------- Paths ----------
INDEX_PATH = "../data/indexes/class6_ss.faiss"
META_PATH = "../data/indexes/class6_ss_meta.json"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

print("🧠 Loading NCERT index...")
index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("🤖 Loading Tutor LLM...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    load_in_4bit=True,
    trust_remote_code=True
)

model.eval()
print("✅ Tutor engine ready.")


# ---------- Retrieval ----------
def retrieve_context(query, top_k=8):
    q_emb = embedder.encode([query], normalize_embeddings=True)
    scores, indices = index.search(np.array(q_emb), top_k)

    scored_chunks = [(float(s), documents[i]["text"]) for s, i in zip(scores[0], indices[0])]
    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    top_score = scored_chunks[0][0]

    if top_score < 0.32:
        return None, top_score

    filtered = [text for score, text in scored_chunks if score >= 0.38]

    return "\n\n".join(filtered[:4]), top_score


# ---------- Prompt ----------
def build_prompt(question, context):
    return f"""
You are a UPSC tutor.

ROLE:
Explain concepts clearly and academically.

RULES:
- Use NCERT content as the knowledge base.
- You may rephrase and organize it.
- Do NOT invent facts or modern examples.
- Stay on topic.
- Write clear, complete explanations.

CONTENT:
{context}

QUESTION:
{question}

ANSWER:
"""


# ---------- Generation ----------
def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=800,
            temperature=0.25,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    if "ANSWER:" in decoded:
        decoded = decoded.split("ANSWER:")[-1]

    decoded = re.sub(r"(Human:|Assistant:|CONTENT:|QUESTION:).*", "", decoded, flags=re.S)
    return decoded.strip()


# ---------- Main API function ----------
def ask_tutor(question: str):
    context, score = retrieve_context(question)

    if context is None or len(context) < 150:
        return {
            "answer": "This topic is not clearly covered in the current NCERT content.",
            "confidence": float(score)
        }

    prompt = build_prompt(question, context)
    answer = generate_answer(prompt)

    return {
        "answer": answer,
        "confidence": float(score)
    }
