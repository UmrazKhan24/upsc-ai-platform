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

# ---------- Load NCERT Brain ----------
print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ---------- Load LLM ----------
print("Loading LLM...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    load_in_4bit=True,
    trust_remote_code=True
)

model.eval()

# ---------- Query Type Detection ----------
def is_definition_query(q):
    q = q.lower().strip()
    starters = ("what is", "what are", "define", "meaning of", "definition of")
    return q.startswith(starters)

# ---------- Tutor-Mode Retrieval ----------
def retrieve_context(query, top_k=8):
    q_emb = embedder.encode([query], normalize_embeddings=True)
    scores, indices = index.search(np.array(q_emb), top_k)

    scored = [(float(s), documents[i]["text"]) for s, i in zip(scores[0], indices[0])]
    scored.sort(key=lambda x: x[0], reverse=True)

    print("\n[DEBUG] Similarity scores:", [round(s[0], 3) for s in scored])

    top_score = scored[0][0]

    # ❌ Out of NCERT domain
    if top_score < 0.32:
        return None, top_score

    definition_mode = is_definition_query(query)
    filtered = []

    for score, text in scored:
        if definition_mode:
            if score >= 0.34:
                filtered.append(text)
        else:
            if top_score >= 0.52 and score >= 0.44:
                filtered.append(text)
            elif top_score < 0.52 and score >= 0.38:
                filtered.append(text)

    context = "\n\n".join(filtered[:4])
    return context, top_score

# ---------- Tutor Prompt ----------
def build_prompt(question, context):
    return f"""
You are an intelligent NCERT-based tutor.

Your job is to TEACH clearly, logically, and in a well-structured way.

Guidelines:
- Use the content as your factual base.
- You may rephrase, reorganize, and connect ideas naturally.
- Stay strictly on the topic.
- Do not introduce unrelated subjects.
- Do not invent facts.
- Do not use casual conversation.
- Explain like a good school teacher.
- Ensure completeness and conceptual clarity.

CONTENT:
{context}

QUESTION:
{question}

ANSWER (start directly):
"""

# ---------- Generation ----------
def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=350,
            temperature=0.25,
            top_p=0.9,
            repetition_penalty=1.12,
            eos_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    if "ANSWER" in decoded:
        decoded = decoded.split("ANSWER")[-1]

    # Hard cleanup
    decoded = re.sub(r"(Human:|Assistant:|CONTENT:|QUESTION:).*", "", decoded, flags=re.S)
    decoded = decoded.strip()

    # Prevent broken endings
    if len(decoded) > 40 and decoded[-1] not in ".!?":
        decoded = decoded.rsplit(" ", 1)[0] + "."

    return decoded

# ---------- Tutor Engine ----------
print("\n🎓 UPSC Tutor AI (Tutor Mode) Ready. Type 'exit' to quit.\n")

while True:
    query = input("Ask UPSC Tutor: ").strip()
    if query.lower() == "exit":
        break

    context, top_score = retrieve_context(query)

    if context is None or len(context.strip()) < 180:
        print("\n---------------- AI Answer ----------------\n")
        print("This topic is not clearly covered in the current NCERT content.")
        print("\n-------------------------------------------\n")
        continue

    prompt = build_prompt(query, context)
    answer = generate_answer(prompt)

    print("\n---------------- AI Answer ----------------\n")
    print(answer)
    print("\n-------------------------------------------\n")
