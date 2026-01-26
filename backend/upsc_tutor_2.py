import torch
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
warnings.filterwarnings('ignore')

# =========================
# Configuration - UPDATED WITH YOUR PATHS
# =========================

INDEX_PATH = "../data/indexes/class6_ss.faiss"
META_PATH = "../data/indexes/class6_ss_meta.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Fits 6GB VRAM

TOP_K = 10
SIMILARITY_THRESHOLD = 0.25
MAX_NEW_TOKENS = 400
MAX_CONTEXT_LENGTH = 1500

# =========================
# Load resources
# =========================

print(f"Loading FAISS index from {INDEX_PATH}...")
index = faiss.read_index(INDEX_PATH)

print(f"Loading metadata from {META_PATH}...")
with open(META_PATH, 'r', encoding='utf-8') as f:
    metadata = json.load(f)

# Ensure metadata is in correct format
if isinstance(metadata, dict):
    # If it's a dict with 'chunks' key
    if 'chunks' in metadata:
        documents = metadata['chunks']
    # If it's a dict with indices as keys
    elif all(k.isdigit() for k in metadata.keys()):
        documents = [metadata[str(i)] for i in range(len(metadata))]
    else:
        documents = list(metadata.values())
elif isinstance(metadata, list):
    documents = metadata
else:
    raise ValueError(f"Unknown metadata format: {type(metadata)}")

print(f"Loaded {len(documents)} document chunks")
print(f"Sample chunk: {documents[0][:100]}..." if documents else "No documents loaded")

print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

print(f"Loading LLM ({LLM_MODEL})...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_8bit=True,
    low_cpu_mem_usage=True
)
model.eval()
print("✓ All models loaded successfully!")

# =========================
# Query intelligence - UPSC specific
# =========================

def classify_query(query: str):
    """Classify UPSC questions for better retrieval"""
    q = query.lower().strip()
    
    # UPSC question patterns
    patterns = {
        "definition": ["what is", "define", "meaning of", "concept of", "who is", "what are"],
        "explanation": ["explain", "describe", "discuss", "elaborate", "what do you understand by"],
        "process": ["how", "process", "steps", "procedure", "mechanism"],
        "reasoning": ["why", "reasons", "causes", "factors", "account for"],
        "comparison": ["compare", "contrast", "difference", "similarities", "distinguish"],
        "significance": ["significance", "importance", "relevance", "impact", "role"],
        "analysis": ["analyze", "critically examine", "evaluate", "assess"],
        "historical": ["when", "which year", "period", "timeline", "chronology"]
    }
    
    for qtype, keywords in patterns.items():
        if any(keyword in q for keyword in keywords):
            return qtype
    
    # Check for UPSC marker words
    upsc_markers = ["upsc", "prelims", "mains", "examine", "comment", "justify"]
    if any(marker in q for marker in upsc_markers):
        return "upsc_general"
    
    return "general"

# =========================
# Retrieval layer - Enhanced for NCERT
# =========================

def retrieve_context(query, top_k=TOP_K):
    """Retrieve relevant NCERT chunks with metadata awareness"""
    qtype = classify_query(query)
    print(f"  Query type: {qtype}")
    
    # Encode query
    q_emb = embedder.encode([query], normalize_embeddings=True)
    
    # Search in FAISS index
    scores, indices = index.search(np.array(q_emb), top_k * 2)  # Get more for filtering
    
    # Process results
    chunks = []
    for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if score < SIMILARITY_THRESHOLD:
            continue
        
        # Get document chunk
        if idx < len(documents):
            chunk_data = documents[idx]
            
            # Handle different metadata formats
            if isinstance(chunk_data, dict):
                # If chunk has 'text' and metadata
                chunk_text = chunk_data.get('text', '')
                chunk_meta = {k: v for k, v in chunk_data.items() if k != 'text'}
            elif isinstance(chunk_data, str):
                chunk_text = chunk_data
                chunk_meta = {}
            else:
                continue
            
            # Skip if text is too short
            if len(chunk_text.strip()) < 20:
                continue
            
            # Calculate relevance score (combine semantic score with type match)
            relevance_score = float(score)
            
            # Boost score for definition queries with short, precise answers
            if qtype == "definition" and len(chunk_text.split()) < 100:
                relevance_score *= 1.2
            
            # Boost for historical queries with dates/years
            if qtype == "historical" and any(word in chunk_text.lower() for word in ['year', 'century', 'ad', 'bc']):
                relevance_score *= 1.1
            
            chunks.append({
                'score': relevance_score,
                'text': chunk_text,
                'metadata': chunk_meta,
                'original_score': float(score)
            })
    
    if not chunks:
        print("  No chunks found above threshold")
        return None
    
    print(f"  Found {len(chunks)} relevant chunks")
    
    # Sort by relevance score
    chunks.sort(key=lambda x: x['score'], reverse=True)
    
    # Apply query-type specific filtering
    filtered_chunks = []
    
    if qtype == "definition":
        # Prefer concise, direct definitions
        filtered_chunks = [c for c in chunks if len(c['text'].split()) < 150]
    elif qtype == "process":
        # Look for sequential information
        process_keywords = ['first', 'then', 'next', 'finally', 'step', 'phase']
        filtered_chunks = [c for c in chunks if any(kw in c['text'].lower() for kw in process_keywords)]
    elif qtype == "comparison":
        # Look for comparative language
        comp_keywords = ['while', 'whereas', 'however', 'on the other hand', 'similar', 'different']
        filtered_chunks = [c for c in chunks if any(kw in c['text'].lower() for kw in comp_keywords)]
    else:
        filtered_chunks = chunks
    
    # If filtering removed all chunks, use original chunks
    if not filtered_chunks:
        filtered_chunks = chunks[:top_k]
    
    # Select top chunks without exceeding length limit
    selected_chunks = []
    total_length = 0
    
    for chunk in filtered_chunks[:top_k]:
        text = chunk['text']
        text_length = len(text.split())
        
        if total_length + text_length > MAX_CONTEXT_LENGTH:
            if not selected_chunks:  # If first chunk is too long, take part of it
                words = text.split()[:100]
                selected_chunks.append(' '.join(words))
            break
        
        selected_chunks.append(text)
        total_length += text_length
    
    if not selected_chunks:
        return None
    
    # Add metadata context if available
    context_text = "\n\n".join(selected_chunks)
    
    # Add source information from metadata if present
    if filtered_chunks[0].get('metadata'):
        meta = filtered_chunks[0]['metadata']
        source_info = []
        if 'source' in meta:
            source_info.append(f"Source: {meta['source']}")
        if 'chapter' in meta:
            source_info.append(f"Chapter: {meta['chapter']}")
        if source_info:
            context_text = f"[From: {', '.join(source_info)}]\n\n" + context_text
    
    print(f"  Selected {len(selected_chunks)} chunks ({total_length} words)")
    return context_text

# =========================
# Prompt engineering - NCERT UPSC specific
# =========================

def build_prompt(question, context):
    """Build UPSC-specific prompt with NCERT context"""
    
    system_prompt = """You are an expert UPSC tutor specializing in NCERT-based answers.
Your task is to provide comprehensive, accurate answers suitable for UPSC preparation.
Use ONLY the provided NCERT context. Do not add external knowledge.
Structure your answer clearly for maximum marks."""

    answer_guidelines = """**Answer Guidelines:**
1. Start with a clear introduction/definition
2. Present main points in logical order
3. Include relevant examples/facts from context
4. Use simple, clear language
5. Conclude appropriately
6. Keep answer focused and concise"""

    prompt = f"""{system_prompt}

{answer_guidelines}

**NCERT CONTEXT:**
{context}

**QUESTION:**
{question}

**STRUCTURED ANSWER:**"""
    
    return prompt

# =========================
# Generation with safety checks
# =========================

def generate_answer(prompt):
    """Generate answer with memory management"""
    try:
        # Truncate if too long
        inputs = tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=2048
        ).to(model.device)
        
        # Generate
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.3,
                top_p=0.92,
                repetition_penalty=1.15,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                num_beams=1,  # Use 1 for speed, increase for better quality if VRAM allows
                no_repeat_ngram_size=3
            )
        
        # Decode
        full_output = tokenizer.decode(output[0], skip_special_tokens=True)
        
        # Extract answer part
        if "**STRUCTURED ANSWER:**" in full_output:
            answer = full_output.split("**STRUCTURED ANSWER:**")[-1].strip()
        elif "STRUCTURED ANSWER:" in full_output:
            answer = full_output.split("STRUCTURED ANSWER:")[-1].strip()
        elif "ANSWER:" in full_output:
            answer = full_output.split("ANSWER:")[-1].strip()
        else:
            # Remove the prompt if it appears in output
            if prompt in full_output:
                answer = full_output.replace(prompt, "").strip()
            else:
                answer = full_output.strip()
        
        # Clean up
        answer = answer.replace("</s>", "").replace("<s>", "").replace("<pad>", "")
        
        # Ensure answer is not empty
        if not answer or len(answer.split()) < 10:
            return "I couldn't generate a proper answer. Please try rephrasing your question."
        
        return answer
        
    except torch.cuda.OutOfMemoryError:
        return "⚠️ GPU memory limit reached. Please try a simpler question."
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return "⚠️ Out of memory. Please restart or use smaller model."
        return f"⚠️ Runtime error: {str(e)}"
    except Exception as e:
        return f"⚠️ Error generating answer: {str(e)}"

# =========================
# Main tutor function
# =========================

def tutor_answer(question, debug=False):
    """Main function to answer UPSC questions"""
    print(f"\n🎓 Question: {question}")
    
    # Retrieve context
    context = retrieve_context(question)
    
    if debug and context:
        print("\n📚 Retrieved Context Preview:")
        print("-" * 50)
        print(context[:500] + "..." if len(context) > 500 else context)
        print("-" * 50)
    
    if not context:
        return "❌ I couldn't find relevant NCERT content for this question. Please try:\n1. Rephrasing your question\n2. Asking about a different topic\n3. Checking if the topic is covered in Class 6 Social Science NCERT"
    
    # Build prompt
    prompt = build_prompt(question, context)
    
    if debug:
        print(f"\n📝 Prompt length: {len(prompt)} characters")
        print(f"📝 Context length: {len(context.split())} words")
    
    # Generate answer
    answer = generate_answer(prompt)
    
    return answer

# =========================
# Interactive CLI
# =========================

def display_welcome():
    """Display welcome message"""
    print("\n" + "="*70)
    print("📚 UPSC NCERT TUTOR AI - Class 6 Social Science")
    print("="*70)
    print("\nFeatures:")
    print("  • NCERT Class 6 Social Science content")
    print("  • UPSC-focused answer structuring")
    print("  • Context-aware responses")
    print("  • Memory-efficient for 6GB GPU")
    print("\nCommands: 'debug' - toggle debug mode, 'exit' - quit")
    print("="*70)

def main():
    """Main interactive loop"""
    display_welcome()
    
    debug_mode = False
    
    while True:
        try:
            print("\n" + "-"*50)
            query = input("\n🎓 Your Question: ").strip()
            
            if not query:
                continue
                
            if query.lower() in ["exit", "quit", "bye"]:
                print("\n📚 Happy studying! Goodbye!")
                break
                
            if query.lower() == "debug":
                debug_mode = not debug_mode
                status = "ON" if debug_mode else "OFF"
                print(f"\n🔧 Debug mode: {status}")
                continue
            
            print("\n" + "="*70)
            print("🤔 Thinking...")
            
            answer = tutor_answer(query, debug=debug_mode)
            
            print("\n" + "="*70)
            print("📝 NCERT-BASED ANSWER:")
            print("="*70)
            print(answer)
            print("="*70)
            
        except KeyboardInterrupt:
            print("\n\n🛑 Interrupted. Type 'exit' to quit.")
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            print("Please try again or restart the application.")

# =========================
# Test function
# =========================

def test_sample_questions():
    """Test with sample UPSC/NCERT questions"""
    test_questions = [
        "What is the solar system?",
        "Explain the rotation and revolution of Earth.",
        "What are the different types of maps?",
        "Describe the major landforms of the Earth.",
        "What is democracy?"
    ]
    
    print("\n🧪 Testing with sample questions...")
    print("="*70)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. Question: {question}")
        answer = tutor_answer(question, debug=False)
        print(f"\nAnswer: {answer[:200]}..." if len(answer) > 200 else f"\nAnswer: {answer}")
        print("-"*70)

if __name__ == "__main__":
    # Uncomment to run tests
    # test_sample_questions()
    
    # Run interactive mode
    main()