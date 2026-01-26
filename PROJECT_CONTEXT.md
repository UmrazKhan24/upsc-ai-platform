UPSC AI Platform — Context Refresh Template
🔹 Project Vision

Build an AI-powered UPSC learning platform trained on:

NCERT

Standard books (Laxmikant, Spectrum, etc.)

PYQs

Government sources

Primary goals:

Concept clarity (NCERT depth)

UPSC relevance (Prelims + Mains)

Answer writing + revision + testing

🔹 Current Phase

Phase 1: Knowledge Base Construction

Status:

✔ Folder structure created

✔ PDFs collected (Class 6 NCERT SS)

✔ Text extraction pipeline built

✔ Advanced cleaning implemented

✔ Chunking system built

✔ Dataset builder completed

✔ JSON knowledge base ready (141 units)

Current dataset:

data/datasets/class_6_social_science.json

🔹 Data Flow Architecture
PDFs
  ↓
extract_text.py
  ↓
ncert_pipeline.py (basic cleaning)
  ↓
advanced_cleaner.py
  ↓
chunker.py
  ↓
dataset_builder.py
  ↓
JSON knowledge base

🔹 What the system can do right now

Convert NCERT PDFs → clean text

Remove junk, headers, page noise

Chunk logically

Attach metadata

Build UPSC-aligned dataset

🔹 Next Phase (now starting)

Phase 2: Intelligence Layer

Embeddings (Sentence Transformers)

Vector database (FAISS)

Semantic search

NCERT question-answering

Context injection for LLM

RAG pipeline

🔹 Hardware / Environment

OS: Windows

GPU: GTX 1660 Ti

Python venv: backend/venv

GitHub repo: upsc-ai-platform

🔹 Long-term roadmap

Multi-class NCERT ingestion

Standard books ingestion

PYQ tagging

Mains answer generator

Prelims test engine

Web app integration