import os
import time
import fitz
import re
import faiss
import numpy as np
import ollama

from groq import Groq
from google import genai
from google.genai import types
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Load local .env values. Streamlit Cloud values are read through st.secrets.
load_dotenv()

_gemini_client = None
_groq_client = None


def get_setting(name, default=None):
    """Read a setting from environment variables or Streamlit Secrets."""
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def _is_temporary_api_error(error):
    """Return True for errors where switching to the backup provider may help."""
    message = str(error).lower()
    temporary_terms = (
        "503", "unavailable", "429", "resource_exhausted",
        "rate limit", "timeout", "timed out", "500",
        "502", "504", "internal server"
    )
    return any(term in message for term in temporary_terms)


def _generate_with_groq(prompt):
    """Generate with Groq using a bounded request time and no hidden SDK retries."""
    global _groq_client

    api_key = get_setting("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to Streamlit Cloud Secrets."
        )

    if _groq_client is None:
        _groq_client = Groq(
            api_key=api_key,
            timeout=20.0,
            max_retries=0
        )

    model_name = get_setting(
        "GROQ_MODEL",
        "llama-3.3-70b-versatile"
    )

    response = _groq_client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1800,
    )

    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("Groq returned an empty response.")

    return answer.strip()


def _generate_with_gemini(prompt):
    """Generate with Gemini with a bounded request time and one SDK attempt."""
    global _gemini_client

    api_key = get_setting("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to Streamlit Cloud Secrets."
        )

    if _gemini_client is None:
        http_options = types.HttpOptions(
            timeout=15000,
            retry_options=types.HttpRetryOptions(attempts=1)
        )
        _gemini_client = genai.Client(
            api_key=api_key,
            http_options=http_options
        )

    model_name = get_setting("GEMINI_MODEL", "gemini-3.8-flash")
    response = _gemini_client.models.generate_content(
        model=model_name,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text.strip()


def generate_response(prompt):
    """
    Use Groq first for a faster bounded response.
    If Groq fails temporarily, try Gemini as backup.
    If both providers fail, return a clear error instead of waiting indefinitely.
    """
    provider = get_setting("LLM_PROVIDER", "groq").lower()

    # Cloud setup: Groq is the primary provider to avoid the long Gemini wait.
    # Gemini is the automatic backup.
    if provider == "groq":
        try:
            return _generate_with_groq(prompt)
        except Exception as groq_error:
            if not _is_temporary_api_error(groq_error):
                raise

            try:
                return _generate_with_gemini(prompt)
            except Exception as gemini_error:
                raise RuntimeError(
                    "Both AI services are temporarily unavailable. "
                    "Please try again shortly. "
                    f"Groq: {groq_error}; Gemini: {gemini_error}"
                ) from gemini_error

    # Optional: retain Gemini-first mode if selected in Secrets.
    if provider == "gemini":
        try:
            return _generate_with_gemini(prompt)
        except Exception as gemini_error:
            if not _is_temporary_api_error(gemini_error):
                raise

            try:
                return _generate_with_groq(prompt)
            except Exception as groq_error:
                raise RuntimeError(
                    "Both AI services are temporarily unavailable. "
                    "Please try again shortly. "
                    f"Gemini: {gemini_error}; Groq: {groq_error}"
                ) from groq_error

    # Local development option.
    if provider == "ollama":
        response = ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"].strip()

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {provider}. "
        "Use 'groq', 'gemini', or 'ollama'."
    )


def create_rag_engine(pdf_paths):

    # 1. LOAD ALL PDFS
    all_chunks = []
    chunk_sources = []
    paper_texts = {}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    for pdf_path in pdf_paths:
        document = fitz.open(pdf_path)
        paper_name = os.path.basename(pdf_path)
        paper_pages = []

        try:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text()
                text = re.sub(r"\s+", " ", text).strip()

                if not text:
                    continue

                paper_pages.append(text)
                page_chunks = splitter.split_text(text)

                for chunk in page_chunks:
                    all_chunks.append(chunk)
                    chunk_sources.append({
                        "pdf": paper_name,
                        "page": page_number
                    })
        finally:
            document.close()

        paper_texts[paper_name] = "\n\n".join(paper_pages)

    if not all_chunks:
        raise ValueError(
            "No readable text found in the uploaded PDFs."
        )

    # 2. CREATE EMBEDDINGS
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(all_chunks)
    embeddings = np.array(embeddings).astype("float32")

    # 3. CREATE FAISS INDEX
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # 4. ASK QUESTION FUNCTION
    def ask_question(question, chat_history=None):
        if chat_history is None:
            chat_history = []

        search_question = question.strip()

        short_query_map = {
            "ml": "machine learning",
            "ai": "artificial intelligence",
            "dl": "deep learning"
        }

        if search_question.lower() in short_query_map:
            search_question = short_query_map[search_question.lower()]

        question_embedding = model.encode([search_question])
        question_embedding = np.array(question_embedding).astype("float32")

        distances, indices = index.search(question_embedding, 5)

        relevant_chunks = []
        sources = []

        for i in indices[0]:
            if i < 0:
                continue

            relevant_chunks.append(all_chunks[i])
            source = chunk_sources[i]

            if source not in sources:
                sources.append(source)

        context = "\n\n".join(relevant_chunks)

        previous_conversation = ""
        for chat in chat_history[-5:]:
            previous_conversation += f"""
User:
{chat["question"]}

Assistant:
{chat["answer"]}

"""

        prompt = f"""
You are an AI Research Paper Assistant.
Answer using ONLY the Research Paper Context.

SHORT FORM MAPPINGS:
ML = Machine Learning
AI = Artificial Intelligence
DL = Deep Learning

IMPORTANT INSTRUCTIONS:
1. Give a detailed, meaningful and well-explained answer.
2. Do not give unnecessarily short answers.
3. Include all important relevant points.
4. Explain clearly using paragraphs or bullet points.
5. Use ONLY information from the research paper context.
6. Do NOT use outside knowledge.
7. Do NOT invent facts.
8. Use previous conversation to understand follow-up questions.
9. If the information is absent, respond with:
   I could not find this information in the research paper.
10. Do not answer unavailable questions using general knowledge.
11. Do not mention the context unnecessarily.
12. For simple questions such as "ML", explain the meaning and relevant
    information available in the paper.

Previous Conversation:
{previous_conversation}

Research Paper Context:
{context}

Current User Question:
{search_question}

Now provide a detailed and accurate answer based ONLY on the research paper context.
"""

        answer = generate_response(prompt)

        not_found_phrases = [
            "i could not find",
            "i couldn't find",
            "could not find",
            "couldn't find",
            "not available in the research paper",
            "not mentioned in the research paper",
            "not found in the research paper",
            "information is not available",
            "information is unavailable"
        ]

        if any(phrase in answer.lower() for phrase in not_found_phrases):
            sources = []

        return {
            "answer": answer,
            "sources": sources
        }

    # 5. SUMMARY FUNCTION
    def summarize_paper():
        full_text = "\n\n".join(all_chunks)
        max_characters = 30000

        if len(full_text) > max_characters:
            full_text = full_text[:max_characters]

        summary_prompt = f"""
You are an AI Research Paper Summarization Assistant.
Summarize the research paper using ONLY the information provided below.
Do NOT use outside knowledge. Do NOT invent facts.

Create a structured summary with exactly these sections:

## 📌 Abstract / Main Idea
Explain the main purpose, problem and overall idea of the research paper.

## 🔬 Methodology
Explain the methods, algorithms, approaches, experiments or techniques
used in the research.

## 📊 Key Findings
Explain the important results, observations or findings reported in the paper.

## ⚠️ Limitations
Mention limitations, challenges, weaknesses or constraints that are
explicitly discussed or clearly stated in the paper.

## 🎯 Conclusion
Explain the main conclusion and overall takeaway of the research paper.

IMPORTANT:
- Use only information available in the paper.
- Do not add general knowledge.
- Do not make unsupported assumptions.
- Keep each section meaningful and detailed.
- If a section is not clearly available in the paper, write:
  "Not clearly stated in the research paper."

Research Paper:
{full_text}

Now generate the structured research paper summary.
"""

        summary = generate_response(summary_prompt)

        summary_sources = []
        for source in chunk_sources:
            if source not in summary_sources:
                summary_sources.append(source)

        return {
            "summary": summary,
            "sources": summary_sources
        }

    # 6. COMPARISON FUNCTION
    def compare_papers(paper_name_1, paper_name_2):
        if paper_name_1 == paper_name_2:
            raise ValueError(
                "Please select two different research papers."
            )

        if paper_name_1 not in paper_texts:
            raise ValueError(f"Paper not found: {paper_name_1}")

        if paper_name_2 not in paper_texts:
            raise ValueError(f"Paper not found: {paper_name_2}")

        paper_1_text = paper_texts[paper_name_1]
        paper_2_text = paper_texts[paper_name_2]

        if not paper_1_text.strip() or not paper_2_text.strip():
            raise ValueError(
                "One or both PDFs contain no readable text."
            )

        max_chars_per_paper = 15000
        paper_1_text = paper_1_text[:max_chars_per_paper]
        paper_2_text = paper_2_text[:max_chars_per_paper]

        comparison_prompt = f"""
You are an AI Research Paper Comparison Assistant.
Compare the TWO research papers below.

PAPER 1: {paper_name_1}
{paper_1_text}

PAPER 2: {paper_name_2}
{paper_2_text}

IMPORTANT INSTRUCTIONS:
1. Use only information supported by the papers.
2. Do not use outside knowledge or invent results.
3. Keep the information from each paper separate.
4. If information is absent, clearly state that.
5. Explain similarities and differences accurately.

Return the comparison with these sections:

## 📌 1. Main Idea
Explain each paper's main idea separately.

## 🔬 2. Methodology / Approach
Compare the methods and approaches described in each paper.

## 📊 3. Key Findings
Explain and compare the findings of both papers.

## ⚠️ 4. Limitations
Report only limitations supported by the papers.

## 🎯 5. Conclusions
Summarize and compare the conclusions.

## 🧠 6. Overall Comparison
Explain similarities, differences and distinct contributions.

## 📋 7. Comparison Table
Create a Markdown table with columns:
Category | Paper 1 | Paper 2

Include main idea, methodology, key findings, limitations and conclusion.

Now generate the comparison.
"""

        comparison = generate_response(comparison_prompt)

        return {
            "comparison": comparison,
            "papers": [paper_name_1, paper_name_2]
        }

    # 7. RETURN ALL THREE FUNCTIONS
    return ask_question, summarize_paper, compare_papers
