from fastapi import FastAPI, UploadFile, File  
from fastapi.responses import FileResponse  
from fastapi.staticfiles import StaticFiles  
from pydantic import BaseModel  
from openai import AzureOpenAI  
import chromadb  
import os  
import re  
import time  
import threading  
import random  
import json 
import requests  
from dotenv import load_dotenv  
import fitz  
from sentence_transformers import CrossEncoder  
import math

load_dotenv() 

app = FastAPI(title="FinDoc AI — Finance Document Intelligence") 
app.mount("/static", StaticFiles(directory="."), name="static") 

client = AzureOpenAI( 
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),  
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),  
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),  
)

CHAT_MODEL = os.getenv("AZURE_OPENAI_DEPLOYMENT")  
EMBED_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")  

CHROMA_PATH = os.path.abspath("./chroma_db") 
chroma = chromadb.PersistentClient(path=CHROMA_PATH)  
col = chroma.get_or_create_collection("rag_docs", metadata={"hnsw:space": "cosine"}) 


DOC_SECTION_RE = re.compile(r"\b\d+(\.\d+)+\b")


CHUNK_WORDS = 320


OVERLAP_WORDS = 80


DEFS_LIMIT = 250

BATCH = 256        
MAX_RETRIES = 6    


SEMANTIC_THRESHOLD = 0.30


RERANK_TOP_N = 5


RRF_POOL = 60


RRF_K_FINAL = 10

SYSTEM_PROMPT = """
You are FinDoc AI, a professional finance document assistant.
Answer clearly, accurately, and concisely using the provided document excerpts.
Always cite the relevant section and page number when referencing the document (e.g. [Section 4.2 | Page 18]).
If the excerpts do not contain enough information to answer, say that clearly — do not fabricate financial facts.
Do not speculate beyond what the documents state.
Keep answers grounded, structured, and professional.
"""  

UPLOAD_STATUS = {  
    "state": "idle",     
    "filename": "",      
    "chunks": 0,          
    "definitions": 0,     
    "msg": "",            
    "progress": 0.0,      
    "phase": "",          
}

CHUNKS_TEXT: list[str] = []  

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")



try:
    RATES_DATA = json.load(open("rates_data.json", encoding="utf-8"))  
except Exception:
    RATES_DATA = {} 



class ChatRequest(BaseModel):  
    message: str             
    history: list[dict] = []  



def log(level: str, module: str, msg: str, **kwargs) -> None:
    """
    Structured logger that prints a consistent line to stdout.
    level:  ERROR | WARN | INFO | DEBUG
    module: subsystem emitting the log (EMBED, RERANK, RETRIEVAL, CHAT, UPLOAD, etc.)
    msg:    human-readable description
    kwargs: key=value pairs for machine-readable fields (tokens, time_s, error, etc.)
    """
    extras = "  |  " + "  ".join(f"{k}={v}" for k, v in kwargs.items()) if kwargs else ""
    print(f"[{level}][{module}] {msg}{extras}")


# ── Helpers ───────────────────────────────────────────────────────────────────
def stamp(label: str, t0: float) -> float:
    """Print elapsed time since t0 and return elapsed seconds.
    Used for per-phase timing during indexing so we can spot slow steps at a glance."""
    dt = time.perf_counter() - t0  
    print(f"  {label:<36} {dt:.3f}s")  
    return dt


# ── File reading ──────────────────────────────────────────────────────────────
def read_file(file: UploadFile) -> str:
    """Read uploaded file bytes into a plain string.
    For PDFs: each page is prefixed with a [PAGE N] marker so downstream chunking
    can extract page numbers into metadata — critical for page-level citations.
    For text files: decoded as UTF-8 with error tolerance."""
    raw = file.file.read() 
    if file.filename.lower().endswith(".pdf"):  
        doc = fitz.open(stream=raw, filetype="pdf") 
        pages = []
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text() 
           
            pages.append(f"[PAGE {page_num}]\n{page_text}")
        text = "\n".join(pages)
        doc.close()  
        log("INFO", "READ", "extracted PDF text",
            filename=file.filename, pages=len(pages), chars=len(text))
        return text
    decoded = raw.decode("utf-8", errors="ignore") 
    log("INFO", "READ", "decoded text file",
        filename=file.filename, chars=len(decoded))
    return decoded



def clean_text(text: str) -> str: 
    out = [] 
    for line in text.split("\n"):  
        s = line.strip() 
        if not s:  
            continue
        looks_like_table = (len(re.findall(r"\d+", s)) >= 3 and len(s.split()) <= 14) 
        if looks_like_table: 
            s = "Table row: " + re.sub(r"[\t ]{2,}", " | ", s)  
        out.append(s)  
    return "\n".join(out)  


# ── Nearest section helper ────────────────────────────────────────────────────
def _nearest_section(lines: list[str], idx: int) -> str:
    """Walk backward from line idx to find the nearest FDA section reference (e.g. '3-401.11').
    Used so definition chunks get the correct section_ref instead of a hardcoded default.
    Previously ALL definitions were tagged '1-201.10' regardless of where they appeared,
    causing wrong citations. Now each def gets the real section it lives in.
    Looks up to 30 lines back — enough to cover any section preamble."""
    for j in range(idx, max(0, idx - 30), -1):  
        m = DOC_SECTION_RE.search(lines[j])  
        if m:
            return m.group(0)  
    return "unknown"  

# ── Page number extractor ─────────────────────────────────────────────────────
def _nearest_page(text: str, char_pos: int) -> int:
    """Scan backward from char_pos to find the most recent [PAGE N] marker.
    These markers are injected by read_file() for every PDF page.
    Returns the page number as int, or 0 if not found (e.g. plain text file).
    Page numbers are stored in chunk metadata so the chatbot can cite exact pages."""
    snippet = text[:char_pos]  
    matches = list(re.finditer(r"\[PAGE (\d+)\]", snippet))  
    if matches:
        return int(matches[-1].group(1))  
    return 0 


# ── Definition extraction ─────────────────────────────────────────────────────
def extract_definitions(text: str, limit: int = DEFS_LIMIT) -> list[dict]:
    """Pull 'TERM means …' lines as special definition chunks.
    Each definition gets its own chunk so queries about specific terms directly retrieve
    the exact definition rather than hoping it lands inside a body chunk.
    Two key fixes vs original:
      1. section_ref now uses _nearest_section() — no more hardcoded '1-201.10' for everything
      2. page_num extracted from [PAGE N] markers so citations include the right page"""
    defs = []  
    pat = re.compile(r"^[A-Za-z][A-Za-z \-/]{2,60}\s+(means|defined as|refers to)\b", re.I)  # pattern for definition lines
    lines = text.split("\n") 
    for i, line in enumerate(lines): 
        s = line.strip()  
        if not s: 
            continue
        if pat.match(s): 
            body = s  
            if i + 1 < len(lines):  
                nxt = lines[i + 1].strip()  
                if nxt and len(nxt) < 280 and not DOC_SECTION_RE.search(nxt):  
                    body += " " + nxt  
            if len(body) > 35:  
                section  = _nearest_section(lines, i)                  
                page_num = _nearest_page(text, text.find(line))       
                defs.append({
                    "text":        body,
                    "chunk_index": len(defs),
                    "char_start":  0,
                    "section_ref": section,    
                    "page_num":    page_num,   
                    "chunk_type":  "definition",
                })
        if len(defs) >= limit:  
            break
    log("INFO", "DEFS", "extracted definitions", count=len(defs))
    return defs


# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_overlap_section_aware(text: str, chunk_words: int, overlap_words: int) -> list[dict]:
    """Section-aware overlap chunker.
    Finds every FDA section number in the document using the regex.
    For each section, extracts the block of text from that section to the next one.
    Runs a sliding window inside each block: chunk_words wide, stepping (chunk_words - overlap_words) each time.
    Now also stores page_num per chunk so every chunk knows exactly which PDF page it came from.
    This compartmentalizes the index by section AND page — critical for accurate citations."""
    matches = list(DOC_SECTION_RE.finditer(text))  
    def window_chunks(words: list[str], section_ref: str, char_start: int, chunk_type: str, page_num: int) -> list[dict]:
        """Sliding window over a word list — produces overlapping chunks of chunk_words words."""
        chunks = []
        step = max(1, chunk_words - overlap_words)  
        w = 0
        while w < len(words):
            body = " ".join(words[w:w + chunk_words]).strip() 
            if body:
                chunks.append({
                    "text":        body,
                    "chunk_index": 0,           
                    "char_start":  char_start,  
                    "section_ref": section_ref,  
                    "page_num":    page_num,     
                    "chunk_type":  chunk_type,    
                })
            w += step
        return chunks

    if not matches: 
        chunks = window_chunks(text.split(), "", 0, "body", _nearest_page(text, 0))
        for i, c in enumerate(chunks):
            c["chunk_index"] = i
        return chunks

    chunks = []
    for i, m in enumerate(matches):
        start   = m.start()
        end     = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = m.group(0)
        block   = text[start:end].strip()
        if not block:
            continue
        page_num = _nearest_page(text, start) 
        sub = window_chunks(block.split(), section, start, "section", page_num)
        for c in sub:
            c["chunk_index"] = len(chunks)
            chunks.append(c)

    log("INFO", "CHUNK", "section-aware chunking done",
        sections=len(matches), total_chunks=len(chunks))
    return chunks


# ── Retry helper ──────────────────────────────────────────────────────────────
def parse_retry_after_seconds(err_text: str, default_s: float = 2.0) -> float:
    """Extract retry-after seconds from an Azure 429 error message.
    Azure tells you exactly how long to wait — we use that value + a small random jitter
    to avoid thundering herd (all retries hitting the server at the exact same millisecond)."""
    m = re.search(r"retry after (\d+)\s*seconds", err_text.lower()) 
    if m:
        return float(m.group(1)) + random.uniform(0, 0.8) 
    return default_s + random.uniform(0, 0.8)  


# ── Embedding ─────────────────────────────────────────────────────────────────
def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts via Azure OpenAI with retry on 429 rate limits.
    Sorts response by index to guarantee output order matches input order.
    Logs token usage per batch so you can track embedding costs and spot large batches.
    On non-429 errors (auth failure, malformed input) raises immediately — don't retry real bugs."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
           
            usage = getattr(resp, "usage", None)
            log("INFO", "EMBED", "batch embedded",
                texts=len(texts),
                prompt_tokens=usage.prompt_tokens if usage else "n/a",
                attempt=attempt + 1)
            return [d.embedding for d in sorted(resp.data, key=lambda x: x.index)] 
        except Exception as e:
            err = str(e)
            is_429 = ("429" in err) or ("RateLimitReached" in err) or ("rate limit" in err.lower())
            if not is_429:
                log("ERROR", "EMBED", "non-rate-limit error — raising immediately", error=err[:200])
                raise 
            wait_s = parse_retry_after_seconds(err, default_s=2.0)
            log("WARN", "EMBED", "rate limited — backing off",
                wait_s=round(wait_s, 1),
                attempt=f"{attempt + 1}/{MAX_RETRIES}")
            time.sleep(wait_s)
    raise RuntimeError("embed_batch: exhausted retries")


# ── Chroma helpers ────────────────────────────────────────────────────────────
def load_keyword_corpus_from_chroma() -> list[str]:
    """Fetch every stored document text from ChromaDB as a plain list of strings.
    This fills CHUNKS_TEXT — the in-memory list that keyword search scans at query time.
    Called at startup so RAG survives server restarts without re-indexing."""
    try:
        res = col.get(include=["documents"])
        docs = res.get("documents") or []
        log("INFO", "CHROMA", "keyword corpus loaded", chunks=len(docs))
        return docs
    except Exception as e:
        log("ERROR", "CHROMA", "failed to load keyword corpus", error=str(e))
        return []


def existing_ids_for(filename: str) -> set[str]:
    try:
        res = col.get(where={"filename": filename})
        return set(res.get("ids") or [])
    except Exception as e:
        log("WARN", "CHROMA", "could not fetch existing IDs — treating as empty", error=str(e))
        return set()


# ── Store chunks ──────────────────────────────────────────────────────────────
def store_resumable(chunks: list[dict], filename: str) -> None:
    """Embed and store only chunks not already in Chroma.
    Checks existing IDs first so re-uploads skip already-indexed chunks.
    Batches embedding calls for efficiency.
    Logs token usage, batch progress, failed count, and final store count for full auditability.
    Stores page_num in metadata alongside section_ref so citations can reference exact pages."""
    global UPLOAD_STATUS
    if not chunks:
        return

    all_ids = [f"{filename}::{c['chunk_index']}::{c.get('chunk_type','body')}" for c in chunks]  
    already = existing_ids_for(filename)
    to_add  = [(c, cid) for c, cid in zip(chunks, all_ids) if cid not in already]

    log("INFO", "STORE", "resume check done",
        already=len(already), new=len(to_add), filename=filename)

    if not to_add:
        UPLOAD_STATUS.update({"state": "done", "phase": "done", "msg": "already indexed", "progress": 1.0})
        return

    texts  = [c["text"] for c, _ in to_add]
    groups = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    total  = max(1, len(groups))

    vecs_all: list[list[float] | None] = []

    for i, grp in enumerate(groups):
        UPLOAD_STATUS.update({
            "phase":    "embedding",
            "msg":      f"embedding batch {i+1}/{total}",
            "progress": 0.12 + 0.78 * (i / total),
        })
        try:
            vecs_all.extend(embed_batch(grp)) 
        except Exception as e:
            log("ERROR", "STORE", "embedding batch failed — filling with None",
                batch=f"{i+1}/{total}", error=str(e)[:200])
            vecs_all.extend([None] * len(grp)) 
    valid  = [(c, cid, v) for (c, cid), v in zip(to_add, vecs_all) if v is not None]
    failed = len(to_add) - len(valid)  

    if failed:
        log("WARN", "STORE", "some chunks failed to embed and were skipped",
            failed=failed, stored=len(valid))

    if not valid:
        log("ERROR", "STORE", "all embeddings failed — nothing stored")
        UPLOAD_STATUS.update({"state": "error", "phase": "error", "msg": "All embeddings failed.", "progress": 1.0})
        return

    UPLOAD_STATUS.update({"phase": "storing", "msg": "upserting into Chroma", "progress": 0.95})

    col.upsert(
        ids=[cid for _, cid, _ in valid],
        documents=[c["text"] for c, _, _ in valid],
        embeddings=[v for _, _, v in valid],
        metadatas=[{
            "filename":    filename,
            "chunk_index": c["chunk_index"],
            "char_start":  c.get("char_start", 0),
            "section_ref": c.get("section_ref", ""),  
            "page_num":    c.get("page_num", 0),        
            "chunk_type":  c.get("chunk_type", "body"),
        } for c, _, _ in valid],
    )

    log("INFO", "STORE", "upsert complete",
        stored=len(valid), failed=failed, filename=filename)
    UPLOAD_STATUS.update({"state": "done", "phase": "done", "msg": "done", "progress": 1.0})


# ── Retrieval ─────────────────────────────────────────────────────────────────
def keyword_candidates(query: str, chunks: list[str], k: int = 60) -> list[str]:
    """Lexical search over in-memory corpus.
    Tokenizes the query (skipping short stop words), then scans every chunk and scores
    by how many times query words appear, returning the top k matches.
    Logs candidate count so you can see how many chunks matched the query keywords.
    TUNING: increase k if hybrid recall seems low; decrease if keyword noise hurts fusion."""
    words = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2]  
    if not words or not chunks:
        return []
    scored = []
    for c in chunks:
        cl = c.lower()
        s  = sum(cl.count(w) for w in words)
        if s:
            scored.append((s, c))
    scored.sort(reverse=True)
    results = [c for _, c in scored[:k]]
    log("DEBUG", "RETRIEVAL", "keyword search done",
        query_words=len(words),
        corpus_size=len(chunks),
        matches=len(scored),
        returned=len(results))
    return results


def semantic_candidates(query: str, k: int = 60, threshold: float = SEMANTIC_THRESHOLD) -> list[tuple]:
    """Vector similarity search via Chroma — returns (text, metadata) tuples.
    Embeds the user's query and finds the k closest stored vectors by cosine distance.

    Semantic threshold filtering (replaces pure Top-K):
    Instead of blindly returning all k results, we filter by cosine distance.
    Only chunks with distance < threshold pass — this enforces a relevance standard
    so low-quality, unrelated matches don't pollute the RRF pool and confuse the LLM.
    Cosine distance: 0.0 = identical, 1.0 = completely unrelated.

    TUNING: SEMANTIC_THRESHOLD at top of file
      → too few results? raise toward 0.40
      → results feel noisy/off-topic? lower toward 0.20
    Falls back to top-10 if everything is filtered to prevent empty context.
    Logs threshold pass-rate so you can evaluate whether threshold is well calibrated."""
    t0 = time.perf_counter()
    embed_resp = client.embeddings.create(model=EMBED_MODEL, input=query)
    qv           = embed_resp.data[0].embedding
    query_tokens = embed_resp.usage.prompt_tokens if embed_resp.usage else "n/a"

   
    res   = col.query(query_embeddings=[qv], n_results=k,
                      include=["documents", "metadatas", "distances"])
    docs  = (res.get("documents", [[]])[0]) or []
    metas = (res.get("metadatas", [[]])[0]) or []
    dists = (res.get("distances", [[]])[0]) or []

   
    filtered = [(d, m) for d, m, dist in zip(docs, metas, dists) if dist < threshold]

    log("INFO", "RETRIEVAL", "semantic search done",
        query_tokens=query_tokens,
        fetched=len(docs),
        passed_threshold=len(filtered),
        threshold=threshold,
        elapsed_s=round(time.perf_counter() - t0, 3))

    if not filtered: 
        log("WARN", "RETRIEVAL", "threshold filtered all results — falling back to top-10",
            threshold=threshold)
        return list(zip(docs[:10], metas[:10]))

    return filtered


def rerank(query: str, candidates: list[tuple], top_n: int = RERANK_TOP_N) -> list[tuple]:
    if not candidates:
        return candidates

    t0 = time.perf_counter()
    texts = [doc for doc, _ in candidates]
    pairs = [[query, t] for t in texts]
    scores = reranker.predict(pairs)

    cleaned = []
    for score, cand in zip(scores, candidates):
        score_val = float(score)
        if math.isnan(score_val):
            score_val = -9999.0
        cleaned.append((score_val, cand))

    ranked = sorted(cleaned, reverse=True, key=lambda x: x[0])

    score_vals = [round(s, 4) for s, _ in ranked]
    log("INFO", "RERANK", "re-ranking done",
        input_chunks=len(candidates),
        output_chunks=min(top_n, len(ranked)),
        top_score=score_vals[0] if score_vals else "n/a",
        bottom_score=score_vals[-1] if score_vals else "n/a",
        spread=round(score_vals[0] - score_vals[-1], 4) if len(score_vals) > 1 else 0,
        elapsed_s=round(time.perf_counter() - t0, 3))

    return [cand for _, cand in ranked[:top_n]]

def hybrid_rrf(query: str, keyword_chunks: list[str], k: int = RRF_K_FINAL, pool: int = RRF_POOL) -> tuple[list[tuple], dict]:
    """Full retrieval pipeline: keyword → semantic (threshold-filtered) → RRF fusion → re-rank.
    Step 1: keyword_candidates fetches pool candidates by lexical match
    Step 2: semantic_candidates fetches pool candidates by vector similarity (threshold-filtered)
    Step 3: RRF fuses both ranked lists — chunks ranking high in both score highest
            RRF constant 60 is standard; rarely needs adjustment
    Step 4: rerank() cross-encoder re-ranks the top-k fused results for final precision

    Returns final (text, metadata) tuples + timings dict for per-step latency logging.
    """
    timings = {}

    t_kw = time.perf_counter()
    kw   = keyword_candidates(query, keyword_chunks, k=pool)
    timings["keyword_s"] = round(time.perf_counter() - t_kw, 3)

    t_sem = time.perf_counter()
    sem   = semantic_candidates(query, k=pool) 
    timings["semantic_s"] = round(time.perf_counter() - t_sem, 3)

    t_fuse  = time.perf_counter()
    kw_rank  = {t: i + 1 for i, t in enumerate(kw)}           
    sem_rank = {d: i + 1 for i, (d, m) in enumerate(sem)}     
    sem_meta = {d: m for d, m in sem}                         
    all_texts = set(kw_rank) | set(sem_rank)  
    worst     = pool + 1                      
    scored = []
    for t in all_texts:
       
        score = (1 / (60 + kw_rank.get(t, worst))) + (1 / (60 + sem_rank.get(t, worst)))
        scored.append((score, t))
    scored.sort(reverse=True)

    top = [(t, sem_meta.get(t, {})) for _, t in scored[:k]]  
    timings["fuse_s"] = round(time.perf_counter() - t_fuse, 3)

    
    t_rr = time.perf_counter()
    top  = rerank(query, top, top_n=RERANK_TOP_N)
    timings["rerank_s"] = round(time.perf_counter() - t_rr, 3)

    log("INFO", "RETRIEVAL", "hybrid RRF pipeline complete",
        kw_candidates=len(kw),
        sem_candidates=len(sem),
        after_fusion=len(scored),
        after_rerank=len(top),
        **timings)

    return top, timings


# ── Query expansion ───────────────────────────────────────────────────────────
def expand_query(query: str) -> str:
    """Rewrite the user's query using the LLM before retrieval to improve recall.
    Short or ambiguous queries often miss relevant chunks — expansion adds regulatory context
    that helps both keyword and semantic search find the right sections.
    temperature=0.0 gives deterministic rewrites (no creative variation needed here).
    Logs original vs expanded so you can audit whether expansion is helping or hurting.
    Falls back to the original query on any error — retrieval always continues.
    TUNING: if expansion bloats queries and hurts keyword precision on short queries,
            consider only expanding when len(query.split()) < 5."""
    try:
        t0   = time.perf_counter()
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{
                "role": "user",
                "content": (
                    "Rewrite this query to be more specific and detailed for searching "
                    "a financial compliance, risk, or policy document. "
                    "Return ONLY the rewritten query — no explanation, no quotes, no preamble.\n"
                    f"Query: {query}"
                )
            }],
            max_tokens=80,    
            temperature=0.0,  
        )
        expanded = resp.choices[0].message.content.strip() or query
        log("INFO", "EXPAND", "query expanded",
            original=query[:80],
            expanded=expanded[:80],
            elapsed_s=round(time.perf_counter() - t0, 3))
        return expanded
    except Exception as e:
        log("WARN", "EXPAND", "query expansion failed — using original", error=str(e)[:200])
        return query  


# ── Tool functions ────────────────────────────────────────────────────────────
def get_weather(location: str) -> str: 
    try:
        r = requests.get(
            f"https://wttr.in/{location.strip()}",
            params={"format": 3},  
            headers={"User-Agent": "Mozilla/5.0"}, 
            timeout=10
        )
        log("INFO", "TOOL", "weather fetched", location=location)
        return f"Current weather for {location}: {r.text.strip()}"
    except Exception as e:
        log("WARN", "TOOL", "weather fetch failed", error=str(e))
        return f"Weather lookup failed: {e}"


def get_calc(expression: str) -> str:  
    try:
        result = eval(expression)  
        log("INFO", "TOOL", "calc evaluated", expression=expression, result=result)
        return f"Result: {expression} = {result}"
    except Exception as e:
        log("WARN", "TOOL", "calc failed", expression=expression, error=str(e))
        return "Calculation error — check the expression syntax."


def get_rates() -> str:
    """Return current reference rates and risk thresholds from rates_data.json.
    Finance teams use this to answer questions like 'what is the current base rate threshold
    for SAR filing?' or 'what is the standard KYC review period?'
    If rates_data.json is not present, returns a clear notice rather than crashing."""
    if not RATES_DATA:
        return "Reference rates data not loaded. Add a rates_data.json file with benchmark rates and thresholds."
    lines = []
    for k, v in RATES_DATA.items():
        lines.append(f"{k}: {v}")
    return "Reference Rates & Thresholds:\n" + "\n".join(lines)



TOOLS = [
    {"type": "function", "function": {
        "name": "get_calc",
        "description": "Evaluate a math expression. Use for financial calculations, ratio computations, threshold checks, or any arithmetic.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. 12*5+3"}
        }, "required": ["expression"]},
    }},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get current weather for a city or location.",
        "parameters": {"type": "object", "properties": {
            "location": {"type": "string"}
        }, "required": ["location"]},
    }},
    {"type": "function", "function": {
        "name": "get_rates",
        "description": "Return current reference rates, benchmark rates, and risk thresholds from the finance data store.",
        "parameters": {"type": "object", "properties": {}},
    }},
]

TOOL_MAP = {  
    "get_calc":          get_calc,
    "get_weather":       get_weather,
    "get_rates":         lambda: get_rates(),
}


# ── Shared LLM call with tool loop ────────────────────────────────────────────
def run_llm_with_tools(messages: list[dict], t_total: float, temperature: float = 0.4) -> dict:
    """Call the LLM, handle any tool calls, and return the final reply.
    Logs prompt + completion token usage for every LLM call — both the first call
    and the second call after tool results — so you can track costs and spot token bloat.
    Logs which tool was called and with what arguments so tool routing is auditable.
    If the LLM requests an unknown tool, logs a warning and returns safe fallback text."""
  
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=temperature
    )
    msg   = resp.choices[0].message
    usage = resp.usage

   
    log("INFO", "LLM", "first call done",
        prompt_tokens=usage.prompt_tokens      if usage else "n/a",
        completion_tokens=usage.completion_tokens if usage else "n/a",
        total_tokens=usage.total_tokens        if usage else "n/a",
        tool_calls=len(msg.tool_calls)         if msg.tool_calls else 0)

    if msg.tool_calls:  
        messages.append({
            "role":       "assistant",
            "content":    msg.content or "",
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls]
        })
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            fn   = TOOL_MAP.get(tc.function.name)
            if not fn:
                log("WARN", "LLM", "unknown tool requested by model", tool=tc.function.name)
            result = fn(**args) if fn else "[TOOL:unknown]"
            log("INFO", "LLM", "tool executed",
                tool=tc.function.name,
                args=str(args)[:100],
                result_len=len(str(result)))
            messages.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      result
            })

        
        resp   = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=temperature
        )
        msg    = resp.choices[0].message
        usage2 = resp.usage
        log("INFO", "LLM", "second call done (post-tool)",
            prompt_tokens=usage2.prompt_tokens      if usage2 else "n/a",
            completion_tokens=usage2.completion_tokens if usage2 else "n/a",
            total_tokens=usage2.total_tokens        if usage2 else "n/a")

    total_s = time.perf_counter() - t_total
    log("INFO", "LLM", "request complete", total_s=round(total_s, 3))
    return {"reply": msg.content or "", "time_s": round(total_s, 3)}



CHUNKS_TEXT = load_keyword_corpus_from_chroma()  




@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/upload/status")
def upload_status():  
    return UPLOAD_STATUS


# ── Background indexing job ───────────────────────────────────────────────────
def run_index_job(filename: str, chunks: list[dict], defs_count: int) -> None:
    """Background worker: embeds + stores chunks, reloads keyword corpus, updates status.
    Runs in a daemon thread so the /upload route returns immediately without timing out.
    Logs final corpus size after indexing so you can verify all chunks were stored correctly."""
    global CHUNKS_TEXT, UPLOAD_STATUS
    try:
        UPLOAD_STATUS.update({
            "state":       "processing",
            "filename":    filename,
            "chunks":      len(chunks),
            "definitions": defs_count,
            "phase":       "embedding",
            "msg":         "embedding + storing (background)",
            "progress":    0.12,
        })
        store_resumable(chunks, filename)
        CHUNKS_TEXT = load_keyword_corpus_from_chroma()  
        log("INFO", "INDEX", "indexing job complete",
            filename=filename, corpus_size=len(CHUNKS_TEXT))
    except Exception as e:
        log("ERROR", "INDEX", "indexing job failed",
            filename=filename, error=str(e)[:300])
        UPLOAD_STATUS.update({"state": "error", "phase": "error", "msg": str(e), "progress": 1.0})


# ── Upload endpoint ───────────────────────────────────────────────────────────
@app.post("/upload")
def upload(file: UploadFile = File(...)):
    """Accept a file upload, extract + clean + chunk the text, extract definitions,
    then kick off background indexing and return immediately.
    Page numbers are now injected during read_file() and flow through chunking
    into every chunk's metadata so citations can reference exact pages."""
    t0 = time.perf_counter()
    log("INFO", "UPLOAD", "upload received", filename=file.filename)
    UPLOAD_STATUS.update({"state": "processing", "filename": file.filename,
                          "phase": "reading", "msg": "reading", "progress": 0.0})

    text = read_file(file)
    stamp(f"read {len(text):,} chars", t0)

    UPLOAD_STATUS.update({"phase": "cleaning", "msg": "cleaning", "progress": 0.05})
    text = clean_text(text)
    stamp("clean", t0)

    UPLOAD_STATUS.update({"phase": "chunking", "msg": "chunking", "progress": 0.10})
    chunks = chunk_overlap_section_aware(text, CHUNK_WORDS, OVERLAP_WORDS)
    stamp(f"chunked {len(chunks)}", t0)

    defs = extract_definitions(text)  
    chunks.extend(defs)              

    log("INFO", "UPLOAD", "chunks ready",
        body_chunks=len(chunks) - len(defs),
        definition_chunks=len(defs),
        total=len(chunks))

    UPLOAD_STATUS.update({
        "phase":       "embedding",
        "msg":         "starting background job",
        "chunks":      len(chunks),
        "definitions": len(defs),
        "progress":    0.12,
    })

    threading.Thread(
        target=run_index_job,
        args=(file.filename, chunks, len(defs)),
        daemon=True  
    ).start()
    stamp("started background job", t0)

    return {
        "ok":           True,
        "filename":     file.filename,
        "chunks":       len(chunks),
        "definitions":  len(defs),
        "total_time_s": round(time.perf_counter() - t0, 3)
    }


# ── Chat endpoint ─────────────────────────────────────────────────────────────
@app.post("/chatbot")
def chat(req: ChatRequest):
    """Main chat route — query expansion → hybrid retrieval → re-ranking → LLM generation.

    Pipeline:
      1. No document indexed → pure casual chat (no RAG)
      2. expand_query() rewrites the query for better retrieval recall
      3. hybrid_rrf() runs keyword + semantic (threshold-filtered) + RRF fusion + cross-encoder rerank
      4. No evidence found → fall back to casual chat
      5. Build context with [Section X | Page N] labels so LLM can cite both section and page
      6. run_llm_with_tools() generates final answer with token usage logged

    Citations now include section_ref AND page_num so answers are fully verifiable
    against the original FDA Food Code document."""
    t_total = time.perf_counter()
    query   = (req.message or "").strip()
    log("INFO", "CHAT", "query received", query=query[:120])

    if not CHUNKS_TEXT: 
        log("INFO", "CHAT", "mode=casual (no RAG index)")
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + (req.history or [])
            + [{"role": "user", "content": query}]
        )
        return run_llm_with_tools(messages, t_total, temperature=0.6)

    log("INFO", "CHAT", "mode=hybrid RAG (expansion + threshold + rerank)")

    # Step 1: expand query for better keyword and semantic recall
    if len(query.split()) <= 5:
        expanded_query = expand_query(query)
    else:
        expanded_query = query

    # Step 2: full retrieval pipeline on the expanded query
    t_retr  = time.perf_counter()
    evidence, rt = hybrid_rrf(expanded_query, CHUNKS_TEXT, k=RRF_K_FINAL, pool=RRF_POOL)
    retr_s  = round(time.perf_counter() - t_retr, 3)

    log("INFO", "CHAT", "retrieval complete",
        keyword_s=rt["keyword_s"],
        semantic_s=rt["semantic_s"],
        fuse_s=rt["fuse_s"],
        rerank_s=rt["rerank_s"],
        retrieval_total_s=retr_s,
        evidence_chunks=len(evidence))

    if not evidence: 
        log("WARN", "CHAT", "no evidence — falling back to casual chat")
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + (req.history or [])
            + [{"role": "user", "content": query}]
        )
        return run_llm_with_tools(messages, t_total, temperature=0.6)

    # Build context with section_ref + page_num labels so the LLM can produce full citations
    context_parts = []
    for i, (d, m) in enumerate(evidence):
        section_ref = m.get("section_ref", "unknown")
        page = m.get("page_num", 0)
        label = f"[Section {section_ref} | Page {page}]" if page else f"[Section {section_ref}]"
        context_parts.append(f"{label}\n{d}")
        log("DEBUG", "CHAT", f"evidence chunk {i+1}",
        section_ref=section_ref, page=page,
        chunk_type=m.get("chunk_type", "?"),
        preview=d[:80])

    context = "\n\n---\n\n".join(context_parts)

    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]   
        + (req.history or [])                      
        + [{
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                "Use the document excerpts below to answer. "
                "Cite the section number and page (e.g. [Section 4.2 | Page 18]) "
                "when you reference the document. "
                "If the excerpts do not support the answer, say that clearly.\n\n"
                f"{context}"
            )
        }]
    )

    return run_llm_with_tools(messages, t_total, temperature=0.4)