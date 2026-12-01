#!/usr/bin/env python3
"""
Quirk & Quanta - Versioned Document & Query Embedding Generator
Generates 768-dimensional normalized embeddings for all corpus chunks across
fixed, sliding, and semantic strategies, plus precomputes query embeddings for
curated golden demonstration questions.

Supports:
1. Live Gemini API mode (using model 'gemini-embedding-001' with taskType 'RETRIEVAL_DOCUMENT')
2. Offline deterministic mode (for local testing, reproducible evaluations, and zero-key operation)
"""

import os
import sys
import json
import math
import re
import time
import hashlib
import urllib.request
import urllib.error
from datetime import datetime

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_DIR = os.path.join(ROOT_DIR, "data", "chunks")
EVAL_DIR = os.path.join(ROOT_DIR, "data", "evaluation")
EMBEDDINGS_DIR = os.path.join(ROOT_DIR, "data", "embeddings", "v1")

os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

MODEL_NAME = "gemini-embedding-001"
DIMENSIONS = 768

def load_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

# -----------------------------------------------------------------
# Vector Normalization & Similarity
# -----------------------------------------------------------------
def normalize_vector(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return [0.0] * len(vec)
    return [round(x / norm, 6) for x in vec]

def cosine_similarity(u, v):
    dot = sum(a * b for a, b in zip(u, v))
    norm_u = math.sqrt(sum(a * a for a in u))
    norm_v = math.sqrt(sum(b * b for b in v))
    if norm_u < 1e-12 or norm_v < 1e-12:
        return 0.0
    return dot / (norm_u * norm_v)

# -----------------------------------------------------------------
# Offline Deterministic Projection Generator (768-D)
# -----------------------------------------------------------------
def generate_offline_embedding(text, task_type="RETRIEVAL_DOCUMENT", dim=DIMENSIONS):
    """
    Produces a deterministic, high-entropy 768-dimensional normalized unit vector
    using positive semantic n-gram hash projection with term-frequency weighting.
    Guarantees reproducible top-k rankings for offline evaluation and zero-key operation.
    """
    cleaned = re.sub(r'[^a-zA-Z0-9\-\s]', ' ', text.lower())
    tokens = [w for w in cleaned.split() if len(w) > 1]
    vec = [0.0] * dim

    features = []
    for i, t in enumerate(tokens):
        # Higher weight for SKUs and alphanumeric terms
        w = 3.5 if ('-' in t or any(c.isdigit() for c in t)) else 1.0
        features.append((t, w))
        if i < len(tokens) - 1:
            features.append((f"{t}_{tokens[i+1]}", 1.2))

    for feat, weight in features:
        h1 = int(hashlib.md5(f"s1:{feat}".encode("utf-8")).hexdigest()[:8], 16) % dim
        h2 = int(hashlib.md5(f"s2:{feat}".encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[h1] += weight
        vec[h2] += weight * 0.7

    return normalize_vector(vec)

# -----------------------------------------------------------------
# Live Gemini REST API Caller
# -----------------------------------------------------------------
DEFAULT_FREE_TIER_RPM = 100  # gemini-embedding-001, free tier: embed_content requests per minute
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class QuotaPacer:
    """Spaces API calls so we stay under the per-minute *request* limit.

    Google counts every text inside batchEmbedContents as one request, so a batch
    of 20 texts consumes 20 of the 100 free-tier requests per minute.
    """

    def __init__(self, rpm):
        self.min_interval = 60.0 / max(1, rpm)
        self.last_call = 0.0

    def wait(self, cost=1):
        now = time.time()
        needed = self.min_interval * max(1, cost)
        remaining = needed - (now - self.last_call)
        if remaining > 0:
            time.sleep(remaining)
        self.last_call = time.time()


def _parse_retry_delay(body, default=60.0):
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body or "")
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return default


def call_gemini_api_batch(texts, api_key, task_type="RETRIEVAL_DOCUMENT", pacer=None, max_retries=8):
    """
    Calls batchEmbedContents with quota-aware retries.
    429 responses wait for the delay Google asks for; 5xx responses back off exponentially.
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:batchEmbedContents?key={api_key}"

    requests = []
    for t in texts:
        requests.append({
            "model": f"models/{MODEL_NAME}",
            "content": {"parts": [{"text": t[:2048]}]},
            "taskType": task_type,
            "outputDimensionality": DIMENSIONS
        })

    payload = json.dumps({"requests": requests}).encode("utf-8")
    last_error = None

    for attempt in range(max_retries):
        if pacer:
            pacer.wait(cost=len(texts))
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            embeddings = []
            for item in data.get("embeddings", []):
                embeddings.append(normalize_vector(item.get("values", [])))
            if len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Gemini returned {len(embeddings)} embeddings for {len(texts)} inputs"
                )
            return embeddings
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            last_error = f"Gemini API HTTP {e.code}: {body[:400]}"
            if e.code in RETRYABLE_STATUS and attempt < max_retries - 1:
                delay = _parse_retry_delay(body) if e.code == 429 else min(60.0, 4.0 * (2 ** attempt))
                print(f"  [quota] HTTP {e.code}; waiting {delay:.0f}s before retry "
                      f"({attempt + 1}/{max_retries - 1})")
                time.sleep(delay)
                continue
            raise RuntimeError(last_error)
        except Exception as e:
            last_error = f"Gemini API network error: {e}"
            if attempt < max_retries - 1:
                delay = min(60.0, 3.0 * (2 ** attempt))
                print(f"  [network] {e}; retrying in {delay:.0f}s")
                time.sleep(delay)
                continue
            raise RuntimeError(last_error)

    raise RuntimeError(last_error or "Gemini API failed after retries")

# -----------------------------------------------------------------
# Main Generator
# -----------------------------------------------------------------
def plan_embedding_run(strategies, batch_size, rpm):
    """Print how many API requests a live run needs and how long pacing will take."""
    print("QUOTA PLAN (live mode)")
    print("-" * 60)
    print("  Google counts every text in batchEmbedContents as one request.")
    total_texts = 0
    for strat in strategies:
        chunks = load_json(os.path.join(CHUNKS_DIR, f"chunks_{strat}.json"))
        requests_needed = (len(chunks) + batch_size - 1) // batch_size
        total_texts += len(chunks)
        print(f"  {strat:<9} {len(chunks):>5} texts -> {requests_needed:>4} HTTP calls")
    minutes = total_texts * 60.0 / max(1, rpm)
    print(f"  {'total':<9} {total_texts:>5} requests")
    print(f"  At {rpm} requests/min that is roughly {minutes:.1f} minutes of wall time.")
    print("  Free tier for gemini-embedding-001 allows 100 requests/min and a much lower")
    print("  daily cap, so this corpus may need several days on the free tier. Progress is")
    print("  checkpointed per batch - re-run the same command to continue where it stopped.")
    print("  Enabling billing on the Google Cloud project removes the daily cap and allows")
    print("  --rpm 3000; embedding this corpus costs roughly $0.10 in total.")
    print("-" * 60)


def generate_all_embeddings(live_mode=False, strict_live=False, batch_size=20, rpm=DEFAULT_FREE_TIER_RPM,
                            resume=True, strategies=None, dry_run=False, max_requests=None):
    print("=" * 60)
    print("QUIRK & QUANTA - EMBEDDING VECTOR GENERATION (v1)")
    print("=" * 60)

    strategies = strategies or ["semantic", "fixed", "sliding"]

    if dry_run:
        plan_embedding_run(strategies, batch_size, rpm)
        print("Dry run complete - no API calls made, no files written.")
        return

    if max_requests is not None and max_requests < batch_size:
        raise SystemExit(
            f"--max-requests {max_requests} is smaller than --batch-size {batch_size}; "
            f"no batch could ever fit. Use --batch-size {max_requests} or lower."
        )

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if live_mode and not api_key:
        print("[WARNING] --live requested but GEMINI_API_KEY is not set.")
        if strict_live:
            raise SystemExit("--strict-live set and GEMINI_API_KEY is missing.")
        print("Falling back to deterministic offline embedding mode.")
        live_mode = False

    mode_label = "LIVE Gemini API (gemini-embedding-001)" if live_mode else "OFFLINE Deterministic 768-D Mode"
    print(f"Execution Mode:    {mode_label}")
    print(f"Embedding Model:   {MODEL_NAME}")
    print(f"Dimensions:        {DIMENSIONS}")
    print(f"Task Type (Docs):  RETRIEVAL_DOCUMENT")
    print(f"Task Type (Query): RETRIEVAL_QUERY")

    # Load chunk files
    if live_mode and set(strategies) != {"semantic", "fixed", "sliding"}:
        print("[note] Live mode always regenerates all three strategies: a query vector is embedded")
        print("       once per request, so every strategy's document vectors must share its space.")
        strategies = ["semantic", "fixed", "sliding"]
    total_chunks_processed = 0
    fallback_batches = 0

    manifest_records = {}

    pacer = QuotaPacer(rpm) if live_mode else None
    requests_used = 0

    for strat in strategies:
        chunk_file = os.path.join(CHUNKS_DIR, f"chunks_{strat}.json")
        chunks = load_json(chunk_file)
        print(f"\nProcessing strategy '{strat}' ({len(chunks)} chunks)...")

        partial_path = os.path.join(EMBEDDINGS_DIR, f".partial_{strat}.json")
        done_items = []
        done_ids = set()

        if live_mode and resume and os.path.exists(partial_path):
            try:
                with open(partial_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if saved.get("model") == MODEL_NAME and saved.get("live"):
                    done_items = saved.get("items", [])
                    done_ids = {item["chunkId"] for item in done_items}
                    if done_ids:
                        print(f"  Resuming: {len(done_ids)} chunks already embedded in a previous run")
            except Exception as e:
                print(f"  [resume] ignoring unreadable checkpoint -> {e}")

        pending = [c for c in chunks if c["chunkId"] not in done_ids]
        if pending:
            eta = len(pending) * 60.0 / max(1, rpm)
            print(f"  {len(pending)} texts remaining, batch size {batch_size}, "
                  f"pacing at {rpm} requests/min (~{eta:.1f} min)")
        embeddings_data = list(done_items)

        def save_partial():
            if not live_mode:
                return
            with open(partial_path, "w", encoding="utf-8") as f:
                json.dump({"model": MODEL_NAME, "live": True, "items": embeddings_data}, f)

        for i in range(0, len(pending), batch_size):
            if max_requests is not None and requests_used + len(pending[i:i + batch_size]) > max_requests:
                save_partial()
                print(f"  Reached --max-requests {max_requests} for this run "
                      f"({requests_used} used). Progress saved; re-run to continue.")
                return
            batch = pending[i:i + batch_size]
            texts = [c["text"] for c in batch]

            if live_mode:
                try:
                    vectors = call_gemini_api_batch(
                        texts, api_key, task_type="RETRIEVAL_DOCUMENT", pacer=pacer
                    )
                except Exception as e:
                    save_partial()
                    print(f"  [API Error] {e}")
                    print("  Stopping without writing a mixed corpus. Progress so far is saved in")
                    print(f"  {os.path.basename(partial_path)} - re-run the same command to resume.")
                    raise SystemExit(3)
            else:
                vectors = [generate_offline_embedding(t, "RETRIEVAL_DOCUMENT") for t in texts]

            if live_mode:
                requests_used += len(batch)

            for c, vec in zip(batch, vectors):
                embeddings_data.append({
                    "chunkId": c["chunkId"],
                    "docId": c["docId"],
                    "sourceId": c["sourceId"],
                    "accessLevel": c["accessLevel"],
                    "allowedRoles": c["allowedRoles"],
                    "strategy": strat,
                    "model": MODEL_NAME,
                    "dimensions": DIMENSIONS,
                    "vector": vec,
                    "hash": hashlib.sha256(c["text"].encode("utf-8")).hexdigest()[:16]
                })

            save_partial()
            print(f"  - Embedded {len(embeddings_data)}/{len(chunks)} chunks ({strat})")

        # Keep corpus order identical to the chunk files
        order = {c["chunkId"]: idx for idx, c in enumerate(chunks)}
        embeddings_data.sort(key=lambda item: order.get(item["chunkId"], 1 << 30))

        out_path = os.path.join(EMBEDDINGS_DIR, f"embeddings_{strat}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(embeddings_data, f)

        if os.path.exists(partial_path):
            os.remove(partial_path)

        manifest_records[strat] = {
            "chunkCount": len(embeddings_data),
            "dimensions": DIMENSIONS,
            "file": f"embeddings_{strat}.json",
            "fileSizeKB": round(os.path.getsize(out_path) / 1024, 1)
        }
        total_chunks_processed += len(embeddings_data)

    # -------------------------------------------------------------
    # 2. Precompute & Cache Query Embeddings for Golden Questions
    # -------------------------------------------------------------
    print("\nPrecomputing and caching query embeddings for Golden Evaluation Questions...")
    golden_file = os.path.join(EVAL_DIR, "golden_dataset.json")
    query_cache = {}

    if os.path.exists(golden_file):
        golden_qs = load_json(golden_file)
        q_texts = [q["question"] for q in golden_qs]

        if live_mode:
            try:
                q_vectors = call_gemini_api_batch(
                    q_texts, api_key, task_type="RETRIEVAL_QUERY", pacer=pacer
                )
            except Exception as e:
                print(f"  [Query API Error] {e}")
                print("  Removing any stale query cache so golden questions are embedded live at run time.")
                fallback_batches += 1
                q_vectors = None
        else:
            q_vectors = [generate_offline_embedding(q, "RETRIEVAL_QUERY") for q in q_texts]

        if q_vectors:
            for q, vec in zip(golden_qs, q_vectors):
                query_cache[q["id"]] = {
                    "id": q["id"],
                    "question": q["question"],
                    "family": q["family"],
                    "model": MODEL_NAME,
                    "dimensions": DIMENSIONS,
                    "taskType": "RETRIEVAL_QUERY",
                    "vector": vec
                }

            cache_path = os.path.join(EMBEDDINGS_DIR, "query_embeddings_cache.json")
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(query_cache, f, indent=2)
            print(f"Precomputed {len(query_cache)} query embeddings -> data/embeddings/v1/query_embeddings_cache.json")
        else:
            stale = os.path.join(EMBEDDINGS_DIR, "query_embeddings_cache.json")
            if os.path.exists(stale):
                os.remove(stale)

    # -------------------------------------------------------------
    # 3. Write Embeddings Manifest
    # -------------------------------------------------------------
    manifest = {
        "version": "1.0.0",
        "modelId": MODEL_NAME,
        "vectorDimensions": DIMENSIONS,
        "corpusVersion": "1.0.0",
        "generatedAt": datetime.utcnow().isoformat() + "Z",
        "liveApiMode": live_mode and fallback_batches == 0,
        "offlineFallbackBatches": fallback_batches,
        "taskTypes": {
            "documentEmbedding": "RETRIEVAL_DOCUMENT",
            "queryEmbedding": "RETRIEVAL_QUERY"
        },
        "strategies": manifest_records,
        "totalChunksEmbedded": total_chunks_processed,
        "cachedQueryCount": len(query_cache)
    }

    manifest_path = os.path.join(EMBEDDINGS_DIR, "embeddings_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved embeddings manifest -> data/embeddings/v1/embeddings_manifest.json")
    print("SUCCESS: Embedding vector generation complete!")

if __name__ == "__main__":
    args = sys.argv[1:]
    is_live = "--live" in args

    def flag_value(name, default=None):
        for idx, arg in enumerate(args):
            if arg == name and idx + 1 < len(args):
                return args[idx + 1]
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
        return default

    if "--help" in args or "-h" in args:
        print(
            "Usage: python scripts/generate_embeddings.py [options]\n\n"
            "  --live                 Use the live Gemini embedding API (needs GEMINI_API_KEY)\n"
            "  --strict-live          Abort on the first API failure instead of mixing modes\n"
            "  --resume / --no-resume Resume from .partial_*.json checkpoints (default: resume)\n"
            "  --batch-size N         Texts per API request (default: 20)\n"
            "  --rpm N                Requests per minute to stay under quota (default: 100)\n"
            "  --strategies a,b       Only regenerate these strategies (semantic,fixed,sliding)\n"
            "  --max-requests N       Stop cleanly after N texts per run (for daily quotas)\n"
            "  --dry-run              Print the request/quota plan and exit without calling the API\n"
        )
        raise SystemExit(0)

    strat_arg = flag_value("--strategies")
    strategies = [s.strip() for s in strat_arg.split(",") if s.strip()] if strat_arg else None

    generate_all_embeddings(
        live_mode=is_live,
        strict_live="--strict-live" in args,
        batch_size=int(flag_value("--batch-size", 20)),
        rpm=int(flag_value("--rpm", DEFAULT_FREE_TIER_RPM)),
        resume="--no-resume" not in args,
        strategies=strategies,
        dry_run="--dry-run" in args,
        max_requests=int(flag_value("--max-requests")) if flag_value("--max-requests") else None,
    )
