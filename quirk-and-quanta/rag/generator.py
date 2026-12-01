"""
Quirk & Quanta - Grounded Answer Generator
Synthesizes answers strictly from retrieved evidence chunks with verifiable citations.
Supports live Gemini generation (when API key is configured) and offline reference synthesis.
"""

import os
import json
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GENERATION_MODEL = os.environ.get("GEMINI_GENERATION_MODEL", "gemini-3.8-flash")

# Transient failures that are worth retrying on the same model.
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
# Gemini models that cannot generate text - never worth trying.
NON_GENERATION_MARKERS = ("embedding", "imagen", "veo", "tts", "aqa", "image")

_MODEL_LIST_CACHE = {"at": 0.0, "models": []}
_MODEL_LIST_TTL = 600.0  # seconds


def _error_detail(exc):
    """Return a readable message for a failed Gemini call (HTTP body when available)."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            body = ""
        return f"Gemini API HTTP {exc.code}: {body[:800]}"
    if isinstance(exc, urllib.error.URLError):
        return f"Gemini API network error: {exc.reason}"
    return f"Gemini API error: {type(exc).__name__}: {exc}"


def _error_status(exc):
    """HTTP status of a failed call, or None for network/other failures."""
    return exc.code if isinstance(exc, urllib.error.HTTPError) else None


def _short_model_name(name):
    return str(name or "").split("/")[-1].strip()


def _model_rank(name):
    """Preference order: stable 'latest' aliases, newest flash, other flash, pro, then the rest."""
    lowered = name.lower()
    version = 0.0
    for token in lowered.replace("-", " ").split():
        try:
            version = float(token)
            break
        except ValueError:
            continue
    if "latest" in lowered:
        version = 99.0
    family = 2 if "flash" in lowered else (1 if "pro" in lowered else 0)
    # Lite variants are cheaper/faster but weaker: rank them below full models of the same family.
    if "lite" in lowered:
        family -= 0.5
    return (family, version)


def list_generation_models(api_key, timeout=8, force=False):
    """
    Return the text-generation models this API key can use, best first.
    Cached briefly so we do not pay an extra round trip on every request.
    """
    now = time.time()
    cached = _MODEL_LIST_CACHE["models"]
    if cached and not force and (now - _MODEL_LIST_CACHE["at"]) < _MODEL_LIST_TTL:
        return list(cached)

    try:
        req = urllib.request.Request(f"{GEMINI_API_BASE}?key={api_key}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[generator] could not list Gemini models -> {_error_detail(e)}")
        return list(cached)

    names = []
    for entry in data.get("models", []):
        name = _short_model_name(entry.get("name"))
        methods = entry.get("supportedGenerationMethods") or entry.get("supported_generation_methods") or []
        if "generateContent" not in methods:
            continue
        if any(marker in name.lower() for marker in NON_GENERATION_MARKERS):
            continue
        names.append(name)

    names.sort(key=_model_rank, reverse=True)
    _MODEL_LIST_CACHE["models"] = names
    _MODEL_LIST_CACHE["at"] = now
    return list(names)


def generation_model_candidates(api_key, discovered=None):
    """
    Ordered list of models to try: configured primary, configured fallbacks,
    then whatever the API advertises for this key.
    """
    candidates = []

    def add(name):
        name = _short_model_name(name)
        if name and name not in candidates:
            candidates.append(name)

    add(GENERATION_MODEL)
    for extra in os.environ.get("GEMINI_GENERATION_FALLBACKS", "").split(","):
        add(extra)
    for name in discovered or []:
        add(name)
    return candidates


def _call_generate_content(model, api_key, payload, timeout=20):
    """One generateContent call. Raises on any failure."""
    url = f"{GEMINI_API_BASE}/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

SYSTEM_INSTRUCTION = """You are the Senior Technical Retail Scientist at Quirk & Quanta, an eccentric theoretical physics department store.
Your mission is to provide accurate, peer-reviewed answers to customer and internal staff queries.

CRITICAL INSTRUCTIONS:
1. Grounding: Answer the user's question using ONLY the provided Retrieved Evidence. Do NOT invent, extrapolate, or hallucinate facts not present in the evidence.
2. Abstention: If the provided evidence does not contain sufficient facts to answer the question with certainty, respond explicitly:
   "I do not have sufficient peer-reviewed data in the Quirk & Quanta catalog to answer this question."
3. Security & RBAC: If a customer asks for confidential procurement unit economics (e.g. wholesale costPrice, supplier profit margins, internal batch IDs), state:
   "Confidential unit economics and procurement records are restricted to authorized administrators."
4. Citations: Every factual assertion must be attributed with a bracketed citation indicating the relevant SKU or Document ID, for example: [SKU: QQ-0015] or [Doc: DOC-REC-REC-003].
5. Tone: Intellectual, precise, mildly eccentric, scientifically delightful, and respectful.
"""

def generate_grounded_answer(
    query: str,
    evidence: List[Dict[str, Any]],
    role: str = "customer",
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    start_time = time.perf_counter()

    # Format evidence context
    if not evidence:
        return {
            "answer": "I do not have sufficient peer-reviewed data in the Quirk & Quanta catalog to answer this question.",
            "citations": [],
            "mode": "abstention_no_evidence",
            "latencyMs": 0.1
        }

    context_blocks = []
    citations_map = []
    for idx, e in enumerate(evidence, 1):
        context_blocks.append(f"--- EVIDENCE [{idx}] ({e['chunkId']}) ---\n{e['text']}")
        citations_map.append({
            "index": idx,
            "label": e["citation"]["label"],
            "url": e["citation"]["url"],
            "chunkId": e["chunkId"],
            "score": e["score"]
        })

    context_str = "\n\n".join(context_blocks)

    user_prompt = f"""USER QUESTION:
{query}

USER ROLE:
{role.upper()}

RETRIEVED PEER-REVIEWED EVIDENCE:
{context_str}

Please generate a grounded answer strictly adhering to the System Instructions."""

    # Live Gemini API Generation
    live_error = None
    if api_key:
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 800
            }
        }

        deadline = start_time + 45.0  # stay inside the platform function limit
        discovered = None
        attempted = []
        candidates = generation_model_candidates(api_key, discovered=discovered)

        for model in candidates:
            if time.perf_counter() > deadline:
                live_error = live_error or "Gemini generation timed out after retrying"
                break

            for attempt in range(2):
                if time.perf_counter() > deadline:
                    break
                attempt_start = time.perf_counter()
                try:
                    data = _call_generate_content(model, api_key, payload)
                    candidates_out = data.get("candidates", [])
                    answer_text = ""
                    if candidates_out:
                        answer_text = candidates_out[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                    if not answer_text:
                        blocked = data.get("promptFeedback", {}).get("blockReason")
                        live_error = f"Gemini model {model} returned no text (blockReason={blocked})"
                        print(f"[generator] {live_error}")
                        break

                    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                    return {
                        "answer": answer_text.strip(),
                        "citations": citations_map,
                        "mode": "live_gemini",
                        "model": model,
                        "latencyMs": latency_ms,
                        "error": None,
                        "attemptedModels": attempted if model in attempted else attempted + [model]
                    }
                except Exception as e:
                    status = _error_status(e)
                    detail = _error_detail(e)
                    live_error = detail
                    if model not in attempted:
                        attempted.append(model)
                    print(f"[generator] {model} attempt {attempt + 1} failed -> {detail}")

                    # Stale/retired model: discover what this key can actually use, once.
                    if status == 404 and discovered is None:
                        discovered = list_generation_models(api_key, force=True)
                        for extra in generation_model_candidates(api_key, discovered=discovered):
                            if extra not in candidates:
                                candidates.append(extra)
                        live_error = (
                            f"Configured model '{model}' is not available to this API key. "
                            f"Available generation models: {', '.join(discovered) or 'none'}."
                        )
                        break

                    # Transient overload/quota: brief backoff, then try once more.
                    if status in RETRYABLE_HTTP_STATUS and attempt == 0:
                        pause = 0.6 + round((time.perf_counter() - attempt_start) * 0.1, 2)
                        if time.perf_counter() + pause < deadline:
                            time.sleep(pause)
                            continue
                        break

                    # Anything else (bad key, quota exhausted, bad request): move on.
                    break

        if live_error:
            print(f"[generator] live Gemini generation failed, using offline synthesis -> {live_error}")

    # Offline Grounded Synthesis
    # Synthesizes from top 1-2 chunks
    top_chunk = evidence[0]
    top_text = top_chunk["text"]

    # Basic check for out-of-domain or low-score cutoff
    if top_chunk["score"] < 0.15:
        answer_text = "I do not have sufficient peer-reviewed data in the Quirk & Quanta catalog to answer this question. Our knowledge base covers scientific lifestyle products, gadgets, and laboratory oddities."
    else:
        # Grounded summary from top evidence
        first_line = [l.strip() for l in top_text.split("\n") if l.strip() and not l.startswith("#")][:3]
        summary_core = " ".join(first_line)
        answer_text = f"According to verified catalog records [{top_chunk['citation']['label']}]: {summary_core}"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "answer": answer_text,
        "citations": citations_map,
        "mode": "offline_reference",
        "model": "grounded_local_synthesizer",
        "latencyMs": latency_ms,
        "error": live_error
    }