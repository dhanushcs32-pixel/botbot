"""
few_shot_retriever.py â€” Dynamic Few-Shot Exemplar Retriever for BotBot (Phase 4)

Provides dynamic, semantically similar real-chat exemplars from cleaned_friend_chats.jsonl
and emotional_contrastive_pairs.jsonl (positive examples only).

Key Features:
- Reuses rag.get_embedding_fn() (all-MiniLM-L6-v2) on CPU to avoid duplicate RAM overhead.
- Precomputed L2-normalized numpy embedding index cached in personal_data/few_shot_index.npz.
- Fast vector similarity search (< 10ms on CPU).
- Anti-Echo Filter: Excludes candidate examples with > 50% 3-gram overlap with the bot's last 3 replies.
- Diversity Filter: Excludes candidate examples with > 60% token overlap with already selected examples.
- Compact reference block formatting.
"""

import os
import re
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

import rag
from mode_router import STOCK_REGEX

PERSONAL_DATA_DIR = Path(os.getenv("PERSONAL_DATA_DIR", Path(__file__).parent / "personal_data"))
INDEX_FILE = PERSONAL_DATA_DIR / "few_shot_index.npz"
CLEANED_CHATS_FILE = PERSONAL_DATA_DIR / "cleaned_friend_chats.jsonl"
CONTRASTIVE_PAIRS_FILE = PERSONAL_DATA_DIR / "emotional_contrastive_pairs.jsonl"

ENABLE_DYNAMIC_FEW_SHOT = os.environ.get("ENABLE_DYNAMIC_FEW_SHOT", "1").lower() in ("1", "true", "yes")

_EMBODIMENT_REGEX = re.compile(
    r"(?i)\b(i saw you|saw you|saw her|saw him|walking down|in the hall|hallway|next to you|beside you|"
    r"stuck on \d|come over|on my way|let'?s eat|grab food together|we'?re both stuck)\b"
)

_index_cache: Optional[Dict[str, Any]] = None


def compute_3gram_overlap(text1: str, text2: str) -> float:
    """
    Computes directional 3-gram overlap: what fraction of text1's 3-grams appear in text2.
    If text1 has fewer than 3 words, checks unigram overlap.
    """
    w1 = re.findall(r"\b\w+\b", (text1 or "").lower())
    w2 = re.findall(r"\b\w+\b", (text2 or "").lower())
    if not w1 or not w2:
        return 0.0

    if len(w1) < 3:
        set1 = set(w1)
        set2 = set(w2)
        return len(set1 & set2) / max(len(set1), 1)

    ng1 = set(tuple(w1[i:i + 3]) for i in range(len(w1) - 2))
    ng2 = set(tuple(w2[i:i + 3]) for i in range(len(w2) - 2))
    if not ng1:
        return 0.0
    return len(ng1 & ng2) / len(ng1)


def compute_token_overlap(text1: str, text2: str) -> float:
    """
    Computes bidirectional token overlap relative to the shorter text.
    """
    s1 = set(re.findall(r"\b\w+\b", (text1 or "").lower()))
    s2 = set(re.findall(r"\b\w+\b", (text2 or "").lower()))
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / min(len(s1), len(s2))


def extract_exemplar_pairs() -> List[Dict[str, str]]:
    """
    Extracts high-quality (user, assistant) exemplar pairs from:
    1. personal_data/cleaned_friend_chats.jsonl (messages array or turns array)
    2. personal_data/emotional_contrastive_pairs.jsonl (good_reply only)
    """
    pairs: List[Dict[str, str]] = []

    # 1. Cleaned friend chats
    if CLEANED_CHATS_FILE.exists():
        with open(CLEANED_CHATS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    # Handle 'messages' format (single_turn)
                    if "messages" in data:
                        msgs = data["messages"]
                        u = next((m.get("content", "").strip() for m in msgs if m.get("role") == "user"), "")
                        a = next((m.get("content", "").strip() for m in msgs if m.get("role") == "assistant"), "")
                        if u and a and 2 <= len(u.split()) <= 60 and 2 <= len(a.split()) <= 60:
                            pairs.append({"user": u, "assistant": a, "source": "cleaned_friend"})
                    # Handle 'turns' format (multiturn)
                    elif "turns" in data:
                        turns = data["turns"]
                        for i in range(len(turns) - 1):
                            if turns[i].get("role") == "user" and turns[i + 1].get("role") == "assistant":
                                u = turns[i].get("content", "").strip()
                                a = turns[i + 1].get("content", "").strip()
                                if u and a and 2 <= len(u.split()) <= 60 and 2 <= len(a.split()) <= 60:
                                    pairs.append({"user": u, "assistant": a, "source": "multiturn_friend"})
                    # Handle direct user / assistant keys
                    elif "user" in data and "assistant" in data:
                        u = data.get("user", "").strip()
                        a = data.get("assistant", "").strip()
                        if u and a and 2 <= len(u.split()) <= 60 and 2 <= len(a.split()) <= 60:
                            pairs.append({"user": u, "assistant": a, "source": "direct_friend"})
                except Exception:
                    continue

    # 2. Emotional contrastive pairs (good_reply only)
    if CONTRASTIVE_PAIRS_FILE.exists():
        with open(CONTRASTIVE_PAIRS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    u = data.get("user", "").strip()
                    a = data.get("good_reply", "").strip()
                    if u and a:
                        pairs.append({"user": u, "assistant": a, "source": "contrastive_good"})
                except Exception:
                    continue

    return pairs


def build_index(force_rebuild: bool = False) -> Dict[str, Any]:
    """
    Builds or loads the precomputed numpy index of few-shot exemplars.
    """
    global _index_cache
    if not force_rebuild and _index_cache is not None:
        return _index_cache

    if not force_rebuild and INDEX_FILE.exists():
        try:
            data = np.load(INDEX_FILE, allow_pickle=True)
            _index_cache = {
                "embeddings": data["embeddings"],
                "users": data["users"],
                "assistants": data["assistants"],
            }
            return _index_cache
        except Exception as e:
            print(f"[few_shot] Failed to load cached index from {INDEX_FILE}: {e}. Rebuilding...")

    print("[few_shot] Building dynamic few-shot index from cleaned friend chats...")
    pairs = extract_exemplar_pairs()
    if not pairs:
        print("[few_shot] Warning: No exemplar pairs found to index.")
        empty = {
            "embeddings": np.zeros((0, 384), dtype=np.float32),
            "users": np.array([], dtype=object),
            "assistants": np.array([], dtype=object),
        }
        _index_cache = empty
        return empty

    embed_fn = rag.get_embedding_fn()
    user_texts = [p["user"] for p in pairs]
    assistant_texts = [p["assistant"] for p in pairs]

    # Batch embedding via sentence-transformers
    batch_size = 128
    all_vecs = []
    for i in range(0, len(user_texts), batch_size):
        batch = user_texts[i:i + batch_size]
        vecs = embed_fn(batch)
        all_vecs.extend(vecs)

    embeddings = np.array(all_vecs, dtype=np.float32)
    # L2 normalize so cosine similarity is simple dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-9)

    # Save to disk inside personal_data
    PERSONAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        INDEX_FILE,
        embeddings=embeddings,
        users=np.array(user_texts, dtype=object),
        assistants=np.array(assistant_texts, dtype=object),
    )
    print(f"[few_shot] Successfully indexed {len(pairs)} exemplars to {INDEX_FILE}")

    _index_cache = {
        "embeddings": embeddings,
        "users": np.array(user_texts, dtype=object),
        "assistants": np.array(assistant_texts, dtype=object),
    }
    return _index_cache


def retrieve_few_shot_examples(
    query: str,
    recent_history: Optional[List[Dict[str, Any]]] = None,
    k: int = 4,
    tone_condition: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieves the top k diverse, semantically relevant exemplar pairs for the query.
    Applies Anti-Echo (against recent bot turns), Diversity filtering (between selected exemplars),
    and tone conditioning (Phase 7).
    """
    if not ENABLE_DYNAMIC_FEW_SHOT:
        return []

    clean_query = (query or "").strip()
    if not clean_query:
        return []

    index = build_index()
    embeddings = index["embeddings"]
    users = index["users"]
    assistants = index["assistants"]

    if len(users) == 0:
        return []

    # Embed query using same CPU model
    embed_fn = rag.get_embedding_fn()
    q_vec = np.array(embed_fn([clean_query])[0], dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm > 0:
        q_vec = q_vec / q_norm

    # Cosine similarities
    scores = np.dot(embeddings, q_vec)

    # Phase 7: Tone-conditioned candidate scoring
    if tone_condition == "supportive":
        support_boost = np.zeros_like(scores)
        for i, a_text in enumerate(assistants):
            a_lower = str(a_text).lower()
            if any(w in a_lower for w in ("fine", "listen", "damn", "adjust", "breathe", "sucks", "rest", "talk", "normal")):
                support_boost[i] += 0.12
            if any(w in a_lower for w in ("lmao", "rofl", "lol", "kidding", "joke")):
                support_boost[i] -= 0.15
        scores = scores + support_boost
    elif tone_condition == "playful":
        playful_boost = np.zeros_like(scores)
        for i, a_text in enumerate(assistants):
            a_lower = str(a_text).lower()
            if any(w in a_lower for w in ("lol", "lmao", "haha", "bruh", "wild", "dead", "joke")):
                playful_boost[i] += 0.12
        scores = scores + playful_boost
    elif tone_condition == "short":
        short_boost = np.zeros_like(scores)
        for i, a_text in enumerate(assistants):
            if len(str(a_text).split()) <= 10:
                short_boost[i] += 0.10
        scores = scores + short_boost

    top_candidates = np.argsort(-scores)[:50]

    # Bot's recent replies for Anti-Echo filtering
    recent_bot_replies = []
    if recent_history:
        for turn in recent_history:
            if turn.get("role") == "assistant" and turn.get("content"):
                recent_bot_replies.append(turn["content"])
        recent_bot_replies = recent_bot_replies[-3:]

    selected: List[Dict[str, Any]] = []
    for idx in top_candidates:
        u = str(users[idx])
        a = str(assistants[idx])
        score = float(scores[idx])

        # 0. Block stock-attractor and physical-embodiment exemplars
        if STOCK_REGEX.search(a) or _EMBODIMENT_REGEX.search(a):
            continue

        # 1. Anti-Echo Filter: Check > 50% 3-gram overlap with bot's last 3 replies
        is_echo = False
        for past_rep in recent_bot_replies:
            if compute_3gram_overlap(a, past_rep) > 0.50:
                is_echo = True
                break
        if is_echo:
            continue

        # 2. Diversity Filter: Check > 60% token overlap with already selected exemplars
        is_duplicate = False
        for sel in selected:
            if compute_token_overlap(a, sel["assistant"]) > 0.60:
                is_duplicate = True
                break
        if is_duplicate:
            continue

        selected.append({
            "user": u,
            "assistant": a,
            "score": score,
        })
        if len(selected) >= k:
            break

    return selected


def format_few_shot_block(examples: List[Dict[str, Any]]) -> str:
    """
    Formats the selected few-shot examples into a compact reference block.
    """
    if not examples:
        return ""

    lines = [
        "[Examples of how you text as a friend — match the casual vibe, do not copy verbatim:]"
    ]
    for ex in examples:
        u = ex["user"].strip().replace("\n", " ")
        a = ex["assistant"].strip().replace("\n", " ")
        lines.append(f"User: \"{u}\"\nReply: \"{a}\"")

    return "\n\n".join(lines)
