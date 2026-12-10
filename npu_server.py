import os
import re
import time
import random
import asyncio
import threading
import gc
from collections import deque
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import openvino_genai as ov_genai
import uvicorn

app = FastAPI(title="NPU LLM Offloader Server")
npu_lock = asyncio.Lock()
npu_infer_lock = threading.Lock()
pipe = None
loaded_model_path = None
is_vlm_pipeline = False

# --- Single source of truth for the prompt ceiling --------------------------
MAX_PROMPT_LEN = int(os.getenv("MAX_PROMPT_LEN", "6144"))
MIN_RESPONSE_LEN = int(os.getenv("MIN_RESPONSE_LEN", "256"))
effective_max_prompt_len = None

# --- Stage 1 generation-speed observability (cooldown investigation) -------
GEN_WINDOW_SIZE = 20
_gen_history: deque = deque(maxlen=GEN_WINDOW_SIZE)


def _log_free_ram(context: str) -> None:
    """Prints host memory state via ctypes/GlobalMemoryStatusEx (no psutil)."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        print(
            f"[npu_server] host RAM at {context}: mem_load={st.dwMemoryLoad}% "
            f"free_phys={st.ullAvailPhys // (1024 * 1024)}MB "
            f"free_commit={st.ullAvailPageFile // (1024 * 1024)}MB"
        )
    except Exception as e:
        print(f"[npu_server] could not read host memory state: {e}")


# --- Model & Cache selection ------------------------------------------------
# Defaults to Nemotron-3.5-Bolt-E4B (Gemma 4 VLM IR). Override with
# MODEL_DIR=./qwen-4b-int4-ov to switch back to Qwen 4B without editing code.
MODEL_DIR = os.getenv("MODEL_DIR", "./bolt-e4b-base-int4-cw-ov")


def _is_vlm_model_dir(model_dir: str) -> bool:
    return (
        os.path.isfile(os.path.join(model_dir, "processor_config.json"))
        or os.path.isfile(os.path.join(model_dir, "openvino_language_model.xml"))
    )


DEFAULT_CACHE_DIR = (
    "./ov_npu_cache_bolt_6144" if _is_vlm_model_dir(MODEL_DIR) else "./.npu_cache"
)
CACHE_DIR = os.getenv("CACHE_DIR", DEFAULT_CACHE_DIR)
os.makedirs(CACHE_DIR, exist_ok=True)

# --- LoRA adapter (Qwen LLM path only; Bolt-E4B LoRA is already merged) -----
ADAPTER_DIR = "./lora_adapter"
ADAPTER_PATH = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")
LORA_ALPHA = float(os.getenv("LORA_ALPHA", "0.0"))
ADAPTER_ALPHA = LORA_ALPHA

lora_active = False
_cached_adapter = None
_cached_adapter_config = None


def _get_model_hidden_size(model_dir: str) -> Optional[int]:
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        return None
    try:
        import json
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if "hidden_size" in cfg:
            return cfg["hidden_size"]
        if isinstance(cfg.get("text_config"), dict):
            return cfg["text_config"].get("hidden_size")
        return None
    except Exception as e:
        print(f"[LoRA] Could not inspect {config_path}: {e}")
        return None


def _get_adapter_in_features(adapter_path: str) -> Optional[int]:
    if not os.path.isfile(adapter_path):
        return None
    try:
        from safetensors import safe_open
        with safe_open(adapter_path, framework="pt") as f:
            keys = list(f.keys())
            for k in keys:
                if "lora_A" in k and any(proj in k for proj in ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]):
                    shape = f.get_tensor(k).shape
                    if len(shape) >= 2:
                        return shape[1]
            for k in keys:
                if "lora_B" in k and any(proj in k for proj in ["o_proj", "down_proj"]):
                    shape = f.get_tensor(k).shape
                    if len(shape) >= 2:
                        return shape[0]
            for k in keys:
                if "lora_A" in k:
                    shape = f.get_tensor(k).shape
                    if len(shape) >= 2:
                        return shape[1]
    except Exception as e:
        print(f"[LoRA] Could not inspect adapter tensors in {adapter_path}: {e}")
    return None


def _load_adapter_config(model_dir: str):
    global lora_active, LORA_ALPHA, ADAPTER_ALPHA, _cached_adapter, _cached_adapter_config
    if _is_vlm_model_dir(model_dir):
        print(f"[LoRA] VLM model at '{model_dir}' uses merged weights — skipping runtime LoRA adapter.")
        lora_active = False
        return None

    if _cached_adapter_config is not None:
        return _cached_adapter_config

    LORA_ALPHA = float(os.getenv("LORA_ALPHA", "0.0"))
    ADAPTER_ALPHA = LORA_ALPHA

    if LORA_ALPHA <= 0.0:
        print(f"[LoRA] LORA_ALPHA={LORA_ALPHA} <= 0.0 — skipping adapter attachment completely (pure base model).")
        lora_active = False
        return None

    hidden_size = _get_model_hidden_size(model_dir)
    if not os.path.isfile(ADAPTER_PATH):
        print(f"[LoRA] No adapter found at '{ADAPTER_PATH}' — running base model without style adapter.")
        lora_active = False
        return None

    adapter_in_features = _get_adapter_in_features(ADAPTER_PATH)
    if hidden_size is not None and adapter_in_features is not None:
        if hidden_size != adapter_in_features:
            print(f"[npu_server] Model at '{model_dir}' hidden_size={hidden_size} != adapter in_features={adapter_in_features}. Skipping LoRA.")
            lora_active = False
            return None
        print(f"[npu_server] Dynamic LoRA check verified: hidden_size ({hidden_size}) == adapter in_features ({adapter_in_features}).")

    try:
        _cached_adapter = ov_genai.Adapter(str(ADAPTER_PATH))
        _cached_adapter_config = ov_genai.AdapterConfig(_cached_adapter, alpha=LORA_ALPHA)
        print(f"[LoRA] Loaded single global adapter instance from '{ADAPTER_PATH}' (alpha={LORA_ALPHA}).")
        lora_active = True
        return _cached_adapter_config
    except Exception as e:
        print(f"[LoRA] Failed to load adapter from '{ADAPTER_PATH}': {e} — running base model without style adapter.")
        lora_active = False
        return None


adapter_config = _load_adapter_config(MODEL_DIR)


def _get_eos_token_ids(model_dir: str) -> set[int]:
    eos_ids = set()
    for fname in ("generation_config.json", "config.json"):
        fpath = os.path.join(model_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            import json
            with open(fpath, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            for candidate in (cfg.get("eos_token_id"), (cfg.get("text_config") or {}).get("eos_token_id")):
                if isinstance(candidate, list):
                    eos_ids.update(int(x) for x in candidate)
                elif isinstance(candidate, int):
                    eos_ids.add(candidate)
        except Exception as e:
            print(f"[npu_server] Could not read {fpath}: {e}")

    if pipe is not None:
        try:
            tok = pipe.get_tokenizer()
            if hasattr(tok, "get_eos_token_id"):
                tok_eos = tok.get_eos_token_id()
                if isinstance(tok_eos, int) and tok_eos >= 0:
                    eos_ids.add(tok_eos)
                elif isinstance(tok_eos, (list, set, tuple)):
                    eos_ids.update(int(x) for x in tok_eos)
        except Exception:
            pass

    if not eos_ids and not _is_vlm_model_dir(model_dir):
        eos_ids = {151645, 151643}
    return eos_ids


def _clean_reply_text(text: str) -> str:
    """Strips stray <think>...</think> or Gemma 4 thought blocks from replies."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<\|thought>.*?<thought\|>", "", cleaned, flags=re.DOTALL)
    if "<think>" in cleaned and "</think>" not in cleaned:
        pre_think = cleaned.split("<think>")[0].strip()
        cleaned = pre_think if pre_think else cleaned.replace("<think>", "").strip()
    for tag in ("</think>", "<turn|>", "<|turn>", "<eos>", "<bos>"):
        cleaned = cleaned.replace(tag, "")
    return cleaned.strip()


def _should_use_conversational_mode(messages: List[Dict[str, str]], opts: Dict[str, Any], is_cot: bool) -> bool:
    """Opt-in only for Gemma 4's spoken-brevity prompt injection.
    Defaulting to False prevents Gemma 4's stock voice-assistant brevity override
    from clipping BotBot replies to 1 word or interfering with JSON/summarizer calls."""
    if "conversational_mode" in opts:
        return bool(opts["conversational_mode"])
    return False


_hf_tokenizer = None
_hf_tokenizer_path = None


def _get_hf_tokenizer():
    """Lazily loads HF AutoTokenizer for exact Gemma 4 tool-calling chat templates."""
    global _hf_tokenizer, _hf_tokenizer_path
    target = loaded_model_path if loaded_model_path else MODEL_DIR
    if _hf_tokenizer is not None and _hf_tokenizer_path == target:
        return _hf_tokenizer
    try:
        from transformers import AutoTokenizer
        _hf_tokenizer = AutoTokenizer.from_pretrained(target)
        _hf_tokenizer_path = target
        print(f"[template] Loaded HF AutoTokenizer from '{target}' for native tool templates.")
        return _hf_tokenizer
    except Exception as e:
        print(f"[template] HF AutoTokenizer unavailable ({e})")
        return None


def _normalize_vlm_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalizes messages for Gemma 4 / Bolt-E4B:
      - Folds all system messages into messages[0]
      - Preserves assistant tool_calls and role='tool' responses intact
      - Merges consecutive plain same-role turns and drops orphaned leading assistant turns
    """
    sys_parts: List[str] = []
    conv: List[Dict[str, Any]] = []

    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            if isinstance(content, str) and content.strip():
                sys_parts.append(content.strip())
            continue

        if role == "tool":
            conv.append({
                "role": "tool",
                "name": str(m.get("name") or "tool"),
                "content": str(content or ""),
            })
            continue

        if role == "assistant" and m.get("tool_calls"):
            conv.append({
                "role": "assistant",
                "content": str(content or ""),
                "tool_calls": m["tool_calls"],
            })
            continue

        text = str(content or "").strip()
        if not text:
            continue
        if conv and conv[-1]["role"] == role and not conv[-1].get("tool_calls"):
            conv[-1]["content"] = f"{conv[-1]['content']}\n{text}"
        else:
            conv.append({"role": role, "content": text})

    while conv and conv[0]["role"] == "assistant" and not conv[0].get("tool_calls"):
        conv.pop(0)

    normalized: List[Dict[str, Any]] = []
    if sys_parts:
        normalized.append({"role": "system", "content": "\n\n".join(sys_parts)})
    normalized.extend(conv)
    roles_summary = [m["role"][0] for m in normalized]
    print(f"[vlm_turns] normalized={len(normalized)} roles={''.join(roles_summary)}")
    return normalized


def _format_messages(
    messages: List[Dict[str, Any]],
    conversational_mode: bool = False,
    enable_thinking: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Applies the loaded tokenizer's chat template with native Gemma 4 tool & thinking support."""
    tokenizer = pipe.get_tokenizer()
    if is_vlm_pipeline:
        vlm_messages = _normalize_vlm_messages(messages)
        has_tool_turns = bool(tools) or any(
            m.get("role") == "tool" or m.get("tool_calls") for m in vlm_messages
        )
        if has_tool_turns:
            hf_tok = _get_hf_tokenizer()
            if hf_tok is not None:
                try:
                    return hf_tok.apply_chat_template(
                        vlm_messages,
                        tools=tools or None,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=bool(enable_thinking),
                    )
                except Exception as e:
                    print(f"[template] HF tool apply_chat_template failed ({e}); falling back to OV tokenizer")

        try:
            return tokenizer.apply_chat_template(
                vlm_messages,
                True,
                extra_context={
                    "enable_thinking": bool(enable_thinking),
                    "conversational_mode": conversational_mode,
                },
            )
        except Exception as e:
            print(f"[template] VLM apply_chat_template failed ({e}); using manual Gemma 4 format")
            p = "<bos>"
            for msg in vlm_messages:
                role = msg.get("role", "user")
                if role == "assistant":
                    role = "model"
                content = str(msg.get("content", ""))
                if role == "system":
                    if enable_thinking and not content.startswith("<|think|>"):
                        content = f"<|think|>\n{content}"
                    if conversational_mode:
                        content = (
                            f"{content}\n\nYou are having a spoken conversation with the user. "
                            "Respond as briefly as possible while still addressing their questions fully."
                        )
                p += f"<|turn>{role}\n{content}<turn|>\n"
            p += "<|turn>model\n"
            return p

    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    except Exception as e:
        print(f"[template] LLM apply_chat_template failed ({e}); using manual ChatML format")
        p = ""
        for msg in messages:
            p += f"<|im_start|>{msg.get('role', 'user')}\n{msg.get('content', '')}<|im_end|>\n"
        p += "<|im_start|>assistant\n"
        return p


def _build_pipeline(path: str, device: str, **kwargs):
    """Builds VLMPipeline (Bolt-E4B) or LLMPipeline (Qwen) with proven NPU 3720 flags."""
    global is_vlm_pipeline
    vlm = _is_vlm_model_dir(path)
    is_vlm_pipeline = vlm

    if "CACHE_DIR" not in kwargs:
        kwargs["CACHE_DIR"] = CACHE_DIR

    if vlm:
        if "NPU" in device.upper():
            # Empirically verified on Arrow Lake NPU 3720 (driver 32.0.100.5600, OV 2026.5):
            # - PREFILL_CHUNK_SIZE=512 avoids 2-tile VPUIP.ExtractFlatSlice LLVM abort
            # - PROPAGATE_SLICE_UP="NO" restores cos=0.99998 vs CPU FP32
            kwargs.setdefault("MIN_RESPONSE_LEN", MIN_RESPONSE_LEN)
            kwargs.setdefault("GENERATE_HINT", "BEST_PERF")
            kwargs.setdefault("NPUW_LLM_PREFILL_CHUNK_SIZE", 512)
            kwargs.setdefault("NPUW_LLM_PROPAGATE_SLICE_UP", "NO")
        return ov_genai.VLMPipeline(path, device, **kwargs)

    if adapter_config is not None:
        kwargs = {**kwargs, "adapters": adapter_config}
    return ov_genai.LLMPipeline(path, device, **kwargs)


# --- GPU overflow pipeline (lazy-compiled, disabled by default) -------------
gpu_pipe = None
gpu_compile_failed = False
gpu_compile_lock = asyncio.Lock()
gpu_lock = asyncio.Lock()
NPU_SAFE_PROMPT_TOKENS = max(512, MAX_PROMPT_LEN - 644)
GPU_FALLBACK_ENABLED = False


class ChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    stream: Optional[bool] = False
    options: Optional[Dict[str, Any]] = None
    is_cot: Optional[bool] = False
    prefill_opener: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None


@app.on_event("startup")
def startup_event():
    global pipe, loaded_model_path, effective_max_prompt_len, adapter_config

    selected_path = MODEL_DIR
    selected_name = "Bolt-E4B INT4 (VLM)" if _is_vlm_model_dir(selected_path) else "Qwen 4B INT4 (LLM)"

    if not os.path.isdir(selected_path):
        print(f"ERROR: model directory '{selected_path}' not found.")
        return

    adapter_config = _load_adapter_config(selected_path)

    import sys
    device = "NPU"
    for arg in sys.argv:
        if arg.startswith("--device="):
            device = arg.split("=")[1]
        elif arg == "--device" and sys.argv.index(arg) + 1 < len(sys.argv):
            device = sys.argv[sys.argv.index(arg) + 1]

    print(f"Loading/compiling {selected_name} from '{selected_path}' onto '{device}' with MAX_PROMPT_LEN={MAX_PROMPT_LEN}...")
    start_time = time.time()
    _log_free_ram("startup (before model load)")
    try:
        pipe = _build_pipeline(selected_path, device, MAX_PROMPT_LEN=MAX_PROMPT_LEN)
        loaded_model_path = selected_path
        effective_max_prompt_len = MAX_PROMPT_LEN
        print(f"Model ready on '{device}' with MAX_PROMPT_LEN={MAX_PROMPT_LEN} in {time.time() - start_time:.2f}s!")
    except Exception as e:
        _log_free_ram(f"load failure on '{device}' with MAX_PROMPT_LEN={MAX_PROMPT_LEN}")
        print(f"Failed to load onto '{device}' with MAX_PROMPT_LEN: {e}")
        print("Retrying on same device without MAX_PROMPT_LEN...")
        try:
            pipe = _build_pipeline(selected_path, device)
            loaded_model_path = selected_path
            print(f"Model ready on '{device}' (default MAX_PROMPT_LEN) in {time.time() - start_time:.2f}s!")
        except Exception as e2:
            _log_free_ram(f"load failure on '{device}' without MAX_PROMPT_LEN")
            print(f"Failed retry on same device: {e2}")

            fallbacks = ["GPU", "CPU"]
            success = False
            for fallback in fallbacks:
                if fallback == device:
                    continue
                print(f"Attempting fallback to '{fallback}'...")
                try:
                    start_fallback = time.time()
                    pipe = _build_pipeline(selected_path, fallback)
                    loaded_model_path = selected_path
                    effective_max_prompt_len = MAX_PROMPT_LEN
                    print(f"Model loaded on '{fallback}' fallback in {time.time() - start_fallback:.2f}s!")
                    success = True
                    break
                except Exception as fe:
                    _log_free_ram(f"fallback load failure on '{fallback}'")
                    print(f"Failed fallback to '{fallback}': {fe}")

            if not success:
                _log_free_ram("total load failure (all devices/fallbacks)")
                print("CRITICAL ERROR: Failed to load model on any device or fallback!")


def extract_token_count(encoded) -> Optional[int]:
    if hasattr(encoded, "input_ids"):
        ids = encoded.input_ids
        for attr in ("shape", "get_shape"):
            if hasattr(ids, attr):
                try:
                    s = getattr(ids, attr)() if callable(getattr(ids, attr)) else getattr(ids, attr)
                    return int(s[-1])
                except Exception:
                    pass
        if hasattr(ids, "data"):
            arr = ids.data
            if hasattr(arr, "shape"):
                return int(arr.shape[-1])
            try:
                return int(len(arr))
            except Exception:
                pass
        try:
            return int(len(ids))
        except Exception:
            pass
    if hasattr(encoded, "shape"):
        try:
            return int(encoded.shape[-1])
        except Exception:
            pass
    try:
        return int(len(encoded))
    except Exception:
        return None


def estimate_tokens(prompt: str) -> Optional[int]:
    global pipe
    if not pipe:
        return None
    try:
        tokenizer = pipe.get_tokenizer()
        try:
            encoded = tokenizer.encode(prompt, add_special_tokens=False)
        except TypeError:
            encoded = tokenizer.encode(prompt)
        n = extract_token_count(encoded)
        if n is not None:
            return n
    except Exception as e:
        print(f"[token estimate] failed, assuming prompt fits NPU: {e}")
    return None


async def get_gpu_pipeline():
    global gpu_pipe, gpu_compile_failed, loaded_model_path
    if gpu_pipe is not None:
        return gpu_pipe
    if gpu_compile_failed:
        return None

    async with gpu_compile_lock:
        if gpu_pipe is not None:
            return gpu_pipe
        if gpu_compile_failed:
            return None

        print(f"[GPU fallback] Compiling {loaded_model_path} onto 'GPU'...")
        start_time = time.time()
        loop = asyncio.get_event_loop()
        try:
            gpu_pipe = await loop.run_in_executor(
                None, lambda: _build_pipeline(loaded_model_path, "GPU")
            )
            print(f"[GPU fallback] Compiled in {time.time() - start_time:.2f}s.")
            return gpu_pipe
        except Exception as e:
            print(f"[GPU fallback] Compilation failed, will not retry: {e}")
            gpu_compile_failed = True
            return None


def _to_id_list(obj) -> List[int]:
    if obj is None:
        return []
    if hasattr(obj, "data"):
        obj = obj.data
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], (list, tuple)):
        obj = obj[0]
    return [int(x) for x in obj] if isinstance(obj, (list, tuple)) else []


class _RawTokenStreamer(ov_genai.StreamerBase):
    """Captures raw generated token IDs so Gemma 4 special tokens (<|channel>, <|tool_call>) survive decoding."""

    def __init__(self):
        super().__init__()
        self.token_ids: List[int] = []

    def write(self, token):
        if isinstance(token, (list, tuple)):
            self.token_ids.extend(int(t) for t in token)
        else:
            self.token_ids.append(int(token))
        return ov_genai.StreamingStatus.RUNNING

    def end(self):
        return


def _extract_reply_text(
    res,
    tokenizer=None,
    prompt: str = "",
    keep_special_tokens: bool = False,
    captured_ids: Optional[List[int]] = None,
) -> str:
    if keep_special_tokens and tokenizer is not None:
        if captured_ids:
            try:
                raw = tokenizer.decode(captured_ids, skip_special_tokens=False)
                print(f"[native_raw] tokens={len(captured_ids)} len={len(raw)} preview={raw[:220]!r}")
                return raw
            except Exception as e:
                print(f"[native_raw] streamer decode fallback: {e}")

        if hasattr(res, "full_token_ids"):
            try:
                seq = _to_id_list(res.full_token_ids)
                if seq:
                    gen_ids = seq
                    if prompt:
                        try:
                            enc = tokenizer.encode(prompt, add_special_tokens=False)
                            p_ids = _to_id_list(getattr(enc, "input_ids", enc))
                        except Exception:
                            enc = tokenizer.encode(prompt)
                            p_ids = _to_id_list(getattr(enc, "input_ids", enc))
                        if p_ids and len(seq) >= len(p_ids) and seq[:len(p_ids)] == p_ids:
                            gen_ids = seq[len(p_ids):]
                    raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
                    print(f"[native_raw] full_ids={len(gen_ids)} len={len(raw)} preview={raw[:220]!r}")
                    return raw
            except Exception as e:
                print(f"[native_raw] full_token_ids decode fallback: {e}")

    if isinstance(res, str):
        return res
    if hasattr(res, "texts") and res.texts:
        return str(res.texts[0])
    return str(res)


def _invoke_generate(
    target_pipe,
    prompt: str,
    config: ov_genai.GenerationConfig,
    keep_special_tokens: bool = False,
) -> str:
    streamer = _RawTokenStreamer() if keep_special_tokens else None
    if is_vlm_pipeline:
        if streamer is not None:
            res = target_pipe.generate(prompt, generation_config=config, streamer=streamer)
        else:
            res = target_pipe.generate(prompt, generation_config=config)
    else:
        if streamer is not None:
            res = target_pipe.generate(prompt, config, streamer)
        else:
            res = target_pipe.generate(prompt, config)
    tok = target_pipe.get_tokenizer() if keep_special_tokens else None
    captured = streamer.token_ids if streamer is not None else None
    return _extract_reply_text(
        res,
        tokenizer=tok,
        prompt=prompt,
        keep_special_tokens=keep_special_tokens,
        captured_ids=captured,
    )


def run_inference(
    target_pipe,
    prompt: str,
    config: ov_genai.GenerationConfig,
    keep_special_tokens: bool = False,
) -> str:
    """Serialized execution with NPU Uptime Guard auto-recovery."""
    global pipe, loaded_model_path, effective_max_prompt_len
    with npu_infer_lock:
        try:
            return _invoke_generate(target_pipe, prompt, config, keep_special_tokens=keep_special_tokens)
        except RuntimeError as e:
            err_str = str(e)
            if any(k in err_str for k in ("DEVICE_LOST", "ZE_RESULT_ERROR", "infer_request", "RuntimeError")):
                print(f"[NPU Uptime Guard] NPU error encountered: {e}. Auto-recovering pipeline from cache...")
                try:
                    gc.collect()
                    target_model = loaded_model_path if loaded_model_path else MODEL_DIR
                    pipe = _build_pipeline(target_model, "NPU", MAX_PROMPT_LEN=MAX_PROMPT_LEN)
                    effective_max_prompt_len = MAX_PROMPT_LEN
                    print("[NPU Uptime Guard] Pipeline recovered successfully. Retrying generation...")
                    return _invoke_generate(pipe, prompt, config, keep_special_tokens=keep_special_tokens)
                except Exception as rec_err:
                    print(f"[NPU Uptime Guard] Recovery retry failed: {rec_err}")
                    raise e
            raise e


@app.get("/")
def read_root():
    return {
        "status": "NPU Offloader Server is running",
        "loaded_model": loaded_model_path if loaded_model_path else "None",
        "pipeline_type": "vlm" if is_vlm_pipeline else "llm",
    }


@app.get("/api/health")
@app.get("/health")
def health():
    snap = list(_gen_history)
    speeds = [r["chars_per_sec"] for r in snap]
    generation_speed_window = {
        "note": "throughput proxy (output chars/sec), NOT a temperature",
        "window_size": GEN_WINDOW_SIZE,
        "samples": len(snap),
        "avg_chars_per_sec": round(sum(speeds) / len(speeds), 2) if speeds else None,
        "min_chars_per_sec": round(min(speeds), 2) if speeds else None,
        "max_chars_per_sec": round(max(speeds), 2) if speeds else None,
        "oldest_sample_ts": snap[0]["ts"] if snap else None,
        "newest_sample_ts": snap[-1]["ts"] if snap else None,
    }

    return {
        "status": "ok" if pipe else "no_model",
        "model_loaded": pipe is not None,
        "pipeline_type": "vlm" if is_vlm_pipeline else "llm",
        "loaded_model": loaded_model_path if loaded_model_path else None,
        "model_dir": loaded_model_path if loaded_model_path else MODEL_DIR,
        "lora_active": lora_active,
        "effective_max_prompt_len": effective_max_prompt_len,
        "safe_prompt_tokens": (
            max(0, effective_max_prompt_len - 644)
            if effective_max_prompt_len else None
        ),
        "generation_speed_window": generation_speed_window,
    }


class EstimateTokensRequest(BaseModel):
    messages: List[Dict[str, str]]


@app.post("/api/estimate_tokens")
def estimate_tokens_endpoint(payload: EstimateTokensRequest):
    global pipe
    if not pipe:
        raise HTTPException(status_code=503, detail="Model pipeline is not initialized.")
    try:
        conv_mode = _should_use_conversational_mode(payload.messages, {}, False)
        prompt = _format_messages(payload.messages, conversational_mode=conv_mode)
        n = estimate_tokens(prompt)
        if n is None:
            raise HTTPException(status_code=500, detail="tokenization failed")
        return {"prompt_tokens": n}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"estimate_tokens error: {e}")


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    global pipe
    if not pipe:
        raise HTTPException(status_code=503, detail="Model pipeline is not initialized or loaded.")

    # Start from the pipeline's native generation_config so Gemma 4 / Qwen EOS IDs are preserved
    try:
        config = pipe.get_generation_config()
    except Exception:
        config = ov_genai.GenerationConfig()

    config.max_new_tokens = 256
    if is_vlm_pipeline:
        config.apply_chat_template = False

    active_model_dir = loaded_model_path if loaded_model_path else MODEL_DIR
    eos_token_ids = _get_eos_token_ids(active_model_dir)
    if eos_token_ids:
        existing_stops = set(getattr(config, "stop_token_ids", set()) or set())
        config.stop_token_ids = existing_stops | set(eos_token_ids)
        if not is_vlm_pipeline:
            primary_eos = min(eos_token_ids)
            try:
                config.set_eos_token_id(primary_eos)
            except Exception:
                config.eos_token_id = primary_eos

    config.stop_strings = {
        "\n.\n",
        ".\n.",
        ". . .",
        "I'm here. I'm here",
        "<turn|>",
        "<|turn>",
        "<eos>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>",
        "\nUser:",
        "\nYou:",
        "\nuser:",
        "\nassistant:",
    }
    config.include_stop_str_in_output = False

    temp = 0.55
    top_p = 0.90
    top_k = 20
    rep_penalty = 1.05

    opts = payload.options or {}
    if opts:
        if "num_predict" in opts:
            config.max_new_tokens = int(opts["num_predict"])
        temp = opts.get("temperature", temp)
        top_p = opts.get("top_p", top_p)
        top_k = opts.get("top_k", top_k)
        if "repeat_penalty" in opts:
            rep_penalty = opts["repeat_penalty"]
        elif "repetition_penalty" in opts:
            rep_penalty = opts["repetition_penalty"]
        if "no_repeat_ngram_size" in opts and hasattr(config, "no_repeat_ngram_size"):
            try:
                config.no_repeat_ngram_size = int(opts["no_repeat_ngram_size"])
            except Exception as e:
                print(f"[decode_guard] could not set no_repeat_ngram_size: {e}")
        if "presence_penalty" in opts:
            config.presence_penalty = float(opts["presence_penalty"])
        if "frequency_penalty" in opts:
            config.frequency_penalty = float(opts["frequency_penalty"])
        if isinstance(opts.get("stop"), list):
            config.stop_strings = set(config.stop_strings) | {
                str(s) for s in opts["stop"] if isinstance(s, str) and s
            }

    if float(temp) <= 0.0:
        config.do_sample = False
    else:
        config.do_sample = True
        config.temperature = float(temp)
        config.top_p = float(top_p)
        if top_k > 0:
            config.top_k = int(top_k)

    config.repetition_penalty = float(rep_penalty)

    if opts and "rng_seed" in opts:
        config.rng_seed = int(opts["rng_seed"])
    else:
        config.rng_seed = random.randrange(2**31)

    prefill = ""
    if payload.prefill_opener:
        prefill = payload.prefill_opener.strip()
    elif opts and "prefill_opener" in opts:
        prefill = str(opts["prefill_opener"]).strip()

    is_cot_request = bool(payload.is_cot or (opts and opts.get("is_cot")))
    active_tools = payload.tools if (is_vlm_pipeline and payload.tools) else None
    has_tools = bool(active_tools)
    enable_thinking = bool(is_vlm_pipeline and (is_cot_request or (opts and opts.get("enable_thinking"))))
    keep_special = bool(enable_thinking or has_tools or (opts and opts.get("keep_special_tokens")))
    if has_tools:
        config.stop_strings = set(config.stop_strings) | {"<|tool_response>"}
    conv_mode = _should_use_conversational_mode(payload.messages, opts, is_cot_request)
    max_allowed_prompt = MAX_PROMPT_LEN - config.max_new_tokens - 64

    messages = [dict(m) for m in payload.messages]
    prompt = _format_messages(
        messages,
        conversational_mode=conv_mode,
        enable_thinking=enable_thinking,
        tools=active_tools,
    )
    if prefill:
        prompt = prompt + f"{prefill} "
    tok_est = estimate_tokens(prompt)
    if tok_est is None:
        tok_est = len(prompt) // 3

    if tok_est > max_allowed_prompt and len(messages) > 2:
        print(f"[prompt_guard] Prompt tokens ({tok_est}) > max allowed ({max_allowed_prompt}). Pruning history...")
        while tok_est > max_allowed_prompt and len(messages) > 2:
            drop_idx = next(
                (
                    i for i in range(1, len(messages) - 1)
                    if messages[i].get("role") in ("user", "assistant") and not messages[i].get("tool_calls")
                ),
                None,
            )
            if drop_idx is None:
                break
            messages.pop(drop_idx)
            prompt = _format_messages(
                messages,
                conversational_mode=conv_mode,
                enable_thinking=enable_thinking,
                tools=active_tools,
            )
            if prefill:
                prompt = prompt + f"{prefill} "
            tok_est = estimate_tokens(prompt)
            if tok_est is None:
                tok_est = len(prompt) // 3
        print(f"[prompt_guard] Pruned prompt to {tok_est} tokens across {len(messages)} turns.")

    if tok_est > max_allowed_prompt and messages and messages[-1].get("role") == "user":
        excess_chars = (tok_est - max_allowed_prompt) * 4 + 128
        if len(str(messages[-1].get("content", ""))) > excess_chars:
            messages[-1]["content"] = str(messages[-1]["content"])[:-excess_chars] + " [truncated]"
            prompt = _format_messages(
                messages,
                conversational_mode=conv_mode,
                enable_thinking=enable_thinking,
                tools=active_tools,
            )
            if prefill:
                prompt = prompt + f"{prefill} "

    # Guarantee <|think|> is present in the system turn whenever enable_thinking=True
    if is_vlm_pipeline and enable_thinking and "<|think|>" not in prompt:
        if "<|turn>system\n" in prompt:
            prompt = prompt.replace("<|turn>system\n", "<|turn>system\n<|think|>\n", 1)

    # On CoT requests, open Bolt-E4B's native <|channel>thought\n channel directly
    # so short turns never skip thinking; normal non-CoT chat stays untouched.
    cot_prefixed = False
    native_thought_prefixed = False
    if is_cot_request and not prefill:
        if is_vlm_pipeline:
            if not prompt.endswith("<|channel>thought\n"):
                prompt = prompt + "<|channel>thought\n"
                native_thought_prefixed = True
        else:
            prompt = prompt + "<reasoning>\n"
            cot_prefixed = True

    target_pipe = pipe
    target_device = "NPU"
    target_lock = npu_lock

    token_estimate = estimate_tokens(prompt)
    if token_estimate is not None and token_estimate > NPU_SAFE_PROMPT_TOKENS:
        if not GPU_FALLBACK_ENABLED:
            print(f"[routing] prompt estimated at {token_estimate} tokens (> {NPU_SAFE_PROMPT_TOKENS}) — GPU fallback disabled, attempting NPU anyway")
        else:
            candidate = await get_gpu_pipeline()
            if candidate is not None:
                target_pipe = candidate
                target_device = "GPU"
                target_lock = gpu_lock

    t0 = time.time()
    async with target_lock:
        loop = asyncio.get_event_loop()
        try:
            reply = await loop.run_in_executor(None, run_inference, target_pipe, prompt, config, keep_special)
            if keep_special:
                _pre_cut = reply
                for cut in ("<|tool_response>", "<turn|>", "<eos>"):
                    if cut in reply:
                        reply = reply.split(cut, 1)[0]
                if len(_pre_cut) - len(reply) > 25:
                    print(f"[native_tail_cut] stripped {len(_pre_cut) - len(reply)} chars tail={_pre_cut[len(reply):][:180]!r}")
                for tag in ("<|turn>model", "<|turn>", "<bos>", "<pad>"):
                    reply = reply.replace(tag, "")
                reply = reply.strip()
                if native_thought_prefixed and not reply.startswith("<|channel>"):
                    reply = "<|channel>thought\n" + reply
            elif cot_prefixed:
                for tag in ("<turn|>", "<|turn>", "<eos>", "<bos>"):
                    reply = reply.replace(tag, "")
                reply = reply.strip()
                if not reply.startswith("<reasoning>"):
                    reply = "<reasoning>\n" + reply
            elif not is_cot_request:
                reply = _clean_reply_text(reply)
            if prefill:
                clean_text = reply.strip()
                if clean_text.lower().startswith(prefill.lower()):
                    clean_text = clean_text[len(prefill):].lstrip(" ,.!?")
                if re.match(r"^(?:nah|no|yeah|yep|honestly|fair|fair enough|oof|man|hey|bro|lowkey|ngl)\b", clean_text, re.I):
                    reply = clean_text
                else:
                    reply = f"{prefill} {clean_text}".strip()
        except Exception as e:
            print(f"Inference generation error on {target_device}: {e}")
            raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    gen_time = time.time() - t0
    print(f"[{target_device} Server] Generated {len(reply)} chars in {gen_time:.2f}s")

    _gen_history.append({
        "ts": time.time(),
        "gen_time": round(gen_time, 2),
        "output_chars": len(reply),
        "chars_per_sec": round(len(reply) / gen_time, 2) if gen_time > 0 else 0.0,
        "device": target_device,
    })

    return {
        "message": {
            "role": "assistant",
            "content": reply,
        }
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=11435)