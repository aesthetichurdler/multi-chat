import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from openai import OpenAI, APIStatusError, PermissionDeniedError


# API_KEYS = {
#     "gemini": "ENTER_YOUR_GEMINI_API_KEY_HERE",
#     "openai": "ENTER_YOUR_OPENAI_API_KEY_HERE",
#     "deepseek": "ENTER_YOUR_DEEPSEEK_API_KEY_HERE",
#     "grok": "ENTER_YOUR_GROK_API_KEY_HERE"
# }

# ============================================================
# CONFIG
# ============================================================



STATE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_PATH = os.path.join(STATE_DIR, "memory.json")
HISTORY_PATH = os.path.join(STATE_DIR, "history.json")
STATS_PATH = os.path.join(STATE_DIR, "stats.json")

WINDOW_TURNS = 6                    
# 每个模型最多保留 6 轮历史
# 对 OpenAI/DeepSeek/Grok：每次请求会把
# system_memory + 该模型自己的 windowed history + 当前 user_input 发给模型。
# 对 Gemini：Gemini session 本身在当前运行中会记得上下文；重启后它不记得，所以我们会用 memory.json 来 seed
COMPRESS_EVERY = 8
MEMORY_MODEL = "gpt-5-mini"
FALLBACK_SUMMARY_MAX_CHARS = 800


# ============================================================
# PERSISTENCE
# ============================================================
def load_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ============================================================
# UI HELPERS
# ============================================================
def ask_yes_no(prompt: str, default: Optional[bool] = None) -> bool:
    suffix = ""
    if default is True:
        suffix = " [Y/n]"
    elif default is False:
        suffix = " [y/N]"

    while True:
        raw = input(f"{prompt}{suffix}: ").strip().lower()
        if not raw and default is not None:
            return default
        if raw in ["y", "yes"]:
            return True
        if raw in ["n", "no"]:
            return False
        print("Please enter y/n.")


def choose_model(provider: str, default_model: str) -> str:
    """
    Fix: treat 'default' / 'd' as choosing the default model.
    """
    raw = input(f"Choose {provider.upper()} model (default: {default_model}): ").strip()
    if not raw:
        return default_model
    if raw.lower() in ["default", "d"]:
        return default_model
    return raw


def read_user_message() -> Optional[str]:
    """
    Multiline paste support.
    Finish with /send
    Exit with /exit or /quit (with confirmation)
    Ctrl+C also triggers confirmation.
    """
    try:
        first = input("\nYou: ")
    except KeyboardInterrupt:
        print()  # newline after ^C
        if ask_yes_no("Do you really want to exit this conversation?", default=False):
            return None
        return ""  # cancel exit; go back to prompt

    first = first.rstrip("\n")
    cmd = first.strip().lower()

    # typed exit/quit
    if cmd in ["/exit", "/quit", "exit", "quit"]:
        if ask_yes_no("Do you really want to exit this conversation?", default=False):
            return None
        return ""  # cancel exit

    lines = [first]
    while True:
        try:
            line = input()
        except KeyboardInterrupt:
            print()
            if ask_yes_no("Do you really want to exit this conversation?", default=False):
                return None
            continue  # cancel exit; continue multi-line input

        cmd = line.strip().lower()
        if cmd in ["/exit", "/quit", "exit", "quit"]:
            if ask_yes_no("Do you really want to exit this conversation?", default=False):
                return None
            continue  # cancel exit; keep editing multi-line
        if cmd == "/clear":
            print("(cleared draft; start over. Type /send to send, /exit to quit.)")
            # restart drafting: read first line again
            return read_user_message()    
        if cmd == "/send":
            break
        lines.append(line)

    msg = "\n".join(lines).strip()
    return msg if msg else ""


# ============================================================
# MEMORY (LONG-TERM)
# ============================================================
def extract_preferences(user_text: str) -> Dict[str, str]:
    prefs: Dict[str, str] = {}

    m = re.search(r"\b(my|mine)\s+favou?rite\s+color\s+is\s+([a-zA-Z]+)\b", user_text, re.I)
    if m:
        prefs["favorite_color"] = m.group(2).lower()

    m = re.search(r"\bcall\s+me\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b", user_text, re.I)
    if m:
        prefs["preferred_name"] = m.group(1)

    m = re.search(r"\bi\s+like\s+(.+)$", user_text, re.I)
    if m:
        like = m.group(1).strip()
        if 0 < len(like) <= 80:
            prefs["likes"] = like

    return prefs


def update_summary_fallback(summary: str,
                           user_text: str,
                           assistant_texts: List[str],
                           max_len: int = FALLBACK_SUMMARY_MAX_CHARS) -> str:
    pieces = []
    if user_text.strip():
        pieces.append(f"User: {user_text.strip()}")
    for a in assistant_texts:
        if a.strip():
            pieces.append(f"Assistant: {a.strip()}")
    chunk = " | ".join(pieces)

    if not summary:
        new_summary = chunk
    else:
        new_summary = summary + " || " + chunk

    if len(new_summary) > max_len:
        new_summary = new_summary[-max_len:]
    return new_summary


def build_memory_block(memory: Dict[str, Any]) -> str:
    profile = memory.get("profile", {})
    summary = memory.get("summary", "")

    lines = ["Long-term memory (persisted):"]
    if isinstance(profile, dict) and profile:
        for k, v in profile.items():
            lines.append(f"- {k}: {v}")
    if isinstance(summary, str) and summary.strip():
        lines.append(f"- recent_summary: {summary.strip()}")
    if len(lines) == 1:
        lines.append("- (none yet)")
    return "\n".join(lines)


def compress_history_with_openai(client: OpenAI,
                                 old_messages: List[Dict[str, str]],
                                 current_memory: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    memory_block = build_memory_block(current_memory)

    prompt = (
        "You are a memory compressor for a chat assistant.\n"
        "Given (1) existing long-term memory and (2) older chat messages,\n"
        "produce UPDATED long-term memory JSON with:\n"
        "- profile: stable user facts/preferences only (explicitly stated)\n"
        "- summary: <= 120 words\n"
        "Rules:\n"
        "- Only include facts the user explicitly stated.\n"
        "- Do NOT infer sensitive attributes.\n"
        "- Prefer stable preferences over one-off details.\n"
        "- If uncertain, omit.\n"
        "Return ONLY valid JSON.\n\n"
        f"EXISTING_MEMORY:\n{memory_block}\n\n"
        f"OLD_MESSAGES_JSON:\n{json.dumps(old_messages, ensure_ascii=False)}\n"
    )

    try:
        resp = client.chat.completions.create(
            model=MEMORY_MODEL,
            messages=[
                {"role": "system", "content": "You compress chat history into durable memory."},
                {"role": "user", "content": prompt},
            ],
        )
        text = resp.choices[0].message.content or "{}"
        new_mem = json.loads(text)

        updated = dict(current_memory)
        updated.setdefault("profile", {})
        updated.setdefault("summary", "")

        if isinstance(new_mem.get("profile"), dict):
            updated["profile"].update(new_mem["profile"])

        if isinstance(new_mem.get("summary"), str) and new_mem["summary"].strip():
            updated["summary"] = new_mem["summary"].strip()

        updated["updated_at"] = datetime.now(timezone.utc).isoformat()
        return updated, True
    except Exception:
        return current_memory, False


# ============================================================
# MODELS: VERIFY + DISPLAY
# ============================================================
def verify_openai_model(client: OpenAI, model_id: str) -> Tuple[Optional[bool], List[str]]:
    """
    Returns (verified?, some_model_ids).
    verified is None if the check failed (network/auth/etc).
    """
    try:
        resp = client.models.list()
        ids = [m.id for m in resp.data]
        return (model_id in ids), ids[:30]
    except Exception:
        return None, []


def verify_gemini_model(gem_client: Any, model_id: str) -> Tuple[Optional[bool], List[str], str]:
    """
    google-genai ListModels usually returns names like "models/gemini-2.0-flash".
    We'll compare both "models/<id>" and "<id>" robustly.
    Returns (verified?, sample_models, chosen_normalized_for_create)
    """
    try:
        models = list(gem_client.models.list())
        names = []
        for m in models:
            name = getattr(m, "name", None)
            if isinstance(name, str):
                names.append(name)

        candidate_a = model_id
        candidate_b = f"models/{model_id}"
        name_set = set(names)

        if candidate_a in name_set:
            return True, names[:30], candidate_a
        if candidate_b in name_set:
            return True, names[:30], model_id  # chats.create expects the short id

        # If not found, try to pick a reasonable fallback: first gemini* non-embedding
        filtered = []
        for n in names:
            low = n.lower()
            if "gemini" in low and "embed" not in low and "embedding" not in low:
                filtered.append(n)

        # normalize: "models/<x>" -> "<x>"
        if filtered:
            fallback_full = filtered[0]
            fallback_short = fallback_full.replace("models/", "")
            return False, names[:30], fallback_short

        return False, names[:30], model_id
    except Exception:
        return None, [], model_id


# ============================================================
# SETUP
# ============================================================
def setup_models() -> Tuple[Dict[str, bool], Dict[str, str]]:
    enabled: Dict[str, bool] = {}
    model_choice: Dict[str, str] = {}

    print("--- Model Configuration ---")
    for provider in ["gemini", "openai", "deepseek", "grok"]:
        if ask_yes_no(f"Enable {provider.upper()}?", default=False):
            enabled[provider] = True
            if provider == "openai":
                model_choice[provider] = choose_model(provider, "gpt-5-mini")
            elif provider == "gemini":
                model_choice[provider] = choose_model(provider, "gemini-2.0-flash")
            elif provider == "deepseek":
                model_choice[provider] = choose_model(provider, "deepseek-chat")
            elif provider == "grok":
                model_choice[provider] = choose_model(provider, "grok-3")
        else:
            enabled[provider] = False

    enabled = {k: v for k, v in enabled.items() if v}
    return enabled, model_choice


def per_prompt_routing(enabled: Dict[str, bool]) -> Dict[str, bool]:
    route: Dict[str, bool] = {}
    for provider in enabled.keys():
        route[provider] = ask_yes_no(f"*to {provider} (y/n)*", default=True)
    return {k: v for k, v in route.items() if v}


# ============================================================
# LLM CALLS
# ============================================================
def seed_gemini_memory(chat_session: Any, memory_block: str) -> None:
    try:
        chat_session.send_message(
            "System memory for this user (use as context):\n" + memory_block
        )
    except Exception:
        pass


def gemini_stream_chat(chat_session: Any, model_id: str, user_input: str) -> str:
    print(f"\nGemini ({model_id}): ", end="", flush=True)
    full_reply = ""
    response_stream = chat_session.send_message_stream(user_input)
    for chunk in response_stream:
        if chunk.text:
            print(chunk.text, end="", flush=True)
            full_reply += chunk.text
    print()
    return full_reply


def openai_like_stream_chat(client: OpenAI,
                            model_id: str,
                            system_memory: str,
                            history: List[Dict[str, str]],
                            user_input: str,
                            display_name: str) -> str:
    messages = [{"role": "system", "content": system_memory}] + history + [
        {"role": "user", "content": user_input}
    ]

    print(f"\n{display_name} ({model_id}): ", end="", flush=True)

    stream = client.chat.completions.create(
        model=model_id,
        messages=messages,
        stream=True,
    )

    full_reply = ""
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            print(delta.content, end="", flush=True)
            full_reply += delta.content
    print()
    return full_reply


# ============================================================
# HISTORY WINDOWING + COMPRESSION
# ============================================================
def window_history(messages: List[Dict[str, str]], window_turns: int) -> List[Dict[str, str]]:
    keep_n = window_turns * 2
    if len(messages) <= keep_n:
        return messages
    return messages[-keep_n:]


def maybe_compress_histories(enabled: Dict[str, bool],
                             clients: Dict[str, Any],
                             histories: Dict[str, List[Dict[str, str]]],
                             memory: Dict[str, Any],
                             stats: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    turns = int(stats.get("turns", 0))
    if turns == 0 or turns % COMPRESS_EVERY != 0:
        return memory, False

    if "openai" not in enabled or "openai" not in clients:
        for k in list(histories.keys()):
            histories[k] = window_history(histories.get(k, []), WINDOW_TURNS)
        return memory, False

    openai_hist = histories.get("openai", [])
    keep_n = WINDOW_TURNS * 2
    if len(openai_hist) <= keep_n:
        for k in list(histories.keys()):
            histories[k] = window_history(histories.get(k, []), WINDOW_TURNS)
        return memory, False

    old = openai_hist[:-keep_n]
    new_memory, ok = compress_history_with_openai(clients["openai"], old, memory)

    for k in list(histories.keys()):
        histories[k] = window_history(histories.get(k, []), WINDOW_TURNS)

    return new_memory, ok


# ============================================================
# MAIN
# ============================================================
def start_multi_chat() -> None:
    enabled, model_choice = setup_models()
    if not enabled:
        print("No models enabled. Exiting.")
        return

    memory = load_json(MEMORY_PATH, {"profile": {}, "summary": "", "updated_at": None})
    histories = load_json(HISTORY_PATH, {"gemini": [], "openai": [], "deepseek": [], "grok": []})
    stats = load_json(STATS_PATH, {"turns": 0})

    clients: Dict[str, Any] = {}
    sessions: Dict[str, Any] = {}

    # Init clients
    if "openai" in enabled:
        clients["openai"] = OpenAI(api_key=API_KEYS["openai"])
    if "deepseek" in enabled:
        clients["deepseek"] = OpenAI(api_key=API_KEYS["deepseek"], base_url="https://api.deepseek.com")
    if "grok" in enabled:
        clients["grok"] = OpenAI(api_key=API_KEYS["grok"], base_url="https://api.x.ai/v1")
    if "gemini" in enabled:
        clients["gemini_client"] = genai.Client(api_key=API_KEYS["gemini"])

    
    # Verify models + normalize Gemini model choice if needed
    
    verified_lines = []
    model_status: Dict[str, str] = {}
    if "openai" in enabled:
        ok, sample = verify_openai_model(clients["openai"], model_choice["openai"])
        if ok is True:
            model_status["openai"] = "verified" 
            verified_lines.append(f"- OpenAI model: {model_choice['openai']} (verified)")
        elif ok is False:
            model_status["openai"] = "not_found"  
            verified_lines.append(f"- OpenAI model: {model_choice['openai']} (NOT FOUND/NO ACCESS)")
            if sample:
                verified_lines.append(f"  e.g. available: {', '.join(sample[:10])}")
        else:
            model_status["openai"] = "verify_failed" 
            verified_lines.append(f"- OpenAI model: {model_choice['openai']} (verify failed)")

    if "gemini" in enabled:
        ok, sample, normalized = verify_gemini_model(clients["gemini_client"], model_choice["gemini"])
        if normalized != model_choice["gemini"]:
            # auto-fix
            model_choice["gemini"] = normalized
        if ok is True:
            model_status["gemini"] = "verified"
            verified_lines.append(f"- Gemini model: {model_choice['gemini']} (verified)")
        elif ok is False:
            model_status["gemini"] = "not_found"
            verified_lines.append(f"- Gemini model: {model_choice['gemini']} (NOT FOUND -> auto fallback applied if possible)")
            if sample:
                verified_lines.append(f"  e.g. available: {', '.join(sample[:10])}")
        else:
            model_status["gemini"] = "verify_failed"
            verified_lines.append(f"- Gemini model: {model_choice['gemini']} (verify failed)")

    # Create Gemini session after verify/normalize
    if "gemini" in enabled:
        try:
            sessions["gemini_chat"] = clients["gemini_client"].chats.create(model=model_choice["gemini"])
            seed_gemini_memory(sessions["gemini_chat"], build_memory_block(memory))
        except Exception as e:
            print(f"❌ Failed to init Gemini chat session: {e}")
            enabled.pop("gemini", None)

    # Header with model info
    def format_started_list(enabled: Dict[str, bool],
                        model_choice: Dict[str, str],
                        model_status: Dict[str, str]) -> str:
        parts = []
        for k in enabled.keys():
            mid = model_choice.get(k)
            status = model_status.get(k, "unknown")
            if mid:
                parts.append(f"{k.upper()} model: {mid} ({status})")
            else:
                parts.append(f"{k.upper()} ({status})")
        return ", ".join(parts)

    started_list = format_started_list(enabled, model_choice, model_status)
    print(f"\n--- Chat Started ({started_list}) ---")
    print(f"(Long-term memory: {os.path.basename(MEMORY_PATH)})")
    print(f"(History: {os.path.basename(HISTORY_PATH)})")
    print(f"(Stats: {os.path.basename(STATS_PATH)})")
    print(f"(Memory compression: every {COMPRESS_EVERY} turns, keep last {WINDOW_TURNS} turns)")
    print("Multiline input: paste freely, then type /send on a new line to send; /exit to quit.\n")

    if verified_lines:
        print("Model check:")
        for line in verified_lines:
            print(line)
        print()

    while True:
        user_input = read_user_message()
        if user_input is None:
            break
        if not user_input:
            continue

        stats["turns"] = int(stats.get("turns", 0)) + 1

        # Update profile heuristics
        new_prefs = extract_preferences(user_input)
        if new_prefs:
            memory.setdefault("profile", {}).update(new_prefs)

        # Routing per prompt
        route = per_prompt_routing(enabled)
        if not route:
            print("No targets selected for this prompt.")
            save_json(STATS_PATH, stats)
            continue

        # Compression + windowing
        memory, compressed = maybe_compress_histories(enabled, clients, histories, memory, stats)
        if compressed and "gemini" in enabled and "gemini_chat" in sessions:
            seed_gemini_memory(sessions["gemini_chat"], build_memory_block(memory))

        for k in list(histories.keys()):
            histories[k] = window_history(histories.get(k, []), WINDOW_TURNS)

        system_memory = build_memory_block(memory)
        assistant_texts_this_turn: List[str] = []

        # Gemini
        if route.get("gemini") and "gemini" in enabled and "gemini_chat" in sessions:
            try:
                reply = gemini_stream_chat(sessions["gemini_chat"], model_choice["gemini"], user_input)
                assistant_texts_this_turn.append(reply)
                g_hist = histories.get("gemini", [])
                g_hist.append({"role": "user", "content": user_input})
                g_hist.append({"role": "assistant", "content": reply})
                histories["gemini"] = window_history(g_hist, WINDOW_TURNS)                
            except Exception as e:
                print(f"⚠️ Gemini Error: {e}")

        # OpenAI-family
        model_configs = [
            ("openai", "ChatGPT", model_choice.get("openai", "gpt-5-mini")),
            ("deepseek", "DeepSeek", model_choice.get("deepseek", "deepseek-chat")),
            ("grok", "Grok", model_choice.get("grok", "grok-3")),
        ]

        for key, display_name, model_id in model_configs:
            if not route.get(key):
                continue
            if key not in enabled or key not in clients:
                continue

            try:
                history = histories.get(key, [])
                history = window_history(history, WINDOW_TURNS)

                reply = openai_like_stream_chat(
                    client=clients[key],
                    model_id=model_id,
                    system_memory=system_memory,
                    history=history,
                    user_input=user_input,
                    display_name=display_name,
                )

                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": reply})
                histories[key] = window_history(history, WINDOW_TURNS)

                assistant_texts_this_turn.append(reply)

            except (APIStatusError, PermissionDeniedError) as e:
                msg = getattr(e, "message", str(e))
                print(f"⚠️ [Account Issue] {display_name}: {msg}")
            except Exception as e:
                print(f"⚠️ [Error] {display_name}: {e}")

        # Update fallback summary
        memory["summary"] = update_summary_fallback(
            memory.get("summary", ""),
            user_input,
            assistant_texts_this_turn,
        )
        memory["updated_at"] = datetime.now(timezone.utc).isoformat()

        save_json(MEMORY_PATH, memory)
        save_json(HISTORY_PATH, histories)
        save_json(STATS_PATH, stats)

    save_json(MEMORY_PATH, memory)
    save_json(HISTORY_PATH, histories)
    save_json(STATS_PATH, stats)
    print("Bye!")


if __name__ == "__main__":
    start_multi_chat()
