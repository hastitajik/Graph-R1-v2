"""
Shared building blocks of the evidence pipeline: retrieval from the /search API, the passage matcher
(LLM check of passages against obligations, validated by the state) and the final answer prompt.
Used by the controller, the baseline and the diagnostics.
Nothing here decides WHAT to do next; that is the controller's job.
"""
import asyncio
import json
import re
import time
import urllib.error
import urllib.request

from evidence.obligations import extract_json
from evidence.provenance import clean_hyperedge


PASSAGE_CHARS = 700
MAP_BATCH = 10  # passages per matcher call
MAP_SYSTEM = """You check whether evidence passages support obligations.

For each obligation (a fact to establish) and each numbered passage, decide whether the \
passage EXPLICITLY states that fact. Use only the passage, never outside knowledge.
If it does, return the value of every ?variable in the obligation exactly as written in \
the passage, and copy a short quote (the exact words) that states the fact.
Skip passages that merely mention the entity without stating the fact.
The question the obligations come from is given for context. Several entities can share one name \
(two people, two places, two works): accept a passage only if it is about the kind of entity the \
question and the obligation talk about, and skip it if it is about a same-named entity of another kind.

Return ONLY a JSON object:
{"matches":[{"passage":0,"obligation":"o1","bindings":{"?D":"value"},"quote":"exact words"}]}
Use {"matches":[]} if nothing is supported."""


def make_query(text: str) -> str:
    """Instantiated obligation -> search query: drop the unknown ?variables."""
    return re.sub(r"\s*\?[A-Za-z]\w*", "", text).strip(" ,.")


def parse_results(raw):
    """Tolerant parser for the /search response -> [{"text", "coherence"}]."""
    out = []

    def walk(x):
        if isinstance(x, str):
            try:
                walk(json.loads(x))
            except Exception:
                pass
        elif isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            if "<knowledge>" in x:
                try:
                    c = float(x.get("<coherence>", 0) or 0)
                except (TypeError, ValueError):
                    c = 0.0
                out.append({"text": clean_hyperedge(str(x["<knowledge>"])), "coherence": c})
            else:
                for v in x.values():
                    walk(v)

    walk(raw)
    return out


def retrieve_sync(url, query, timeout=180, retries=3):
    """POST one query to /search. Network errors and bad JSON are retried with a growing pause."""
    body = json.dumps({"queries": [query]}).encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except (OSError, ValueError, urllib.error.URLError) as e:  # URLError/timeouts are OSError
            last = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise last


async def map_passages(client, model, state, new_keys, ready_oids, texts=None):
    """One LLM call: which passages support which ready obligations. Returns validated matches.

    texts: optional {oid: text} that replaces state.instantiate(oid) in the prompt (the controller
    passes state.instantiate(oid, keep_own=True) to look for other values of a fact it already holds).
    """
    items = [state.items[k] for k in new_keys]
    obs = "\n".join(f"{oid}: {(texts or {}).get(oid) or state.instantiate(oid)}" for oid in ready_oids)
    pas = "\n".join(f"[{i}] {it.text[:PASSAGE_CHARS]}" for i, it in enumerate(items))
    q = (getattr(state, "question", "") or "").strip()
    user = (f"Question: {q}\n\n" if q else "") + f"Obligations:\n{obs}\n\nPassages:\n{pas}"
    raw = None
    dbg = {"error": None, "raw_text": None, "proposed": 0}
    for attempt in range(3):
        try:
            resp = await client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": MAP_SYSTEM}, {"role": "user", "content": user}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            dbg["raw_text"] = (resp.choices[0].message.content or "")[:800]
            raw = extract_json(resp.choices[0].message.content)
            dbg["error"] = None
            break
        except Exception as e:
            dbg["error"] = f"{type(e).__name__}: {e}"[:300]
            raw = None
            if attempt < 2:
                await asyncio.sleep(3 * (attempt + 1))
    dbg["proposed"] = len((raw or {}).get("matches", []))
    good, rejected = [], []
    for m in (raw or {}).get("matches", []):
        try:
            item = items[int(m["passage"])]
            b = m.get("bindings") or {}
            # the model often writes the wrong obligation id: the variable decides who owns the match
            owners = {state.owner_of(v) for v in b} - {None}
            if len(owners) == 1:
                m["obligation"] = next(iter(owners))
            if m["obligation"] not in ready_oids:
                ok, why = False, f"{m['obligation']} was not requested"
            else:
                ok, why = state.validate_match(m["obligation"], item, b, m.get("quote", ""))
        except Exception as e:
            ok, why = False, f"bad match: {e}"
        (good if ok else rejected).append((m, why))
    return good, rejected, items, dbg


async def map_and_apply(client, model, state, keys, oids, texts=None):
    """Show the items `keys` to the matcher against obligations `oids` and apply the validated matches.

    Returns (matched, rejected, dbg) for the trace. A pair is marked as checked only when the
    LLM call worked, so a failed call is retried in a later round instead of being forgotten.
    """
    matched, rejected, dbgs = [], [], []
    for i in range(0, len(keys), MAP_BATCH):
        batch = keys[i:i + MAP_BATCH]
        good, rej, _, dbg = await map_passages(client, model, state, batch, oids, texts)
        for m, _ in good:
            state.apply_match(m["obligation"], batch[int(m["passage"])], m.get("bindings") or {})
        if not dbg["error"]:
            state.mark_checked(batch, oids)
        matched += [(m["obligation"], m.get("bindings")) for m, _ in good]
        rejected += [(m.get("obligation"), why) for m, why in rej]
        dbgs.append(dbg)
    dbg = {"error": next((d["error"] for d in dbgs if d["error"]), None),
           "raw_text": dbgs[0]["raw_text"] if dbgs else None,
           "proposed": sum(d["proposed"] for d in dbgs)}
    return matched, rejected, dbg


ANSWER_SYSTEM = """Answer the question using ONLY the established facts below.
Compare values when the question asks for it (earlier/later, older/younger, same country).
Give a SHORT answer: a name, date, place, or yes/no. When the question asks to choose between options it names, \
answer with the option exactly as written in the question. Copy a value as it is written in the facts. \
For a place give only the place name, without the date or the long description that may follow it. If a fact is marked NOT FOUND, \
make your best guess from the remaining facts.
Return ONLY JSON: {"answer": "..."}"""


async def answer_question(client, model, state, question):
    lines = []
    for oid in state.order:
        text = state.instantiate(oid)
        if state.is_retrieve(oid) and state.covered(oid):
            best = state.items[state.live_support(oid)[0]]  # live_support is sorted by coherence
            lines.append(f"- {text}\n  evidence: {best.text[:300]}")
        elif state.is_retrieve(oid):
            lines.append(f"- {text}  (NOT FOUND)")
        else:
            lines.append(f"- (to derive) {text}")
    user = f"Question: {question}\n\nFacts:\n" + "\n".join(lines)
    err = None
    for attempt in range(3):
        try:
            resp = await client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            raw = resp.choices[0].message.content or ""
            return str(extract_json(raw).get("answer", "")).strip(), None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
            if attempt < 2:
                await asyncio.sleep(3 * (attempt + 1))
    return "", err

