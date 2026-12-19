"""Graph-R1 style agent baseline on the SAME questions, search API and metric as the controller.

The loop is the one of Graph-R1 inference (<think> ... <query> ... </query> -> <knowledge> ... -> <answer>),
run with the same frozen LLM through the OpenAI-compatible chat endpoint. No RL-trained policy.

With --no-search the same questions are answered from the model's own knowledge, with no retrieval at all
(the NaiveGeneration system of the Graph-R1 paper). It needs no search API and its trace is marked
"mode": "closed_book"; evidence.compare uses it to show how much of a retrieval system's accuracy the model
already had without evidence.

Run (project root):
  python3 -m evidence.baseline --obligations obligations_bonsai30.jsonl --n 30 \
      --search-url http://<ip>:8001/search --api-base http://<llm>/v1 --model <name> --out trace_base.jsonl
"""
import argparse
import asyncio
import json
import re

from openai import AsyncOpenAI

from evidence.common import LLM_BASE_URL, LLM_MODEL, SEARCH_URL
from evidence.metrics import em_f1
from evidence.provenance import norm
from evidence.matcher import parse_results, retrieve_sync

INSTR = """Answer the given question. You can query from knowledge base provided to you to answer the question. You can query knowledge as many times as you want.
You must first conduct reasoning inside <think>...</think>. If you need to query knowledge, you can set a query statement between <query>...</query> to query from knowledge base after <think>...</think>.
When you have the final answer, you can output the answer inside <answer>...</answer>.

Output format for tool call:
<think>
...
</think>
<query>
...
</query>

Output format for answer:
<think>
...
</think>
<answer>
...
</answer>
"""
CLOSED_INSTR = """Answer the given question from your own knowledge. No knowledge base is available and you cannot search.
You must first conduct reasoning inside <think>...</think>, then output the final answer inside <answer>...</answer>.

Output format:
<think>
...
</think>
<answer>
...
</answer>
"""
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*(?:</answer>|$)", re.DOTALL)
SHORT = "\nKeep the text inside <answer> as short as possible (an entity, date, yes/no, or a few words), not a full sentence."


async def gen(client, args, msgs, stop):
    """One chat call, retried with a growing pause: a short outage must not end the question with no answer."""
    for attempt in range(3):
        try:
            r = await client.chat.completions.create(
                model=args.model, messages=msgs, temperature=0, max_tokens=1024, stop=stop,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            return r.choices[0].message.content or ""
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(3 * (attempt + 1))


async def run_closed_book(client, args, rec):
    """One call, no retrieval. The trace has no "grounded" field: there is no retrieved text to check against."""
    msgs = [{"role": "user", "content": CLOSED_INSTR + "Question: " + rec["question"] + (SHORT if args.short else "")}]
    answer, err, trail = "", None, []
    try:
        out = await gen(client, args, msgs, None)
        trail.append(out)
        m = ANSWER_RE.search(out)
        answer = (m.group(1) if m else out).strip()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:200]
    gold = rec.get("gold") or []
    em, f1 = em_f1(answer, gold)
    return {"question": rec["question"], "gold": gold, "answer": answer, "em": em, "f1": f1, "mode": "closed_book",
            "searches": 0, "turns": 1, "error": err, "search_errors": 0, "trail": trail}


async def run_one(client, args, rec):
    if getattr(args, "no_search", False):
        return await run_closed_book(client, args, rec)
    msgs = [{"role": "user", "content": INSTR + "Question: " + rec["question"] + (SHORT if args.short else "")}]
    searches, turns, answer, err, trail, seen, search_errors = 0, 0, "", None, [], [], 0
    try:
        for _ in range(args.max_turns):
            turns += 1
            out = await gen(client, args, msgs, ["</query>"])
            trail.append(out)
            m = re.search(r"<answer>\s*(.*?)\s*(?:</answer>|$)", out, re.DOTALL)
            if m:
                answer = m.group(1).strip()
                break
            if "<query>" not in out:
                break
            q = out.split("<query>")[-1].strip()
            try:
                res = await asyncio.to_thread(retrieve_sync, args.search_url, q)
                info = "\n".join(x["text"] for x in parse_results(res))
            except Exception as e:
                info = f"[search error: {e}]"
                search_errors += 1
            searches += 1
            seen.append(info)
            msgs += [{"role": "assistant", "content": out + "</query>"},
                     {"role": "user", "content": f"<information>\n{info[:args.info_chars]}\n</information>"}]
        if not answer:  # forced final answer after the turn budget
            msgs.append({"role": "user", "content": "You must give your final answer now, inside <answer>...</answer>."})
            out = await gen(client, args, msgs, None)
            trail.append(out)
            m = re.search(r"<answer>\s*(.*?)\s*(?:</answer>|$)", out, re.DOTALL)
            answer = (m.group(1) if m else out).strip()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:200]
    gold = rec.get("gold") or []
    em, f1 = em_f1(answer, gold)
    a = norm(answer)
    # heuristic: the answer string occurs in what was retrieved (yes/no answers cannot be checked this way)
    grounded = bool(a) and a in norm(" ".join(seen))
    return {"question": rec["question"], "gold": gold, "answer": answer, "em": em, "f1": f1, "grounded": grounded,
            "searches": searches, "turns": turns, "error": err, "search_errors": search_errors, "trail": trail}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obligations", required=True, help="same jsonl as the controller: fixes the question set")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--info-chars", type=int, default=6000)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--short", action="store_true", help="ask for a short answer (fairer EM)")
    ap.add_argument("--no-search", action="store_true",
                    help="closed-book reference: answer from the model's own knowledge, with no retrieval")
    ap.add_argument("--search-url", default=SEARCH_URL)
    ap.add_argument("--api-base", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--out", default="trace_base.jsonl")
    args = ap.parse_args()
    if not args.search_url and not args.no_search:
        ap.error("--search-url (or EVIDENCE_SEARCH_URL) is required")
    recs = [json.loads(l) for l in open(args.obligations, encoding="utf-8")]
    recs = [r for r in recs if r["ok"]][args.start: args.start + args.n]
    client = AsyncOpenAI(base_url=args.api_base, api_key="dummy")
    sem = asyncio.Semaphore(args.concurrency)

    async def one(i, rec):
        async with sem:
            return i, await run_one(client, args, rec)

    res = {}
    with open(args.out, "w", encoding="utf-8") as f:
        for fut in asyncio.as_completed([asyncio.create_task(one(i, r)) for i, r in enumerate(recs)]):
            i, r = await fut
            res[i] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}] EM={r['em']:.0f} s={r['searches']} turns={r['turns']} ans={r['answer']!r} "
                  f"gold={r['gold'][:2]} | {r['question'][:60]}" + (f" !! {r['error']}" if r["error"] else ""))
    rs = [res[i] for i in sorted(res)]
    n = len(rs)
    print(f"\n==== {'CLOSED-BOOK' if args.no_search else 'BASELINE'} {n} questions | model={args.model}")
    print(f"EM={sum(r['em'] for r in rs)/n:.3f} F1={sum(r['f1'] for r in rs)/n:.3f} | "
          f"avg searches={sum(r['searches'] for r in rs)/n:.1f} avg turns={sum(r['turns'] for r in rs)/n:.1f}")
    if not args.no_search:
        g = [r for r in rs if r["grounded"]]
        u = [r for r in rs if not r["grounded"]]
        print(f"answer string found in retrieved text: {len(g)}/{n} EM={sum(r['em'] for r in g)/max(len(g),1):.3f} | "
              f"not found (yes/no, derived or from the model's own memory): {len(u)} EM={sum(r['em'] for r in u)/max(len(u),1):.3f}")
    print(f"no answer: {sum(1 for r in rs if not r['answer'])} | errors: {sum(1 for r in rs if r['error'])}")
    failed = sum(1 for r in rs if r["error"]) + sum(r.get("search_errors", 0) for r in rs)
    if failed:   # same marker as the controller: the pipeline discards a run with failed calls
        print(f"!! {failed} LLM/search call(s) failed - these results are NOT valid")


if __name__ == "__main__":
    asyncio.run(main())
