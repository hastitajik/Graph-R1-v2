"""
Decision-Time Controller (training-free): decides WHICH evidence to buy next, and WHEN the
certificate of audit.py is good enough to answer. The LLM and the retrieval API stay frozen.

Loop (one question):
    sweep    show held-but-unchecked passages to the matcher (obligations that just became ready)
    audit    certificate + state vector (audit.py)
    monitor  reasoning-pathology checks (below)
    propose  every applicable action, each with a gain, a cost and a success probability
    choose   the action with the best Value of Next Evidence, VNE = p * gain - cost
    stop     no action with VNE > 0  ->  Answer, released only if the certificate is complete
             (otherwise no answer is requested; --answer-uncertified overrides this)

Actions
    FillGap   obligation uncovered and ready      search its fact (plain query; then compact form,
                                                  entity-only form, one blind LLM paraphrase, then up to
                                                  two INFORMED LLM queries that read the passages retrieved
                                                  so far)
    Bridge    obligation blocked because the      search the chain as ONE query ("mother of the
              upstream hop cannot be found        director of X") and the whole question
    Diversify covered with < 2 independent        search for a SECOND article stating the fact
              known sources (or a tied conflict)
    Challenge conflict, or confirmation bias      search for passages that contradict the chosen value
    Verify    critical cut (kappa = 1)            re-check the sole passage with a stricter prompt;
                                                  no search; removes the support if it does not hold
    Answer    certificate complete, VNE <= 0      (also the fall-back when nothing is worth buying)

VNE
    gain   = Risk(s) - Risk(s') if the action succeeds (Episode.risk_gain), no hand-set weight per action kind.
             The unit is one missing condition of the certificate (an uncovered obligation, an unresolved
             conflict, an unaudited critical cut, a confirmation-bias flag). Robustness (R) and provenance
             diversity (D) are shared over all n required obligations, so improving them is worth at most 1/n of
             a unit: the certificate always comes first.
    cost   = c_search * #queries + c_llm * #LLM-query calls
    p      = (successes + prior_succ) / (attempts + prior_att), per action kind; by default per question
             (reproducible). With --learn-p the counts are carried over the questions of the run, so an optional
             action that never pays (Diversify on a corpus with one article per fact) is dropped. FillGap and Verify
             never fall below the prior: a certificate needs them. A Diversify that resolves a tied conflict
             keeps its own counts. A step succeeds when the audit vector (C, R, D, -X) Pareto-improves.
    The only numbers left are the cost of a query and of an LLM call (the lambda * Cost of the task) and the
    prior of p. The Pareto test on (C, R, D, -X) decides whether a step made progress.

Evidence Support Graph
    G_E is one persistent object per question (audit.EvidenceGraph), updated after every step. A step reports its
    Delta G_E (nodes / edges added and removed) in the trace and the final record carries the size of G_E.

Policy (--policy)
    vne        the default: the legal action with the best VNE is chosen, as above
    navigator  a frozen LLM chooses among the same legal actions and may write their queries (evidence.navigator).
               It can end a question only when the certificate is complete, and an invalid reply falls back to the
               VNE choice. Guards and audit are unchanged: the model proposes, it never accepts evidence or certifies.

Reasoning-pathology monitor (flags go to the trace; the first four also act)
    retrieval_loop       `stall_limit` consecutive search steps that leave G_E unchanged (Delta G_E = 0) and
                         bring no Pareto gain -> stop searching
    over_retrieval       an obligation's last `novelty_limit` searches returned nothing new
                         -> no more searches for it
    confirmation_bias    every covered obligation rests on one known article (D = 0) and nothing was
                         challenged -> Challenge becomes allowed for the weakest obligation
    ungrounded_leap      a reasoning edge that no passage of G_E supports: a covered obligation whose upstream hop
                         has no evidence, or a support edge that Verify found unsupported by its own passage
                         -> the edge is removed from G_E and the gap is reopened
    premature_confidence the model's answer stays the same for two rounds in a row while some required obligation
                         has kappa = 0. Without a certificate no answer is released, so this is measured only with
                         --probe-uncertified (one extra LLM call per such round); the probe answer is never released
    ungrounded_answer    the answer of a retrieve-type question appears in none of the evidence

Run (from the project root):
  python3 -m evidence.controller --obligations obligations_dev30.jsonl --n 5 --search-url ... --out trace_ctrl.jsonl
"""
import argparse
import asyncio
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace

from openai import AsyncOpenAI

from evidence import navigator
from evidence.audit import EvidenceGraph, audit, pareto_improves, required_retrieve, risk
from evidence.common import LLM_BASE_URL, LLM_MODEL, SEARCH_URL, VAR
from evidence.derive import derive_answer, question_options
from evidence.lexicon import STOP_WORDS
from evidence.metrics import em_f1
from evidence.obligations import extract_json
from evidence.provenance import ProvenanceIndex, norm
from evidence.matcher import (MAP_BATCH, PASSAGE_CHARS, answer_question, make_query, map_and_apply,
                              parse_results, retrieve_sync)
from evidence.state import MIN_QUOTE, UNKNOWN, EvidenceState, same_entity

SEARCH_KINDS = ("FillGap", "Bridge", "Diversify", "Challenge")
KINDS = SEARCH_KINDS + ("Verify",)
ESSENTIAL = ("FillGap", "Verify")   # their success rate is never allowed to fall below the prior


@dataclass
class Weights:
    c_search: float = 0.05    # one retrieval query
    c_llm: float = 0.02       # one LLM call that writes queries
    prior_succ: float = 1.0   # pseudo-counts of the success probability: p0 = 1/4
    prior_att: float = 4.0
    stall_limit: int = 3
    novelty_limit: int = 2
    max_queries: int = 2      # queries per search action
    risk_mode: str = "pareto"  # "pareto": a step must not worsen any component; "scalar": Risk(s) must drop
    lam_x: float = 0.5         # weight of unresolved conflicts in the scalar risk
    lam_r: float = 0.5         # weight of (1 - robustness) in the scalar risk
    alpha: float = 0.5         # step reward r = dC + alpha dR + beta dD - gamma dX - lam_cost * cost
    beta: float = 0.5
    gamma: float = 0.5
    lam_cost: float = 1.0
    learn_p: bool = False     # carry the success counts of each action kind over to the next questions
    disabled: tuple = ()      # action kinds switched off (ablations)
    seen: dict = field(default_factory=lambda: {})  # kind -> [successes, attempts] over all questions


# ------------------------------------------------------------------ query builders
def compact_query(text: str) -> str:
    """Keywords only: 'The director of Lapland Calendar is' -> 'director Lapland Calendar'."""
    toks = [t for t in text.split() if t.lower().strip(",.?") not in STOP_WORDS]
    return " ".join(toks).strip(" ,.")


def _unique(qs, tried):
    out, seen = [], set(tried)
    for q in qs:
        q = (q or "").strip()
        if q and norm(q) not in seen:
            seen.add(norm(q))
            out.append(q)
    return out


def fillgap_queries(state, oid):
    base = make_query(state.instantiate(oid))
    deps = [state.value(v) for v in sorted(state.dep_vars(oid)) if state.value(v)]
    return _unique([base, compact_query(base), " ".join(deps)], state.tried(oid))


def bridge_queries(state, oid, question):
    qs = []
    deps = state.obs[oid]["depends_on"]
    dv = sorted(state.dep_vars(oid))
    if len(deps) == 1 and len(dv) == 1 and state.is_retrieve(deps[0]):
        phrase = re.sub(r"^the\s+", "", make_query(state.instantiate(deps[0])), flags=re.I)
        phrase = re.sub(r"\s+(is|was|were|are)$", "", phrase)
        composed = re.sub(re.escape(dv[0]) + r"(?!\w)", "the " + phrase, state.obs[oid]["text"])
        qs.append(make_query(composed))
    qs.append(question)
    return _unique(qs, state.tried(oid))


def anchors(text):
    """Entity names written in an obligation template ('The director of Blue River is ?D' -> 'Blue River')."""
    words = [w.strip(",.?'\"") for w in VAR.sub(" ", text).split()]
    return " ".join(w for i, w in enumerate(words) if w[:1].isupper() and (i > 0 or w.lower() not in STOP_WORDS))


def diversify_queries(state, oid):
    """A second source of a fact is usually ANOTHER article that mentions it: the article of the value ('Ann Lee')
    restates 'Ann Lee directed Blue River'. The first query is therefore the entity pair (the value plus the
    entities of the fact), not the sentence, which finds the article that is already held."""
    inst = state.instantiate(oid)
    own = [state.value(v) for v in state.own_vars(oid) if state.value(v)]
    subj = [state.value(v) for v in sorted(state.dep_vars(oid)) if state.value(v)] or [anchors(state.obs[oid]["text"])]
    pair = " ".join(own + [s for s in subj if s])
    return _unique([pair, inst, compact_query(inst)], state.tried(oid))


def challenge_queries(state, oid):
    vals = [state.value(v) for v in state.own_vars(oid) if state.value(v)]
    return _unique(vals[:2], state.tried(oid))


# ------------------------------------------------------------------ LLM helpers
REFORM_SYSTEM = {
    "paraphrase": "Write 2 different short search queries that would retrieve a passage stating the "
                  "fact below, with different wording (synonyms, other relation names). Keep entity "
                  'names exactly as written. Return ONLY JSON: {"queries": ["...", "..."]}',
    "counter": "Write 2 short search queries that would retrieve passages that CONTRADICT the fact "
               "below or give a DIFFERENT value for it (other candidates, other sources). Keep entity "
               'names exactly as written. Return ONLY JSON: {"queries": ["...", "..."]}',
}

REFORM_SYSTEM["informed"] = (
    "Write 2 new search queries for a retrieval system. The earlier queries did not find a passage that "
    "states the missing fact. Read the passages retrieved so far (titles and openings): they may name the "
    "right entity under another title, or show what the corpus calls the relation. Write queries that use "
    "the exact names and words you see there. Do not repeat an earlier query. Keep entity names exactly as "
    'written. Return ONLY JSON: {"queries": ["...", "..."]}')

VERIFY_SYSTEM = """You verify ONE fact against ONE passage. Use only the passage, never outside knowledge.
Answer supported=true only if the passage EXPLICITLY states the fact; mentioning the entities, or a \
fact that is merely implied, is not enough. If true, copy the exact words that state it.
Return ONLY JSON: {"supported": true, "quote": "exact words"} or {"supported": false}"""


async def llm_json(client, model, system, user):
    err = None
    for attempt in range(3):
        try:
            resp = await client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            return extract_json(resp.choices[0].message.content or ""), None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
            if attempt < 2:
                await asyncio.sleep(3 * (attempt + 1))
    return None, err


def grounded(queries, *sources):
    """Keep only queries whose capitalised words and numbers all occur in the given texts (the fact, the question,
    the passages seen). A query word that comes from nowhere is the model's own memory (a guessed name) or a
    garbled token ('bornasMirzaAbu...'): searching with it can only find the wrong entity."""
    text = " ".join(str(s) for s in sources).lower()
    keep = []
    for q in queries:
        words = [w.strip(".,?!:;'\"()") for w in str(q).split()]
        glued = lambda w: len(w) > 20 or any(c.isupper() for c in w[1:]) and any(c.islower() for c in w[1:])  # noqa: E731
        if all(w.lower() in text for w in words if w[:1].isupper() or w[:1].isdigit() or glued(w)):
            keep.append(q)
    return keep


async def llm_queries(client, model, fact, mode):
    obj, err = await llm_json(client, model, REFORM_SYSTEM[mode], f"Fact: {fact}")
    qs = (obj or {}).get("queries") if isinstance(obj, dict) else None
    qs = [str(q) for q in qs if isinstance(q, str)][:2] if isinstance(qs, list) else []
    return grounded(qs, fact)


def context_snippets(state, n=6, chars=160):
    """Titles and openings of the best passages retrieved so far (what an informed query may build on)."""
    best = sorted(state.items.values(), key=lambda it: -it.coherence)[:n]
    return [f"[{' | '.join(it.titles) or '?'}] {it.text[:chars]}" for it in best]


async def informed_queries(client, model, question, fact, tried, snippets):
    user = (f"Question: {question}\nMissing fact: {fact}\nEarlier queries: {json.dumps(list(tried))}\n\n"
            "Retrieved so far:\n" + "\n".join(snippets))
    obj, err = await llm_json(client, model, REFORM_SYSTEM["informed"], user)
    qs = (obj or {}).get("queries") if isinstance(obj, dict) else None
    qs = [str(q) for q in qs if isinstance(q, str)][:2] if isinstance(qs, list) else []
    return grounded(qs, question, fact, " ".join(snippets))


# ------------------------------------------------------------------ the controller
@dataclass
class Action:
    kind: str
    oid: str
    det: list                 # deterministic queries (already filtered against what was tried)
    llm_mode: str = None      # "paraphrase" | "counter": ask the LLM for more queries when executed
    gain: float = 0.0
    why: str = ""
    p: float = 0.0
    cost: float = 0.0
    vne: float = 0.0
    n_search: int = 0
    limit: int = 0            # max queries this action may send (0 = Weights.max_queries)

    @property
    def stat(self):
        """Statistics key: a Diversify that resolves a tied conflict is a different bet from one that looks for a
        second source of an unchallenged fact, so each learns its own success rate."""
        return "Diversify/conflict" if self.kind == "Diversify" and self.why == "tied conflict" else self.kind


class Episode:
    def __init__(self, state, question, client, args, W: Weights):
        self.state, self.question, self.client, self.args, self.W = state, question, client, args, W
        self.stats = {k: [0, 0] for k in KINDS}     # kind -> [successes, attempts]
        self.banned, self.dead, self.llm_used = set(), set(), set()
        self.zero_novelty = Counter()
        self.search_errors = Counter()
        self.challenged = False
        self.stall = 0
        self.n_search = self.n_llm = 0
        self.steps = []
        self.flags_seen = Counter()
        self.use_navigator = getattr(args, "policy", "vne") == "navigator"
        self.nav = Counter()                        # navigator outcomes: chosen / fallback / end
        self.GE = EvidenceGraph()     # persistent G_E, updated after every step
        self.leaps = set()            # support edges that Verify found unsupported by their own passage
        self.answers = []             # probe answers of the rounds in which some obligation had kappa = 0

    def certify(self):
        """Bring G_E up to date and audit it. Returns (certificate, Delta G_E)."""
        delta = self.GE.update(self.state)
        return audit(self.state, self.GE.G), delta

    def better(self, before, after, kind):
        """Did the step help? A search that DISCOVERS a conflicting value (Diversify / Challenge) also counts:
        it makes the state look worse on paper (X grows) but it is exactly the evidence the audit needs."""
        if self.W.risk_mode == "scalar":
            ok = risk(before, self.W.lam_x, self.W.lam_r) - risk(after, self.W.lam_x, self.W.lam_r) > 1e-9
        else:
            ok = pareto_improves(before, after)
        return ok or (kind in ("Diversify", "Challenge") and after[3] < before[3])

    # ---- probabilities, costs
    def p(self, kind):
        # with learn_p the run-wide counter W.seen already contains the attempts of THIS question
        # (execute() updates both), so it replaces the per-question counter instead of being added to it
        s, a = self.W.seen.get(kind, (0, 0)) if self.W.learn_p else self.stats.get(kind, (0, 0))
        p = (s + self.W.prior_succ) / (a + self.W.prior_att)
        if kind in ESSENTIAL:   # a certificate needs them: bad luck on earlier questions must not switch them off
            p = max(p, self.W.prior_succ / self.W.prior_att)
        return p

    def risk_gain(self, kind, oid, cert, own_conflict=False):
        """Risk(s) - Risk(s') if the action succeeds, in units of one missing certificate condition.
        FillGap and Bridge cover an obligation, Verify audits a critical cut, resolving a conflict removes X,
        and a confirmation-bias Challenge removes the monitor flag: one unit each. A Diversify of an unchallenged
        single source only improves robustness (R) and provenance diversity (D); those are shares over the n
        required obligations, so together they are worth at most 1/n of a unit."""
        if kind != "Diversify" or own_conflict:
            return 1.0
        n = max(len(required_retrieve(self.state)), 1)
        r_part = 1.0 if oid in cert.unaudited else 0.0     # a robust obligation gains no R
        d_part = 1.0 if self.state.kappa_known(oid) < 2 else 0.0
        return (r_part + d_part) / (2.0 * n)

    def price(self, a: Action):
        a.n_search = 0 if a.kind == "Verify" else min(a.limit or self.W.max_queries,
                                                      len(a.det) + (2 if a.llm_mode else 0))
        a.cost = self.W.c_search * a.n_search + self.W.c_llm * (1 if a.llm_mode or a.kind == "Verify" else 0)
        a.p = self.p(a.stat)
        a.vne = a.p * a.gain - a.cost
        return a

    # ---- LLM matcher wrapper (counts calls)
    async def match(self, keys, oids, texts=None):
        self.n_llm += math.ceil(len(keys) / MAP_BATCH) if keys else 0
        return await map_and_apply(self.client, self.args.model, self.state, keys, oids, texts)

    async def sweep(self):
        S = self.state
        for oid in required_retrieve(S):
            if S.ready(oid) and not S.covered(oid):
                pend = S.unchecked(oid)
                if pend:
                    await self.match(pend, [oid])

    # ---- monitor
    def monitor(self, cert):
        S = self.state
        flags = {"retrieval_loop": self.stall >= self.W.stall_limit,
                 "over_retrieval": sorted(self.dead), "confirmation_bias": [], "ungrounded_leap": []}
        covered = [o for o in required_retrieve(S) if o not in cert.uncovered]
        # a reasoning edge d -> o that no passage supports: o holds evidence although an upstream hop has none
        leaps = {o for o in covered for d in S.obs[o]["depends_on"] if S.is_retrieve(d) and d in cert.uncovered}
        flags["ungrounded_leap"] = sorted(leaps | self.leaps)
        if covered and not cert.uncovered and cert.d_prov == 0 and not self.challenged:
            weakest = min(covered, key=lambda o: min(S.items[k].coherence for k in S.live_support(o)))
            flags["confirmation_bias"] = [weakest]
        for k in ("retrieval_loop", "over_retrieval", "confirmation_bias", "ungrounded_leap"):
            if flags[k]:
                self.flags_seen[k] = 1   # a question is flagged once, however many steps it stays true
        return flags

    async def probe_round(self, cert, flags):
        """Premature confidence (spec): the answer stays the same for several rounds although some required
        obligation still has kappa = 0. Measured only with --probe-uncertified (one extra LLM call per such round);
        the probe answer is never released."""
        if not getattr(self.args, "probe_uncertified", False) or not cert.uncovered:
            return
        ans, _ = await answer_question(self.client, self.args.model, self.state, self.question)
        self.n_llm += 1
        self.answers.append(norm(ans))
        if len(self.answers) >= 2 and self.answers[-1] == self.answers[-2] and self.answers[-1] not in ("", "notfound"):
            flags["premature_confidence"] = True
            self.flags_seen["premature_confidence"] = 1

    def fillgap_mode(self, oid):
        """Next LLM help for an obligation whose plain queries are used up: one blind paraphrase, then up to
        two INFORMED rounds that read what was retrieved so far (only if something was retrieved)."""
        if ("FillGap", oid, "paraphrase") not in self.llm_used:
            return "paraphrase"
        if self.state.items and sum(("FillGap", oid, f"informed{i}") in self.llm_used for i in (1, 2)) < 2:
            return "informed"
        return None

    # ---- proposal
    def _stuck(self, oid, seen=None):
        """True if nothing more can be searched for this obligation (so its dependents need a Bridge)."""
        S, seen = self.state, (seen or set())
        if oid in seen:
            return True
        seen.add(oid)
        if oid in self.dead or ("FillGap", oid) in self.banned:
            return True
        if S.ready(oid):
            return not fillgap_queries(S, oid) and self.fillgap_mode(oid) is None
        ups = [d for d in S.obs[oid]["depends_on"] if S.is_retrieve(d) and not S.covered(d)]
        return all(self._stuck(d, seen) for d in ups)

    def propose(self, cert, flags):
        S, W = self.state, self.W

        acts = []
        conflicted = set(cert.unresolved)
        for oid in required_retrieve(S):
            if oid in cert.uncovered:
                gain = self.risk_gain("FillGap", oid, cert)
                if S.ready(oid):
                    if ("FillGap", oid) not in self.banned and oid not in self.dead:
                        det = fillgap_queries(S, oid)
                        mode = self.fillgap_mode(oid) if not det else None
                        if det or mode:
                            acts.append(Action("FillGap", oid, det, mode, gain, "uncovered"))
                else:
                    ups = [d for d in S.obs[oid]["depends_on"] if S.is_retrieve(d) and not S.covered(d)]
                    if ups and all(self._stuck(d) for d in ups) and ("Bridge", oid) not in self.banned \
                            and oid not in self.dead:
                        det = bridge_queries(S, oid, self.question)
                        if det:
                            acts.append(Action("Bridge", oid, det, None, gain, "upstream hop not found"))
                continue

            own_conflict = bool(set(S.own_vars(oid)) & conflicted)
            if oid in cert.unaudited and ("Verify", oid) not in self.banned:
                acts.append(Action("Verify", oid, [], None, self.risk_gain("Verify", oid, cert), "single point of failure"))
            if oid in self.dead:
                continue
            if (S.kappa_known(oid) < 2 or own_conflict) and ("Diversify", oid) not in self.banned:
                det = diversify_queries(S, oid)
                mode = "paraphrase" if (not det and ("Diversify", oid, "paraphrase") not in self.llm_used) else None
                if det or mode:
                    # one query: the full sentence with the value in it. A second source needs no more,
                    # and at two queries the cost would exceed p * gain for the default weights.
                    acts.append(Action("Diversify", oid, det, mode, self.risk_gain("Diversify", oid, cert, own_conflict),
                                       "tied conflict" if own_conflict else "single source", limit=1))
            # a confirmation-bias challenge looks for evidence against a candidate answer: it waits until nothing is
            # uncovered and the obligation is audited, so it never takes the place of a gap or a Verify
            ready = not cert.uncovered and oid not in cert.unaudited
            if (own_conflict or (oid in flags["confirmation_bias"] and ready)) and ("Challenge", oid) not in self.banned:
                det = challenge_queries(S, oid)
                mode = "counter" if ("Challenge", oid, "counter") not in self.llm_used else None
                if det or mode:
                    # one counter query, like Diversify: at two queries the cost exceeds p * gain, never chosen
                    acts.append(Action("Challenge", oid, det, mode, self.risk_gain("Challenge", oid, cert, own_conflict),
                                       "conflict" if own_conflict else "confirmation bias", limit=1))
        return [self.price(a) for a in acts if a.kind not in self.W.disabled]

    # ---- execution
    async def verify(self, oid):
        S = self.state
        live = S.live_support(oid)
        if not live:
            self.banned.add(("Verify", oid))
            return "skipped"
        # a critical cut has ONE unit but may hold several passages of it: checking the best one
        # is enough to audit the cut (is_verified() accepts any verified live passage)
        key = live[0]
        self.n_llm += 1
        obj, err = await llm_json(self.client, self.args.model, VERIFY_SYSTEM,
                                  f"Fact: {S.instantiate(oid)}\n\nPassage: {S.items[key].text[:PASSAGE_CHARS]}")
        if err or not isinstance(obj, dict):
            self.banned.add(("Verify", oid))
            return "error"
        quote = norm(str(obj.get("quote", "")))
        if obj.get("supported") is True and len(quote) >= MIN_QUOTE and quote in norm(S.items[key].text):
            S.verified[(oid, key)] = True
            return "supported"
        S.remove_support(oid, key)    # the edge is not in G_E any more: the gap is open again
        self.leaps.add(oid)
        self.reject_note = {"fact": S.instantiate(oid), "passage": S.items[key].text[:200]}
        return "rejected"

    async def execute(self, a: Action, step: int, cert):
        S, W = self.state, self.W
        rec = {"step": step, "action": a.kind, "oid": a.oid, "why": a.why, "gain": round(a.gain, 3),
               "p": round(a.p, 3), "cost": round(a.cost, 3), "vne": round(a.vne, 3), "queries": [], "new": 0}
        before = cert.vector
        new_keys = []
        if a.kind == "Verify":
            self.reject_note = None
            rec["verify"] = await self.verify(a.oid)
            if self.reject_note:
                rec["verify_rejected"] = self.reject_note
        else:
            qs = list(a.det)
            if a.llm_mode:
                mode = a.llm_mode
                if mode == "informed":
                    mode = "informed1" if (a.kind, a.oid, "informed1") not in self.llm_used else "informed2"
                self.llm_used.add((a.kind, a.oid, mode))
                self.n_llm += 1
                if a.llm_mode == "informed":
                    extra = await informed_queries(self.client, self.args.model, self.question, S.instantiate(a.oid),
                                                   S.tried(a.oid), context_snippets(S))
                else:
                    extra = await llm_queries(self.client, self.args.model, S.instantiate(a.oid), a.llm_mode)
                rec["llm_queries"] = extra
                qs = _unique(qs + extra, S.tried(a.oid))
            qs = qs[:a.limit or W.max_queries]
            if a.kind == "Challenge":
                self.challenged = True
            if not qs:
                self.banned.add((a.kind, a.oid))
                rec["note"] = "no query left"
            for q in qs:
                try:
                    res = parse_results(await asyncio.to_thread(retrieve_sync, self.args.search_url, q))
                except Exception as e:
                    # a failed search says nothing about the query: it is NOT marked as tried, and it does not
                    # count as a stalled step; after repeated failures the obligation is given up
                    rec.setdefault("errors", []).append(f"{type(e).__name__}: {e}"[:150])
                    self.search_errors[a.oid] += 1
                    if self.search_errors[a.oid] >= 3:
                        self.dead.add(a.oid)
                    continue
                self.n_search += 1
                S.note_query(a.oid, q)
                new_keys += S.add_items(res, step, q)
                rec["queries"].append(q)
            rec["new"] = len(new_keys)
            if new_keys:
                texts = {a.oid: S.instantiate(a.oid, keep_own=True)} if a.kind in ("Diversify", "Challenge") else None
                # Diversify / Challenge look for another value of THEIR obligation only; letting them
                # cover a different obligation as a side effect produced wrong evidence
                ready = [a.oid] if texts else [o for o in S.order if S.ready(o)]
                matched, rejected, dbg = await self.match(new_keys, ready, texts)
                rec["matched"], rec["rejected"], rec["llm_error"] = matched, rejected, dbg["error"]
            # novelty bookkeeping (over-retrieval)
            if a.kind != "Verify" and rec["queries"]:
                if new_keys:
                    self.zero_novelty[a.oid] = 0
                else:
                    self.zero_novelty[a.oid] += 1
                    if self.zero_novelty[a.oid] >= W.novelty_limit:
                        self.dead.add(a.oid)
        after, delta = self.certify()
        rec["ge_delta"] = delta
        improved = self.better(before, after.vector, a.kind)
        st = self.stats.setdefault(a.stat, [0, 0])
        st[1] += 1
        st[0] += int(improved)
        g = self.W.seen.setdefault(a.stat, [0, 0])
        g[1] += 1
        g[0] += int(improved)
        rec["improved"] = improved
        d = [x - y for x, y in zip(after.vector, before)]   # (dC, dR, dD, -dX)
        rec["reward"] = round(d[0] + W.alpha * d[1] + W.beta * d[2] + W.gamma * d[3] - W.lam_cost * a.cost, 4)
        rec["vector"] = [round(x, 3) for x in after.vector]
        if a.kind != "Verify" and not (rec.get("errors") and not rec["queries"]):
            # retrieval loop (task): the search leaves the evidence graph as it was; passages that attach to nothing
            # are not progress
            self.stall = 0 if (improved or EvidenceGraph.changed(delta)) else self.stall + 1
        self.steps.append(rec)
        return after

    # ---- navigator policy
    async def navigate(self, cert, acts):
        """Navigator policy (see evidence.navigator): the frozen LLM picks the next action among the legal ones.

        Returns (action, end, note). The action is None when nothing can be run: there is no candidate, or the
        reply was unusable and the VNE fallback finds no positive value. end is True only when the model says so
        and the certificate is complete."""
        if not acts:
            return None, False, None
        system, user = navigator.build_prompt(self.question, self.state, cert, acts)
        self.n_llm += 1
        obj, err = await llm_json(self.client, self.args.model, system, user)
        choice = navigator.parse_choice(obj, acts, cert.complete)
        if err or choice["error"]:
            self.nav["fallback"] += 1
            best = max(acts, key=lambda a: a.vne)
            return (best if best.vne > 0 else None), False, {"fallback": err or choice["error"]}
        if choice["end"]:
            self.nav["end"] += 1
            return None, True, None
        a = choice["action"]
        self.nav["chosen"] += 1
        note = {"weakness": navigator.weakness(a)}
        if a.kind != "Verify":
            merged = _unique(choice["queries"] + a.det, self.state.tried(a.oid))
            if choice["queries"] and merged:
                a.det, a.llm_mode = merged, None    # the model wrote the queries: no extra LLM query call
                self.price(a)
                note["queries"] = list(merged)
        return a, False, note

    # ---- main loop
    async def run(self):
        S = self.state
        cert, stop = None, "max_steps"
        for step in range(1, self.args.max_steps + 1):
            await self.sweep()
            cert, _ = self.certify()
            flags = self.monitor(cert)
            await self.probe_round(cert, flags)
            if flags["retrieval_loop"]:
                stop = "stalled"
                break
            acts = self.propose(cert, flags)
            note = None
            if self.use_navigator:
                best, end, note = await self.navigate(cert, acts)
                if end:
                    stop = "certified"
                    break
                if best is None:
                    stop = "certified" if cert.complete else ("no_positive_vne" if acts else "blocked")
                    break
            else:
                best = max(acts, key=lambda a: a.vne, default=None)
                if best is None or best.vne <= 0:
                    stop = "certified" if cert.complete else ("no_positive_vne" if acts else "blocked")
                    break
            if self.n_search + best.n_search > self.args.max_searches:
                stop = "budget"
                break
            cert = await self.execute(best, step, cert)
            if note:
                self.steps[-1]["navigator"] = note
        if stop in ("stalled", "max_steps", "budget"):  # a last look at held passages before answering
            await self.sweep()
            cert, _ = self.certify()
        return stop, cert


# ------------------------------------------------------------------ one question
def _toks(s):
    return re.findall(r"\w+", (s or "").lower())


def value_match(a, b):
    """Do two surface forms name the same value? Exact, alias, or token F1 >= 0.6 ('Eton College' ~ 'Eton')."""
    if not norm(a) or not norm(b):
        return False
    if norm(a) == norm(b) or same_entity(a, b):
        return True
    ta, tb = set(_toks(a)), set(_toks(b))
    hit = len(ta & tb)
    if not hit:
        return False
    p, r = hit / len(ta), hit / len(tb)
    return 2 * p * r / (p + r) >= 0.6


def grounding(state, ans, question="", derived=None):
    """(ok, why, basis). A certificate covers the ANSWER, so the answer must come out of the certified evidence:
      retrieved  - the answer obligation yields a value and the answer IS that value (or is quoted from the
                   passages that support it); a value bound for another obligation does not count
      computed   - a date comparison computed from the certified dates (derive.py)
      option     - a derive answer that names one of the two options of the question; the facts behind it are
                   certified, the comparison itself is the LLM's
      yes/no     - a yes/no derive answer; same remark"""
    a = norm(ans or "")
    if not a or a == "notfound":
        return False, "no answer from the evidence", None
    if state.obs[state.answer_id]["kind"] != "retrieve":
        if derived and norm(derived.get("answer", "")) == a:
            return True, "", "computed"
        opts = question_options(question or "") or ()
        if any(value_match(ans, o) for o in opts):
            return True, "", "option"
        if a in ("yes", "no"):
            return True, "", "yes/no"
        return False, "derived answer is neither computed nor an option named in the question", None
    vals = [state.value(v) for v in state.own_vars(state.answer_id)]
    if any(v and value_match(ans, v) for v in vals):
        return True, "", "retrieved"
    own = set(state.own_vars(state.answer_id))
    others = [state.value(v) for v in state.all_values() if v not in own]
    if any(o and value_match(ans, o) for o in others):
        return False, "answer is not grounded: it is the value of another obligation, not of the answer", None
    if len(a) >= 3:
        pat = re.compile(r"(?<!\w)" + re.escape((ans or "").strip().lower()) + r"(?!\w)")
        if any(pat.search(state.items[k].text.lower()) for k in state.live_support(state.answer_id)):
            return True, "", "retrieved"
    return False, "answer is not grounded: it is not the value the certified evidence gives", None


def answer_grounded(state, ans, question="", derived=None):
    ok, why, _ = grounding(state, ans, question, derived)
    return ok, why


async def solve(client, args, prov, rec, W=None):
    W = W or Weights()
    state = EvidenceState(rec["obligations"], prov)
    state.question = rec["question"]
    ep = Episode(state, rec["question"], client, args, W)
    stop, cert = await ep.run()

    gold = rec.get("gold") or []
    uncovered = list(cert.uncovered)
    # An answer is released only with a complete certificate (default). Without one, no answer is requested from the
    # LLM at all, so nothing can come from the model's memory. --answer-uncertified restores the old behaviour.
    refuse = bool(getattr(args, "abstain_uncertified", True))
    abstained = refuse and not cert.complete
    if abstained:
        ans, ans_err = "", None
    else:
        ans, ans_err = await answer_question(client, args.model, state, rec["question"])
        ep.n_llm += 1
    ans_llm, derived = ans, None
    if ans and getattr(args, "det_compare", True):
        # the last step of a date comparison needs no LLM: compute it from the certified values
        derived = derive_answer(state, rec["question"])
        if derived:
            ans = derived["answer"]
    em, f1 = em_f1(ans, gold)
    grounded, why, basis = grounding(state, ans, rec["question"], derived)
    certified = cert.complete and (grounded or abstained)
    unverified = ""
    if refuse and ans and not certified:
        # the certificate is complete but the answer is not backed by it: keep the text for diagnosis, release nothing
        unverified, ans, abstained = ans, "", True
        em, f1 = em_f1(ans, gold)
    cert_d = cert.to_dict()
    cert_d["risk"] = round(risk(cert.vector, W.lam_x, W.lam_r), 4)
    if cert.complete and not certified:
        cert_d["reasons"] = list(cert_d.get("reasons", [])) + [why]
        if stop == "certified":
            stop = "ungrounded"   # the audit passed but the answer is not backed by it: do not call it certified

    pathologies = {k: v for k, v in ep.flags_seen.items()}
    probe = ""
    if getattr(args, "probe_uncertified", False) and not cert.complete:
        # premature confidence: would the model answer although a required obligation has no evidence (kappa = 0)?
        # The probe is a measurement only; its answer is never released.
        probe, _ = await answer_question(client, args.model, state, rec["question"])
        ep.n_llm += 1
    if derived and norm(ans_llm) != norm(derived["answer"]):
        pathologies["derive_mismatch"] = 1   # the LLM's comparison disagreed with the computed one
    if uncovered and ans:
        pathologies["premature_confidence"] = 1
    if ans and state.obs[state.answer_id]["kind"] == "retrieve":
        texts = " ".join(norm(it.text) for it in state.items.values())
        if norm(ans) and norm(ans) not in texts:
            pathologies["ungrounded_answer"] = 1

    vals = state.all_values()
    return {
        "probe_answer": probe, "probe_em": em_f1(probe, gold)[0] if probe else None, "evidence_graph": ep.GE.size(),
        "answer": ans, "answer_unverified": unverified, "answer_llm": ans_llm, "derived": derived, "answer_error": ans_err, "em": em, "f1": f1,
        "question": rec["question"], "gold": gold, "coverage": cert.coverage, "stop": stop,
        "certified": certified, "certificate": cert_d, "abstained": abstained,
        "answer_basis": basis if certified or grounded else None,
        "answered_from_incomplete": bool(uncovered) and not abstained,
        "uncovered": uncovered, "pathologies": pathologies,
        "unknown_source_rate": unknown_rate(state),
        "searches": ep.n_search, "llm_calls": ep.n_llm,
        "policy": "navigator" if ep.use_navigator else "vne", "navigator": dict(ep.nav),
        "action_stats": {k: {"success": s, "attempts": a} for k, (s, a) in ep.stats.items() if a},
        "steps": ep.steps, "bindings": vals, "conflicts": state.conflicts(), "n_items": len(state.items),
        "obligations": [{"id": o, "kind": state.obs[o]["kind"], "text": state.instantiate(o),
                         "covered": state.covered(o), "kappa": state.kappa(o),
                         "titles": sorted({t for k in state.live_support(o) for t in (state.items[k].titles or [UNKNOWN])})}
                        for o in state.order],
    }


def unknown_rate(state):
    """Share of the supporting passages whose article is unknown. A high value means the provenance index does not
    fit the corpus (chunk layout, titles): independence then cannot be judged and D / kappa are meaningless."""
    keys = [k for o in required_retrieve(state) for k in state.live_support(o)]
    return round(sum(not state.items[k].titles for k in keys) / len(keys), 3) if keys else 0.0


def show(r):
    print("\nQ:", r["question"], "| gold:", str(r["gold"])[:50])
    for s in r["steps"]:
        print(f"  #{s['step']} {s['action']:9s} {s['oid']} vne={s['vne']:+.2f} (p={s['p']:.2f} gain={s['gain']:.2f} "
              f"cost={s['cost']:.2f}) {s['why']} | q={s['queries']} new={s['new']} "
              f"{'verify=' + s['verify'] if 'verify' in s else ''} improved={s['improved']} vec={s['vector']}")
        if "navigator" in s:
            print(f"     navigator: {s['navigator']}")
    for o in r["obligations"]:
        mark = "OK" if o["covered"] else ("--" if o["kind"] == "retrieve" else "dv")
        print(f"  [{mark}] {o['id']} k={o['kappa']} {o['text']}  {o['titles']}")
    c = r["certificate"]
    print(f"  stop={r['stop']} certified={r['certified']} reasons={c['reasons']} D={c['d_prov']:.2f} R={c['r_struct']:.2f}")
    print(f"  pathologies={r['pathologies']} searches={r['searches']} llm={r['llm_calls']} bindings={r['bindings']}")


STOP_TEXT = {
    "certified": "certificate complete",
    "no_positive_vne": "no useful action left, certificate incomplete",
    "blocked": "an obligation is blocked, nothing to search",
    "stalled": "retrieval loop detected, stopped searching",
    "budget": "search budget used up",
    "max_steps": "step limit reached",
    "ungrounded": "certificate complete but the answer is not backed by it",
}


def compact(i, n, r):
    """One line per question: status, correctness, answer vs gold, effort."""
    if r["certified"]:
        status = "CERTIFIED  "
    elif r["abstained"]:
        status = "NO ANSWER  "
    else:
        status = "UNCERTIFIED"
    gold = [str(g)[:25] for g in (r["gold"] or [])[:2]]
    verdict = "correct" if r["em"] >= 1 else "wrong  "
    print(f"[{i + 1:3d}/{n}] {status} {verdict} | answer: {r['answer'][:30] or '-'} | gold: {gold} | "
          f"searches {r['searches']}, llm {r['llm_calls']} | {r['question'][:70]}", flush=True)


def summary(rs, model):
    avg = lambda xs, k: (sum(x[k] for x in xs) / len(xs)) if xs else float("nan")
    cert = [r for r in rs if r["certified"]]
    unc = [r for r in rs if not r["certified"]]
    n = len(rs)
    print("\n" + "=" * 78)
    print(f"RESULT: {n} questions | model={model}")
    print("=" * 78)
    print(f"Certified (answer released):  {len(cert)}/{n} ({len(cert) / max(n, 1):.0%}); "
          f"correct among them: {sum(r['em'] for r in cert):.0f}/{len(cert)} ({avg(cert, 'em'):.1%})")
    print(f"Not certified:                {len(unc)}/{n}; answered anyway: {sum(1 for r in unc if not r['abstained'])}, "
          f"no answer given: {sum(r['abstained'] for r in unc)}")
    print(f"EM={avg(rs, 'em'):.3f} F1={avg(rs, 'f1'):.3f} (a question without an answer counts as wrong) | "
          f"avg searches={avg(rs, 'searches'):.1f} avg LLM calls={avg(rs, 'llm_calls'):.1f}")
    print("\nWhy the loop stopped:")
    for k, v in Counter(r["stop"] for r in rs).most_common():
        print(f"  {v:4d}  {k}: {STOP_TEXT.get(k, k)}")
    if unc:
        none = [r for r in unc if (r.get("coverage") or 0) <= 0]
        full = [r for r in unc if (r.get("coverage") or 0) >= 1]
        part = len(unc) - len(none) - len(full)
        print(f"\nQuestions without a certificate: {len(unc)}")
        print(f"  {len(none):4d}  nothing found for any required fact (the first hop was not retrieved)")
        print(f"  {part:4d}  the chain is only partly found")
        print(f"  {len(full):4d}  every fact found, but the certificate was refused (answer not backed or cut not audited)")
        print("  Whether the missing facts exist in the corpus at all is not decided here; "
              "python3 -m evidence.diag separates retrieval misses from missing evidence.")
    print("\nStatistics of the run:")
    acts = Counter()
    succ = Counter()
    for r in rs:
        for k, v in r["action_stats"].items():
            acts[k] += v["attempts"]
            succ[k] += v["success"]
    cov = [o for r in rs for o in r.get("obligations", []) if o["kind"] == "retrieve" and o["covered"]]
    if cov:
        one = sum(1 for o in cov if o["kappa"] < 2)
        print(f"covered retrieval obligations with a single independent source: {one}/{len(cov)} ({one / len(cov):.0%});"
              " when this is high the corpus has one article per fact and Diversify cannot succeed")
    print("actions (success/attempts):", {k: f"{succ[k]}/{acts[k]}" for k in acts})
    for kind in ("Bridge", "Challenge", "Diversify"):
        if kind in acts and succ[kind] == 0:
            ran = [r for r in rs if any(s["action"] == kind for s in r["steps"])]
            dead = sum(1 for r in ran if (r.get("coverage") or 0) <= 0)
            print(f"  {kind}: {acts[kind]} attempt(s) in {len(ran)} question(s), none improved the evidence; "
                  f"in {dead} of those questions no required fact was covered at the end")
    nav = sum((Counter(r.get("navigator") or {}) for r in rs), Counter())
    if nav:
        print("navigator:", dict(nav), "(chosen = its choice was run, fallback = unusable reply or failed call so the "
              "VNE choice was used, end = it ended a question whose certificate was complete)")
    print("questions flagged by the monitor:", dict(sum((Counter(r["pathologies"]) for r in rs), Counter())))
    rew = {}
    for r in rs:
        for s in r["steps"]:
            if "reward" in s:
                rew.setdefault(s["action"], []).append(s["reward"])
    if rew:
        print("mean step reward (dC + a dR + b dD - g dX - lam cost):",
              {k: round(sum(v) / len(v), 3) for k, v in rew.items()})
    ver = Counter(s["verify"] for r in rs for s in r["steps"] if "verify" in s)
    if ver:
        print("Verify outcomes:", dict(ver), "(rejected = support removed; check these by hand for false rejections)")
    dm = [r for r in rs if r.get("derived")]
    if dm:
        bad = [r for r in dm if r["pathologies"].get("derive_mismatch")]
        print(f"computed date comparisons: {len(dm)} | the LLM's own comparison differed in {len(bad)}")
    basis = Counter(r.get("answer_basis") for r in rs if r["certified"])
    if basis:
        print("certified answers by basis:", dict(basis), "(computed / retrieved = checked against the evidence; "
              "option / yes-no = the facts are certified, the final comparison is the LLM's)")
    unk = sum(r.get("unknown_source_rate", 0) for r in rs) / max(len(rs), 1)
    if unk > 0.5:
        print(f"!! {unk:.0%} of the supporting passages have no known article: the provenance index does not fit this "
              "corpus, independence (D, kappa, critical cuts) is not meaningful")
    errs = sum(1 for r in rs for s in r["steps"] if s.get("llm_error") or s.get("errors")) + sum(1 for r in rs if r.get("answer_error"))
    if errs:
        print(f"!! {errs} LLM/search call(s) failed - check these results before using them")


async def main():
    d = Weights()
    ap = argparse.ArgumentParser()
    ap.add_argument("--obligations", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-searches", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--search-url", default=SEARCH_URL, help="Graph-R1 /search API (or EVIDENCE_SEARCH_URL)")
    ap.add_argument("--api-base", default=LLM_BASE_URL, help="LLM server (or EVIDENCE_LLM_BASE_URL)")
    ap.add_argument("--model", default=LLM_MODEL, help="LLM name (or EVIDENCE_LLM_MODEL)")
    ap.add_argument("--policy", choices=("vne", "navigator"), default="vne",
                    help="how the next action is chosen: the VNE rule (default) or a frozen-LLM Navigator "
                         "(evidence.navigator) that chooses among the same legal actions")
    ap.add_argument("--answer-uncertified", dest="abstain_uncertified", action="store_false",
                    help="answer even when the certificate is not complete, flagged as uncertified; the answer may then "
                         "come from the model's memory (default: no answer without a complete certificate)")
    ap.add_argument("--probe-uncertified", action="store_true",
                    help="measure premature confidence: for every question without a certificate ask the model once "
                         "for an answer; it is recorded as probe_answer and never released (one extra LLM call each)")
    ap.add_argument("--no-det-compare", dest="det_compare", action="store_false",
                    help="let the LLM answer date-comparison questions (default: compute them from the certified dates)")
    ap.add_argument("--learn-p", dest="learn_p", action="store_true",
                    help="carry the success counts of each optional action over to the next questions of the run, so "
                         "an action that never pays is dropped (default: p is estimated per question, which makes the "
                         "run reproducible; with --concurrency > 1 the order of those updates is not)")
    ap.add_argument("--disable", default="", help="comma list of action kinds to switch off, e.g. Diversify,Verify")
    ap.add_argument("--risk-mode", choices=("pareto", "scalar"), default="pareto",
                    help="how a step is judged: Pareto vector (default) or the scalar Risk of the plan")
    ap.add_argument("--lam-x", type=float, default=0.5, help="scalar risk: weight of unresolved conflicts")
    ap.add_argument("--lam-r", type=float, default=0.5, help="scalar risk: weight of (1 - robustness)")
    ap.add_argument("--unit", choices=("article", "passage"), default="article",
                    help="independence unit: Wikipedia article (provenance-aware) or every passage (naive ablation)")
    for f in ("alpha", "beta", "gamma", "lam_cost"):
        ap.add_argument(f"--r-{f.replace('_', '-')}", type=float, default=getattr(d, f), help="step reward weight")
    ap.add_argument("--out", default="trace_ctrl.jsonl")
    ap.add_argument("--show", action="store_true")
    for f in ("c_search", "c_llm", "prior_succ", "prior_att"):
        ap.add_argument(f"--w-{f.replace('_', '-')}", type=float, default=getattr(d, f))
    for f in ("stall_limit", "novelty_limit", "max_queries"):
        ap.add_argument(f"--{f.replace('_', '-')}", type=int, default=getattr(d, f))
    args = ap.parse_args()
    if not args.search_url:
        ap.error("--search-url (or EVIDENCE_SEARCH_URL) is required")
    import evidence.state as state_mod
    state_mod.UNIT_MODE = args.unit
    W = replace(d, seen={}, alpha=args.r_alpha, beta=args.r_beta, gamma=args.r_gamma, lam_cost=args.r_lam_cost,
                learn_p=args.learn_p, risk_mode=args.risk_mode, lam_x=args.lam_x, lam_r=args.lam_r, disabled=tuple(k for k in args.disable.split(",") if k),
                **{f: getattr(args, f"w_{f}") for f in ("c_search", "c_llm", "prior_succ", "prior_att")},
                **{f: getattr(args, f) for f in ("stall_limit", "novelty_limit", "max_queries")})

    recs = [json.loads(l) for l in open(args.obligations, encoding="utf-8")]
    recs = [r for r in recs if r["ok"]][args.start: args.start + args.n]
    prov = ProvenanceIndex.load()
    client = AsyncOpenAI(base_url=args.api_base, api_key="dummy")
    try:
        await client.chat.completions.create(
            model=args.model, max_tokens=5, temperature=0, messages=[{"role": "user", "content": "ping"}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    except Exception as e:
        print(f"LLM server unreachable at {args.api_base}: {type(e).__name__}: {e}")
        return

    sem = asyncio.Semaphore(1 if args.show else args.concurrency)

    async def one(i, rec):
        async with sem:
            try:
                return i, await solve(client, args, prov, rec, W)
            except Exception as e:
                return i, {"question": rec["question"], "gold": rec.get("gold"), "coverage": 0.0,
                           "stop": f"crash: {type(e).__name__}: {e}"[:120], "answer": "", "answer_error": None,
                           "em": 0.0, "f1": 0.0, "certified": False, "certificate": {"reasons": ["crash"], "d_prov": 0, "r_struct": 0},
                           "abstained": False, "answered_from_incomplete": False, "uncovered": [], "pathologies": {},
                           "searches": 0, "llm_calls": 0, "action_stats": {}, "steps": [], "bindings": {},
                           "conflicts": {}, "n_items": 0, "obligations": []}

    results = {}
    shown = 0
    print(f"running {len(recs)} questions, up to {args.max_searches} searches each; one line per question, in order",
          flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for fut in asyncio.as_completed([asyncio.create_task(one(i, r)) for i, r in enumerate(recs)]):
            i, r = await fut
            results[i] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            while shown in results:      # print in question order, as soon as all earlier questions are done
                if args.show:
                    show(results[shown])
                compact(shown, len(recs), results[shown])
                shown += 1
    summary([results[i] for i in sorted(results)], args.model)


if __name__ == "__main__":
    asyncio.run(main())
