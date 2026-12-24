#!/usr/bin/env python3
"""Rank today's open notices (docs/jobs.json) against one or more resumes by MEANING (embeddings), not just keywords.

  python match.py ~/Downloads/resume1.pdf ~/Downloads/resume2.pdf
  python match.py resume.pdf --top 30 --region Hyderabad

Runs locally; resumes never leave this machine. Writes MATCHES.md (git-ignored).
"""
import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import requests
import yaml
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from pypdf import PdfReader

ROOT = Path(__file__).parent
MODEL = "BAAI/bge-small-en-v1.5"
RERANKER = "Xenova/ms-marco-MiniLM-L-12-v2"   # reads (resume, job) TOGETHER, so it is much sharper than comparing two separate vectors


def read_resume(path):
    p = Path(path).expanduser()
    if p.suffix.lower() == ".pdf":
        return "\n".join(pg.extract_text() or "" for pg in PdfReader(str(p)).pages)
    return p.read_text(errors="ignore")


def strip_personal(text):
    """Drop contact and personal-detail lines (phone, email, location preference, age) but keep the rest of the resume."""
    text = re.sub(r"PERSONAL DETAILS.*", "", text, flags=re.S | re.I)         # the final section of the PGT resume
    keep = [l for l in text.splitlines() if not re.search(r"\+91|@\w+\.\w+|Preferred Location|Languages Known|Category:", l, re.I)]
    return "\n".join(keep)


def chunks(text, size=450, step=390):
    t = " ".join(strip_personal(text).split())   # contact/personal lines say nothing about skills and skew matches
    return [t[i:i + size] for i in range(0, max(len(t), 1), step)][:40]


TITLE_LINE = re.compile(r"^\s*([A-Z][A-Za-z&/,\- ]{4,60}?(?:Manager|Lead|Engineer|Architect|Developer|Teacher|Officer|Head|Director|Analyst|Scientist|Consultant)[A-Za-z&/,\- ]{0,30}?)\s*(?:\||$|\n)", re.M)


def role_titles(text):
    """Job titles the person has held or wants: 'Engineering Manager', 'Tech Lead', 'Post Graduate Teacher (PGT) – Computer Science'."""
    found = []
    for t in TITLE_LINE.findall(text):
        t = " ".join(t.split())
        if t.lower() not in [x.lower() for x in found]:
            found.append(t)
    return found[:12]


# Fields that are clearly not a software / banking-technology / CS-teaching career. A job whose TITLE is closer to one of these
# than to the person's own roles is pushed down.
OTHER_FIELDS = ["Town planning and urban development", "Civil engineering and construction", "Mechanical engineering",
                "Electrical engineering and power", "Agriculture and horticulture", "Veterinary and animal husbandry",
                "Doctor, nurse and pharmacy", "Legal and law officer", "Forest and wildlife", "Statistics and survey enumerator",
                "Clerk, stenographer and office assistant", "Driver, peon and security guard", "Librarian and physical education",
                "Chemistry and biology laboratory", "Mining and geology", "Fire safety and security officer"]


EXP = re.compile(r"(\d{1,2})\s*\+?\s*(?:yrs?|years)\s*(?:of\s+)?(?:relevant\s+|total\s+|work\s+|professional\s+|post[- ]qualification\s+)?(?:experience|exp\b)"
                 r"|experience\s*(?:of|:|-)?\s*(?:minimum\s+)?(\d{1,2})\s*\+?\s*(?:-|to|–)?\s*\d{0,2}\s*(?:yrs?|years)", re.I)


def exp_years(blob):
    return [int(a or b) for a, b in EXP.findall(blob)]          # only years that are explicitly EXPERIENCE (never "age 38 years")


def resume_facts(text):
    yrs = exp_years(text) + [int(x) for x in re.findall(r"(\d{2})\+\s*years", text)]
    age = re.search(r"Age:\s*(\d{2})", text)
    return {"years": max(yrs) if yrs else None, "age": int(age[1]) if age else None}


def eligibility(job, facts):
    """Hard facts stated in the notice: experience asked and age range. Returns (problems, notes)."""
    blob = f"{job['title']} {job['context']}"
    problems, notes = [], []
    asked = exp_years(blob)
    if asked and facts["years"]:
        lo = min(asked)
        if lo > facts["years"]:
            problems.append(f"asks {lo}+ years experience, you have {facts['years']}")
        else:
            notes.append(f"asks {lo}+ years experience (you meet it)")
    age = re.search(r"age(?: limit)?[^0-9]{0,20}(\d{2})\s*(?:-|–|to)\s*(\d{2})", blob, re.I)
    if age and facts["age"]:
        lo, hi = int(age[1]), int(age[2])
        if lo <= facts["age"] <= hi:
            notes.append(f"age {lo}-{hi} (you meet it)")
        else:
            problems.append(f"age limit {lo}-{hi}, you are {facts['age']}")
    return problems, notes


VERDICT_ORDER = {"exact": 0, "good": 1, "partial": 2, "no": 3}
SCHEMA = {"type": "object", "properties": {
    "verdict": {"type": "string", "enum": ["exact", "good", "partial", "no"]},
    "reason": {"type": "string"},
    "eligibility_issues": {"type": "array", "items": {"type": "string"}},
    "missing": {"type": "array", "items": {"type": "string"}}},
    "required": ["verdict", "reason", "eligibility_issues", "missing"]}
SYSTEM = ("You screen ONE job notice for ONE candidate, like a fair, experienced recruiter. Use only facts written in the notice "
          "and the resumes; if the notice does not state a requirement, do not invent it. Judge the underlying skills, seniority "
          "and domain, NOT the job title: a candidate whose current title differs can still be a strong fit (for example an "
          "engineering leader with fintech and payments experience fits digital-banking and fintech roles). The 'roles wanted' list "
          "shows examples the candidate is open to; it is not an exclusive list. "
          "verdict: 'exact' = the kind of work, the seniority and the domain match the resumes and no stated requirement is failed; "
          "'good' = same field and level with one small gap; 'partial' = related field but a clear gap in skills, domain or level; "
          "'no' = a different profession, or a stated requirement the candidate clearly fails (more years of experience than they "
          "have, an age range that excludes them, a degree they lack). "
          "reason: one plain sentence citing the strongest resume evidence (employer, role or skill). "
          "eligibility_issues: only requirements STATED in the notice that the candidate fails or may fail. "
          "missing: skills the notice wants that the resumes do not show. Answer in JSON only.")


def llm_json(provider, model, messages):
    """One chat call returning parsed JSON. Ollama is local and free; OpenRouter needs OPENROUTER_API_KEY (use a ':free' model)."""
    if provider == "ollama":
        r = requests.post("http://localhost:11434/api/chat", timeout=300, json={
            "model": model, "messages": messages, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": 8192}})
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY to use --llm openrouter")
    r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=120,
                      headers={"Authorization": f"Bearer {key}"},
                      json={"model": model, "messages": messages, "temperature": 0, "response_format": {"type": "json_object"}})
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"]
    return json.loads(re.search(r"\{.*\}", txt, re.S)[0])


def candidate_brief(resume_texts, facts, wants):
    parts = [f"--- RESUME {i + 1} ---\n" + " ".join(strip_personal(t).split())[:4800] for i, t in enumerate(resume_texts)]
    f = [f"Total experience: {facts['years']}+ years" if facts["years"] else "", f"Age: {facts['age']}" if facts["age"] else "",
         "Roles the candidate is open to (examples, not exclusive): " + "; ".join(wanted_clean(wants)) if wants else ""]
    return "\n\n".join(parts) + "\n\nFACTS: " + " | ".join(x for x in f if x)


def wanted_clean(w):
    return [x for x in w if x]


def judge_job(provider, model, brief, job):
    notice = f"TITLE: {job['title']}\nSOURCE: {job['source']}\nLOCATION: {', '.join(job['regions']) or 'not stated'}\n" \
             f"CLOSES: {job['closing'] or 'not stated'}\nTEXT: {job['context'][:900]}"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"CANDIDATE\n{brief}\n\nJOB NOTICE\n{notice}"}]
    try:
        out = llm_json(provider, model, msgs)
        out["verdict"] = out.get("verdict", "partial").lower()
        return out
    except Exception as e:  # noqa: BLE001
        return {"verdict": "partial", "reason": f"(LLM call failed: {type(e).__name__})", "eligibility_issues": [], "missing": []}


def strength(s):
    return "Strong" if s >= 0.72 else "Good" if s >= 0.64 else "Possible"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("resumes", nargs="+")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--region", action="append", help="Hyderabad / Bangalore / Chennai / Mumbai / NCR (repeatable)")
    ap.add_argument("--want", action="append", help="extra role you want, e.g. --want 'Specialist Officer' (repeatable; also see targets.txt)")
    ap.add_argument("--judge", action="store_true", help="let an LLM read each of the best candidates and give a verdict")
    ap.add_argument("--llm", choices=["ollama", "openrouter"], default="ollama")
    ap.add_argument("--model", default=None, help="default: qwen3:8b for ollama, meta-llama/llama-3.3-70b-instruct:free for openrouter")
    ap.add_argument("--judge-top", type=int, default=40, help="how many candidates the LLM reads")
    ap.add_argument("--avoid", action="append", help="drop jobs with this word in the title (repeatable; also lines starting with - in targets.txt)")
    ap.add_argument("--min", type=float, default=0.62, help="minimum similarity to show")
    args = ap.parse_args()

    data = json.loads((ROOT / "docs" / "jobs.json").read_text())
    today = date.today().isoformat()
    jobs = [j for j in data["jobs"] if not j["closing"] or j["closing"] >= today]
    tf = ROOT / "targets.txt"
    avoid = [w.lower() for w in (args.avoid or [])] + ([l[1:].strip().lower() for l in tf.read_text().splitlines() if l.startswith("-")] if tf.exists() else [])
    if avoid:
        jobs = [j for j in jobs if not any(w and w in j["title"].lower() for w in avoid)]
    if args.region:
        jobs = [j for j in jobs if not j["regions"] or set(j["regions"]) & set(args.region)]

    model = TextEmbedding(MODEL)
    enc = lambda texts: np.array(list(model.embed(texts)))  # noqa: E731  (vectors are L2-normalised)
    job_vecs = enc([f"{j['title']}. {j['context']}"[:500] for j in jobs])

    kw = yaml.safe_load((ROOT / "keywords.yaml").read_text())
    sen_rx, dom_rx = re.compile(kw["seniority"], re.I), re.compile(kw["domain"], re.I)
    title_vecs = enc([f"{j['title']}"[:200] for j in jobs])
    best = [(-1.0, "", "")] * len(jobs)
    queries = {}
    resume_texts = []
    facts_all = []
    for r in args.resumes:
        text = read_resume(r)
        resume_texts.append(text)
        parts = chunks(text)
        sims = job_vecs @ enc(parts).T                      # job text vs resume paragraphs
        tfile = ROOT / "targets.txt"
        wanted = [l.strip() for l in tfile.read_text().splitlines() if l.strip() and not l.startswith(("#", "-"))] if tfile.exists() else []
        titles = (role_titles(text) or [parts[0][:80]]) + wanted + (args.want or [])
        tsim = (title_vecs @ enc(titles).T).max(axis=1)      # job title vs roles in the resume
        asim = (title_vecs @ enc(OTHER_FIELDS).T).max(axis=1)  # job title vs non-IT fields
        queries[Path(r).stem] = ("Job opening suitable for: " + "; ".join(titles[:8]) + ". " + " ".join(parts[:2])[:350])
        facts_all.append(resume_facts(text))
        print(f"[{Path(r).stem}] roles found: {', '.join(titles[:6])}", file=sys.stderr)
        for i in range(len(jobs)):
            k = int(sims[i].argmax())
            blob = f"{jobs[i]['title']} {jobs[i]['context'][:200]}"
            boost = (0.05 if sen_rx.search(jobs[i]["title"]) else 0) + (0.04 if dom_rx.search(blob) else 0)
            score = 0.5 * float(sims[i, k]) + 0.5 * float(tsim[i]) + boost
            if asim[i] > tsim[i] + 0.03:      # reads more like another profession than like anything in this resume
                score -= 0.25
            if score > best[i][0]:
                best[i] = (score, Path(r).stem, parts[k][:110])

    # second pass: a cross-encoder reads (resume query, job) together on the 100 best candidates
    pool = sorted(range(len(jobs)), key=lambda i: -best[i][0])[:100]
    reranker = TextCrossEncoder(RERANKER)
    docs = [f"{jobs[i]['title']}. {jobs[i]['context']}"[:600] for i in pool]
    ce = np.max([list(reranker.rerank(q, docs)) for q in queries.values()], axis=0)
    ce = (ce - ce.min()) / (np.ptp(ce) or 1)
    bi = np.array([best[i][0] for i in pool]); bi = (bi - bi.min()) / (np.ptp(bi) or 1)
    facts = {k: max([f[k] for f in facts_all if f[k]] or [None]) if k == "years" else (facts_all[0][k] if facts_all else None)
             for k in ("years", "age")}
    final = {}
    for n, i in enumerate(pool):
        problems, notes = eligibility(jobs[i], facts)
        final[i] = (0.45 * bi[n] + 0.55 * ce[n] - (0.5 if problems else 0), problems, notes)
    order = sorted(final, key=lambda i: -final[i][0])
    if args.judge:
        model = args.model or ("qwen3:8b" if args.llm == "ollama" else "meta-llama/llama-3.3-70b-instruct:free")
        brief = candidate_brief(resume_texts, facts, wanted + (args.want or []))
        verdicts = {}
        cand = order[:args.judge_top]
        for n, i in enumerate(cand, 1):
            verdicts[i] = judge_job(args.llm, model, brief, jobs[i])
            print(f"[{n}/{len(cand)}] {verdicts[i]['verdict']:7} {jobs[i]['title'][:70]}", file=sys.stderr, flush=True)
        order = sorted(cand, key=lambda i: (VERDICT_ORDER.get(verdicts[i]["verdict"], 2), -final[i][0]))
        order = [i for i in order if verdicts[i]["verdict"] != "no"]
    rows = [(i, *best[i]) for i in order][:args.top]
    lines = [f"# Jobs matched to your resume by meaning ({date.today():%d %b %Y})", ""]
    for n, (i, s, name, snip) in enumerate(rows, 1):
        j = jobs[i]
        when = f"closes {j['closing']}" if j["closing"] else "closing date not listed"
        where = ", ".join(j["regions"]) or "location not stated"
        pr, nt = final[i][1], final[i][2]
        v = verdicts.get(i) if args.judge else None
        flag = ("   ⚠ May not be eligible: " + "; ".join(pr)) if pr else ("   ✓ " + "; ".join(nt) if nt else "")
        head = (f"{n}. **{j['title'][:130]}**  [{v['verdict'].upper()}]" if v
                else f"{n}. **{j['title'][:130]}**  ({strength(s)} match {s:.2f}, rank score {final[i][0]:.2f})")
        lines += [head,
                  f"   {j['source']} · {where} · {when}",
                  (f"   Why: {v['reason']}" if v else f"   Best fit: {name}: “{snip}…”")]
        if v and v["eligibility_issues"]:
            lines.append("   ⚠ Check: " + "; ".join(v["eligibility_issues"]))
        if v and v["missing"]:
            lines.append("   Gaps: " + "; ".join(v["missing"]))
        lines += ([flag] if flag and not v else []) + [f"   {j['url']}", ""]
    if not rows:
        lines.append("No notice reached the similarity threshold.")
    out = "\n".join(lines)
    (ROOT / "MATCHES.md").write_text(out)
    print(out)


if __name__ == "__main__":
    sys.exit(main())
