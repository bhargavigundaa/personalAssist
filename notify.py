#!/usr/bin/env python3
"""Fetch job/exam notification pages, keep rows that fit the profile, write NOTIFICATIONS.md.

Usage:
  python notify.py             # update seen.json and NOTIFICATIONS.md
  python notify.py --dry-run   # print matches (with matched keywords), write nothing
"""
import argparse
import html as htmllib
import hashlib
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import requests
import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
IST = ZoneInfo("Asia/Kolkata")
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
CATEGORY_TITLES = {"teaching": "Teaching", "tech": "Tech / Science", "bank": "Banks / Financial",
                   "state": "Telangana State"}
NAV = re.compile(r"(home|about( us)?|contact( us)?|careers?|recruitments?|vacanc(y|ies)|current openings?|jobs?|teachers?|login|register|faq|sitemap)", re.I)
RECENT_DAYS = 14
PRUNE_DAYS = 120

warnings.filterwarnings("ignore", message="Unverified HTTPS request")


MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
DATE_PATTERNS = [
    (re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b"), lambda m: (int(m[3]), int(m[2]), int(m[1]))),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?[ -]+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ ,.-]+(\d{4})\b", re.I),
     lambda m: (int(m[3]), MONTHS[m[2][:3].lower()], int(m[1]))),
    (re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? +(\d{1,2})(?:st|nd|rd|th)?,? +(\d{4})\b", re.I),
     lambda m: (int(m[3]), MONTHS[m[1][:3].lower()], int(m[2]))),
]
CLOSING_WORDS = re.compile(r"\d{4}\)? ?(to|-|–) ?\d{1,2}[./-]\d{1,2}[./-]\d{4}|last date|closing date|closes?\b|apply (by|before|till|upto|up to)|on or before|deadline|last day|\btill\b|\bupto\b", re.I)
CLOSED_WORDS = re.compile(r"\b(closed|expired|cancell?ed|withdrawn|extended)\b", re.I)
STALE_DAYS = 45


def find_dates(blob):
    out = []
    for pat, conv in DATE_PATTERNS:
        for m in pat.finditer(blob):
            try:
                out.append(datetime(*conv(m)).date())
            except ValueError:
                pass
    return out


def posting_status(blob, today):
    """Return ('active'|'closed'|'stale'|'unknown', closing_date or None)."""
    if re.search(r"\b(closed|expired|cancell?ed|withdrawn)\b", blob, re.I):
        return "closed", None
    dates = find_dates(blob)
    if not dates:
        years = [int(y) for y in re.findall(r"\b(20\d{2})\b", blob)]
        if years and max(years) < today.year - 1:
            return "stale", None  # e.g. "53/2017": an old notice
        return "unknown", None
    latest = max(dates)
    if CLOSING_WORDS.search(blob):
        return ("closed", latest) if latest < today else ("active", latest)
    return ("stale", None) if latest < today - timedelta(days=STALE_DAYS) else ("active", None)


def rx(pattern):
    return re.compile(pattern, re.I)


def load_config():
    kw = yaml.safe_load((ROOT / "keywords.yaml").read_text())
    cfg = {
        "exclude": rx(kw["global_exclude"]),
        "role": {k: rx(v) for k, v in kw["role"].items()},
        "exam": rx(kw["exam"]),
        "seniority": rx(kw["seniority"]),
        "domain": rx(kw["domain"]),
        "my_years": kw["my_years"],
        "other_subjects": rx(kw["other_subjects"]),
        "my_subject": rx(kw["my_subject"]),
    }
    sources = yaml.safe_load((ROOT / "sources.yaml").read_text())
    return cfg, sources


def fetch(url, max_seconds=45):
    """Return (html, note). Falls back to unverified SSL for broken govt certificates.
    `requests` only limits the wait BETWEEN bytes, so a site that drips data could hang for ever: cap the total time too."""
    import time
    last = None
    for attempt in range(2):
        for verify in (True, False):
            try:
                t0 = time.monotonic()
                r = requests.get(url, headers={"User-Agent": UA}, timeout=(8, 15), verify=verify, stream=True)
                r.raise_for_status()
                body = bytearray()
                for chunk in r.iter_content(65536):
                    body += chunk
                    if time.monotonic() - t0 > max_seconds or len(body) > 12_000_000:
                        raise requests.exceptions.Timeout(f"gave up after {max_seconds}s / 12 MB")
                r.encoding = r.encoding or r.apparent_encoding
                return bytes(body).decode(r.encoding or "utf-8", errors="replace"), ("ssl-unverified" if not verify else "")
            except requests.exceptions.SSLError as e:
                last = e
                continue  # retry with verify=False
            except requests.exceptions.ConnectTimeout as e:
                raise e   # host unreachable: a second attempt only wastes time
            except requests.RequestException as e:
                last = e
                break
    raise last


POST_LINE = re.compile(r"^\s*\d{1,3}\s+(\S.{9,160}?)\s+\d+(?:\s+\d+){4,}\s*$", re.M)


def pdf_posts(page_url, closing_dmy, parent_title):
    """Combined notices ("Professionals in various departments") list their posts only inside the advertisement PDF.
    Download it and return one entry per post line, e.g. '16 Dy. Vice President - Digital Partnership Lead - Fintechs  1 0 0 ...'."""
    try:
        from io import BytesIO
        from pypdf import PdfReader
        page, _ = fetch(page_url)
        pdfs = re.findall(r'href="([^"]+\.pdf)"', page, re.I)
        pdfs = [u for u in pdfs if re.search(r"advertis|advt", u, re.I)] or pdfs
        if not pdfs:
            return []
        r = requests.get(urljoin(page_url, pdfs[0]), headers={"User-Agent": UA}, timeout=(8, 30))
        r.raise_for_status()
        text = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(r.content)).pages)
    except Exception:  # noqa: BLE001 - enrichment is best effort
        return []
    out, seen = [], set()
    for m in POST_LINE.finditer(text):
        title = " ".join(m[1].split())
        if title.lower() in seen or not re.search(r"[A-Za-z]{4}", title):
            continue
        seen.add(title.lower())
        out.append({"url": page_url, "text": title[:200],
                    "context": f"{title} | part of: {parent_title[:120]} | Last date {closing_dmy}"})
        if len(out) >= 150:
            break
    return out


def _iso_to_dmy(s):
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s or "")
    return f"{m[3]}/{m[2]}/{m[1]}" if m else ""


def extract_embedded(raw_html, base):
    """Some career sites ship their job list as JSON inside the page (Bank of Baroda, Zoho Recruit/NPCI)."""
    text = htmllib.unescape(raw_html)
    out = []
    for m in re.finditer(r'"prfile":"(.*?)","', text):          # Bank of Baroda
        w = text[m.end():m.end() + 1500]
        get = lambda k: (re.search(rf'"{k}":"(.*?)"', w) or [None, ""])[1]  # noqa: E731
        title, advt, city, closing = m[1], get("Advtno"), get("city"), _iso_to_dmy(get("lDate"))
        if not re.search(r"recruit|engagement|vacanc|appointment of", title, re.I):
            continue  # the same JSON also holds site widgets such as "Book Appointment"
        ctx = f"{title} | {advt} | {city} | Last date {closing} | Experience {get('exprn')}"
        out.append({"url": get("cta") or base, "text": title[:200], "context": ctx})
        if re.search(r"various department|professionals", title, re.I) and get("cta") and closing:
            out.extend(pdf_posts(get("cta"), closing, title))
    for m in re.finditer(r'"Posting_Title":"(.*?)","', text):   # Zoho Recruit (NPCI)
        w = text[m.end():m.end() + 6000]
        city = (re.search(r'"City":"(.*?)"', w) or [None, ""])[1]
        desc = (re.search(r'"Job_Description":"(.*?)","', w) or [None, ""])[1][:300]
        out.append({"url": base, "text": m[1][:200], "context": f"{m[1]} | {city} | {desc}"})
    return out


def best_container(a):
    """Largest enclosing block that still looks like ONE notice: <=600 chars of text and <=6 links (a card, row or list item)."""
    best = None
    for p in list(a.parents)[:7]:
        if p.name in ("body", "html", "nav", "header", "footer"):
            break
        if len(p.get_text(" ", strip=True)) > 600 or len(p.find_all("a")) > 6:
            break
        best = p
    return best


GENERIC_LINK = re.compile(
    r"(advertisement|advt\.?|notification|notice|details?|view( all)?|download|click here( to .*)?|apply( here| now| online)?( >+)?|"
    r"pdf|read more|registration( \(.*\))?|more|विज्ञापन|advertisement विज्ञापन|"
    r"(hindi|english)( ?/ ?(hindi|english))?( ?\([^)]*\))*|download advertisement.*|interview schedule|.{0,12}\(\d+ ?[km]b\).*|"
    r"apply online.*|ctc negotiation form|biodata.*|application form.*|format of .*)", re.I)


def extract_links(html, base):
    soup = BeautifulSoup(html, "html.parser")
    out, seen, used_rows = [], set(), set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        text = " ".join(a.get_text(" ", strip=True).split())
        row = best_container(a)
        row_text = " ".join(row.get_text(" ", strip=True).split())[:500] if row else text
        plain = text.strip(" >.|")
        if NAV.fullmatch(plain):
            continue
        if GENERIC_LINK.fullmatch(plain) or len(plain) < 6:
            # "Apply Now" / "Advertisement" links: the real title is the table row. One entry per row.
            if not row or len(row_text) < 25 or row_text in used_rows:
                continue
            used_rows.add(row_text)
            text = row_text[:200]
        url = urljoin(base, href)
        key = (url, text)
        if key in seen:
            continue
        seen.add(key)
        out.append({"url": url, "text": text, "context": row_text or text})
    return out


def score_link(link, category, cfg):
    """Return dict with kind/score/matches, or None when the row doesn't fit."""
    blob = f"{link['text']} {link['context']}"
    if cfg["exclude"].search(blob):
        return None
    if re.search(r"\bPGT\b|\bTGT\b|Post[ -]Graduate Teacher|Teacher", blob, re.I) \
            and cfg["other_subjects"].search(blob) and not cfg["my_subject"].search(blob):
        return None  # teaching post for another subject
    if not JOB_LIKE.search(blob):
        return None  # a role word alone is not enough: the row must read like a recruitment notice
    status, closing = posting_status(blob, cfg["today"])
    if status in ("closed", "stale"):
        return None
    role_hits = {c: cfg["role"][c].findall(blob) for c in cfg["role"]}
    own_role = bool(cfg["role"].get(category) and cfg["role"][category].search(blob))
    any_role = any(role_hits.values())
    sen = [m.group(0) for m in cfg["seniority"].finditer(blob)]
    dom = [m.group(0) for m in cfg["domain"].finditer(blob)]
    is_exam = bool(cfg["exam"].search(blob))
    score = 2 * len(set(s.lower() for s in sen)) + len(set(d.lower() for d in dom))

    if own_role or (is_exam and any_role):
        # strong signal = seniority/domain keyword, a teaching post, or an exam notice about a matching role
        tier = "main" if (score > 0 or category == "teaching" or is_exam) else "other"
    else:
        return None
    if tier != "main":
        return None  # only strong, suitable matches are shown

    flags = []
    if category == "teaching" and re.search(r"\bPGT\b|Post[ -]Graduate Teacher|\bTGT\b", blob, re.I):
        flags.append("needs B.Ed (yours: pursuing, 2027)")
    years = [int(y) for y in re.findall(r"(\d{1,2})\s*\+?\s*years?", blob, re.I)]
    if years and max(years) > cfg["my_years"]:
        flags.append(f"asks {max(years)} yrs experience")
    if is_exam:
        flags.append("exam/process notice")
    flags.append(f"closes {closing:%d %b %Y}" if closing else "closing date not found")
    matched = sorted({m for m in sen + dom if m} | {(m if isinstance(m, str) else m[0])
                                                    for hits in role_hits.values() for m in hits if m})
    return {"tier": tier, "closing": closing.isoformat() if closing else None, "score": score, "flags": flags, "matched": matched}


def run_source(src, cfg):
    import time
    t0 = time.monotonic()
    res = _run_source(src, cfg)
    print(f"  {time.monotonic() - t0:5.1f}s  {src['name']}: {res['error'] or str(len(res['links'])) + ' links'}", file=sys.stderr, flush=True)
    return res


def _run_source(src, cfg):
    res = {"source": src, "links": [], "error": None, "note": ""}
    try:
        html, note = fetch(src["url"])
        res["note"] = note
        res["links"] = extract_links(html, src["url"]) + extract_embedded(html, src["url"])
        if not res["links"]:
            res["error"] = "0 links found (page may be JavaScript-rendered)"
    except Exception as e:  # noqa: BLE001 - report every failure in the output
        res["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return res


def render(items, failures, today, now, baseline):
    """Plain-language personal report: one short block per opening, best first."""
    t = today.isoformat()
    items = sorted(items, key=lambda r: (-r["score"], r.get("closing") or "9999"))
    lines = ["# Open jobs that fit you", "",
             f"Updated {now:%d %b %Y, %H:%M} IST. {len(items)} open notices match your profile.", ""]
    if not items:
        lines += ["Nothing matched today.", ""]
    for i, r in enumerate(items, 1):
        new = " 🆕" if r["first_seen"] == t and not r.get("baseline") else ""
        when = f"closes {datetime.fromisoformat(r['closing']):%d %b %Y}" if r.get("closing") else "closing date not listed"
        title = r["text"].replace("[", "(").replace("]", ")")[:140]
        lines += [f"{i}. **[{title}]({r['url']})**{new}",
                  f"   {r['source']} · {when}",
                  f"   Why: {', '.join(r.get('matched', [])[:4]) or 'general match'}"
                  + (f" · ⚠ {'; '.join(f for f in r['flags'] if not f.startswith('closes') and not f.startswith('closing'))}"
                     if any(not f.startswith(('closes', 'closing')) for f in r["flags"]) else ""),
                  ""]
    if failures:
        lines += ["---", f"{len(failures)} pages could not be read today: " + ", ".join(n for n, _ in failures), ""]
    return "\n".join(lines)


def clean_title(t):
    t = re.split(r"\s+[—–-]\s+Start:|\s*\|\s*(Apply|Click|Download)", t)[0]          # drop "— Start: 12 Dec…" and "| Apply Here >>"
    t = re.sub(r"^\s*\d{1,3}[.)]?\s+(?=[A-Za-z])", "", t)                                 # leading "05 " / "9. " numbering
    t = re.sub(r"\s*(\(NEW\)|Apply Here\s*>*|>+)\s*$", "", t, flags=re.I)
    return " ".join(t.split()).strip(" |-–—")


def dedupe_key(title, source):
    return source + "|" + re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:90]


JOB_LIKE = re.compile(
    r"recruit|vacanc|\bposts?\b|engagement|appointment|walk[- ]in|deputation|contract|advertis|"
    r"officer|engineer|manager|scientist|teacher|\bPGT\b|\bTGT\b|developer|analyst|executive|assistant|"
    r"lecturer|professor|associate|fellow|trainee|intern\b|admit card|\bCBT\b|interview|"
    r"project (staff|associate|engineer|scientist)|apprentice", re.I)


REGIONS = {
    "Hyderabad": rx(r"hyderabad|secunderabad|telangana|gachibowli|kukatpally|\bTG\b"),
    "Bangalore": rx(r"bangalore|bengaluru|karnataka"),
    "Chennai": rx(r"chennai|tamil ?nadu|madras"),
    "Mumbai": rx(r"mumbai|navi mumbai|thane|bombay"),
    "NCR": rx(r"\bncr\b|delhi|noida|gurgaon|gurugram|faridabad|ghaziabad"),
}


def find_regions(blob, default=None):
    found = [name for name, pat in REGIONS.items() if pat.search(blob)]
    return found or ([default] if default else [])


NOT_A_JOB = re.compile(
    r"regulatory disclosures?|frequently asked|\bFAQs?\b|pay equivalence|tentative schedule|public sector banks|insurance companies|"
    r"financial institutions|door-?step|over \d+ lakhs?|know your|governing council|management structure|hon'?ble|school principals|"
    r"you are here|post your query|other functionaries|^advertisements?\b|^apply now|archives|^career opportunity|selection for pg|"
    r"web information manager|shortlist\w*|certification programmes?|development programmes?|professors? of practice|^registration \(click|^brief advertisement|^check latest updates|^lateral entry$|^crp (clerical|specialist)|view all|^other ongoing", re.I)


def public_item(link, category, cfg, default_region=None):
    """Generic (not personal) listing: any still-open, job-looking row."""
    blob = f"{link['text']} {link['context']}"
    if cfg["exclude"].search(blob) or not JOB_LIKE.search(blob) or len(link["text"]) < 12:
        return None
    if NOT_A_JOB.search(link["text"]):
        return None   # menu items, FAQs, schedules, about-us pages: not a vacancy
    status, closing = posting_status(blob, cfg["today"])
    if status in ("closed", "stale"):
        return None
    return {"closing": closing.isoformat() if closing else None, "exam": bool(cfg["exam"].search(blob)),
            "regions": find_regions(blob, default_region)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print personal matches, write nothing")
    ap.add_argument("--personal", action="store_true", help="also write NOTIFICATIONS.md for the fixed personal profile")
    args = ap.parse_args()

    cfg, sources = load_config()
    now = datetime.now(IST)
    today = now.date()
    cfg["today"] = today
    seen_path = ROOT / "seen.json"
    seen = json.loads(seen_path.read_text()) if seen_path.exists() else {}
    baseline = not seen
    live = set()
    jobs = {}
    dedupe = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda s: run_source(s, cfg), sources))

    failures = []
    for r in results:
        src = r["source"]
        if r["error"]:
            failures.append((src["name"], r["error"]))
            continue
        if r["note"]:
            failures.append((src["name"], f"fetched with {r['note']} (works, but certificate is broken)"))
        for link in r["links"]:
            h = hashlib.sha1(f"{link['url']}|{link['text']}".encode()).hexdigest()
            pub = public_item(link, src["category"], cfg, src.get("location"))
            if pub:
                first = seen[h]["first_seen"] if h in seen else today.isoformat()
                title = clean_title(link["text"]) or link["text"]
                dk = dedupe_key(title, src["name"])
                if dk in dedupe and (jobs[dedupe[dk]]["closing"] or not pub["closing"]):
                    continue                                   # same notice listed twice on the page: keep one
                if dk in dedupe:
                    del jobs[dedupe[dk]]                       # the new copy has a closing date, the old one didn't
                dedupe[dk] = h
                jobs[h] = {"title": title[:200], "context": link["context"][:400], "url": link["url"],
                           "source": src["name"], "category": src["category"], "first_seen": first, **pub}
                seen.setdefault(h, {"first_seen": first, "baseline": baseline, "source": src["name"],
                                    "category": src["category"], "text": link["text"], "url": link["url"],
                                    "tier": "listed", "score": 0, "flags": [], "matched": []})
            s = score_link(link, src["category"], cfg)
            if not s:
                continue
            if args.dry_run:
                print(f"[score={s['score']}] {src['name']}: {link['text'][:90]}\n"
                      f"        matched: {', '.join(s['matched'])}  flags: {s['flags']}")
            live.add(h)
            seen[h] = {**seen.get(h, {}), "first_seen": seen.get(h, {}).get("first_seen", today.isoformat()),
                       "baseline": seen.get(h, {}).get("baseline", baseline), "source": src["name"],
                       "category": src["category"], "text": link["text"], "url": link["url"], **s}

    prune = (today - timedelta(days=PRUNE_DAYS)).isoformat()
    seen = {h: v for h, v in seen.items() if v["first_seen"] >= prune}

    if args.dry_run:
        print(f"\n{len(jobs)} public listings, {len(live)} personal matches; {len(results)} sources, "
              f"{len(failures)} failed/noted:")
        for n, why in failures:
            print(f"  - {n}: {why}")
        return 0

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    # A source that failed today (blocked, slow, down) keeps its last known openings, so one bad day does not erase them.
    errored = {r["source"]["name"] for r in results if r["error"]}
    prev_path = docs / "jobs.json"
    if errored and prev_path.exists():
        try:
            prev = json.loads(prev_path.read_text())["jobs"]
        except (ValueError, KeyError):
            prev = []
        keep_undated_after = (today - timedelta(days=7)).isoformat()
        kept = 0
        for j in prev:
            if j["source"] not in errored:
                continue
            still_open = j["closing"] >= today.isoformat() if j["closing"] else j["first_seen"] >= keep_undated_after
            key = hashlib.sha1(f"{j['url']}|{j['title']}".encode()).hexdigest()
            if still_open and key not in jobs:
                jobs[key] = {**j, "carried_over": True}
                kept += 1
        print(f"Kept {kept} earlier listings from {len(errored)} sources that failed today.", file=sys.stderr)
    (docs / "jobs.json").write_text(json.dumps({
        "generated": now.isoformat(timespec="minutes"),
        "sources_ok": len(results) - sum(1 for r in results if r["error"]),
        "sources_total": len(results),
        "failed": [{"source": n, "reason": why} for n, why in failures],
        "jobs": sorted(jobs.values(), key=lambda j: (j["closing"] or "9999", j["source"])),
    }, indent=1))
    seen_path.write_text(json.dumps(seen, indent=1, sort_keys=True))
    if args.personal:
        (ROOT / "NOTIFICATIONS.md").write_text(render([seen[h] for h in live], failures, today, now, baseline))
    print(f"Done: {len(jobs)} listings in docs/jobs.json, {len(failures)} failed/noted sources.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
