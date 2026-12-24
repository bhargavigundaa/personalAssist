# Job Match

A static page (`docs/index.html`) where anyone uploads a resume and sees which currently open
government/PSU/bank/school notices fit it. The resume is read in the browser and never uploaded.

- **Daily scrape:** GitHub Actions runs `notify.py` at 05:00 IST. It reads the pages in `sources.yaml`,
  keeps notices that look like jobs and are not past their closing date, and commits `docs/jobs.json`.
- **Matching:** done in the browser (`docs/index.html`): resume words are weighted against each notice's
  title and text, with boosts for teaching / tech / banking / AI background and seniority.
- **Host:** GitHub Pages, branch `main`, folder `/docs`.

## Run locally
    python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
    python notify.py             # writes docs/jobs.json
    python -m http.server -d docs 8000   # open http://localhost:8000

`python notify.py --dry-run` prints your personal matches (fixed profile in `keywords.yaml`);
`--personal` also writes a plain `NOTIFICATIONS.md` (git-ignored).

## Limits
JavaScript-rendered or bot-blocking pages show under "Pages that could not be read today".
`sources.yaml` entries marked TODO need a verified URL.
