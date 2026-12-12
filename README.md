# prior-auth-llm-extraction

Turns Plaque Psoriasis (PsO) **Prior Authorization policy PDFs** into structured data. For each
(policy, drug brand) pair it extracts **12 coverage parameters** (step therapy, reauthorization,
TB testing, specialist requirements, and more). It then computes a deterministic **0–100 Access
Score** that measures how hard the policy makes it for a patient to get the drug.

Built with **Llama 3.1 8B / 3.3 70B on Groq** for an internal GenAI hackathon.

**[Live results dashboard →](https://satwik2602.github.io/prior-auth-llm-extraction/)**

## How it works

```mermaid
flowchart LR
    A[PA policy PDFs] -->|PyMuPDF| B[Parsed text]
    B -->|adaptive brand-aware chunking| C[Llama 3.1 8B<br/>12-field extraction]
    C --> D{Quality score<br/>≥ threshold?}
    D -- yes --> F[Cleanup + business rules]
    D -- no --> E[Llama 3.3 70B<br/>re-extraction]
    E -->|keep only if better| F
    F --> G[Access Score 0–100]
    G --> H[result.csv / .xlsx]
```

1. **Parse.** PyMuPDF extracts the text of each PDF.
2. **Extract (8B).** Llama 3.1 8B fills a strict 12-field schema. It works from a policy-context
   window that is chunked around the brand being extracted, plus a static *reflexion* prefix of
   verified failure cases.
3. **Cascade (70B).** Rows with a low internal-consistency score are re-extracted with Llama 3.3
   70B. The 70B result replaces the 8B one only if it scores higher, so the cascade never makes a
   row worse.
4. **Score.** A pure-Python additive credit model turns the 12 parameters into an Access Score.
   It is fully reproducible and makes no LLM call. See [docs/access-score.md](docs/access-score.md).

## Quickstart

```bash
git clone https://github.com/Satwik2602/prior-auth-llm-extraction.git
cd prior-auth-llm-extraction
pip install -r requirements.txt

export GROQ_API_KEY=...         # see .env.example
# put the policy PDFs in data/pdfs/ (see data/README.md)

python src/pipeline.py --pdf-dir data/pdfs --input-csv examples/input.csv --output result.csv
```

`--input-csv` takes one row per extraction, with `Filename,Brand` columns. Add `--dry-run N` to
process only the first N rows.

> On Groq's free tier a single 8B request is capped at about 6,000 tokens. Rows that exceed this
> are escalated to 70B automatically.

## Results

[`examples/result.xlsx`](examples/result.xlsx) holds the final output: **79 rows** covering
**70 policies** and **15 brands**. The raw Access Score has a mean of **61** and ranges from 24 to 93.

Extracted parameters:
Age · Step therapy requirements (policy text) · Number of steps through brands ·
Number of steps through generics · Step through phototherapy · TB test required ·
Quantity limits · Specialist types · Initial authorization duration ·
Reauthorization required · Reauthorization duration · Reauthorization requirements (policy text)

## Repository layout

```
├── src/pipeline.py        # end-to-end pipeline (single file, CLI)
├── tests/test_scoring.py  # offline check of the Access Score logic
├── docs/
│   ├── access-score.md    # scoring framework and rationale
│   └── index.html         # standalone results dashboard (GitHub Pages)
├── examples/
│   ├── input.csv          # Filename,Brand pairs used for the results
│   └── result.xlsx        # final output
└── data/                  # policy PDFs go here (not committed)
```

## Tests

```bash
python tests/test_scoring.py
```

## Data

The source PA policy PDFs belong to their payers and are **not redistributed** here. Put your own
copies in `data/pdfs/`. The parsed-text and LLM-response caches the pipeline writes are ignored by git.

## License

[MIT](LICENSE)
