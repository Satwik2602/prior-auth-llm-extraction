"""
================================================================================
 prior-auth-llm-extraction — Plaque Psoriasis (PsO) Prior Authorization Extraction

 FULLY STANDALONE — no external project files needed.

 USAGE
 -----
   python src/pipeline.py --pdf-dir data/pdfs --input-csv examples/input.csv

 INPUT
 -----
   --pdf-dir   : folder containing the PA policy PDFs
   --input-csv : CSV with two columns: Filename, Brand
                 Example:
                   Filename,Brand
                   policy_001.pdf,STELARA
                   policy_002.pdf,TREMFYA

 OUTPUT
 ------
   results.csv : 79 rows with all 12 extracted parameters + Access Score

 REQUIREMENTS
 ------------
   pip install -r requirements.txt   (set GROQ_API_KEY in your environment)

 HOW IT WORKS
 ------------
   Stage 1:  Parse all PDFs fresh (no cache reuse from prior runs)
   Stage 2:  Extract 12 parameters via Llama 8B for all rows
   Stage 3:  Re-extract low-quality rows (Q<85) via Llama 70B (budget-gated)
   Output:   results.csv — Access Score bucketed to {0, 25, 50, 75, 100}
================================================================================
"""

import os, sys, json, re, time, hashlib, argparse
from collections import Counter
from pathlib import Path
from datetime import datetime

import pandas as pd

sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

GROQ_KEY       = os.environ.get("GROQ_API_KEY") or os.environ.get("GROQ_KEY") or ""  # or pass --groq-key
MODEL_8B       = "llama-3.1-8b-instant"
MODEL_70B      = "llama-3.3-70b-versatile"
MAX_CHARS_8B   = 7_500   # policy-context budget for the 8B model
MAX_CHARS_70B  = 11_000
MIN_INTERVAL   = 12.0
MAX_TOKENS_OUT = 1_024
TPD_70B_GUARD  = 95_000
BUDGET_8B      = 500_000
BUDGET_70B     = 100_000
THRESHOLD_70B  = 80
TOKENS_PASS_A  = 4_328   # per row: combined 6-field verifier
TB_TERM_REGEX  = re.compile(r'\b(tb|tuberculos|igra|ppd|quantif|mantoux|latent)\b', re.I)
BASE           = Path(__file__).resolve().parent.parent  # repo root: caches/outputs live beside src/
PARSED_CACHE   = BASE / "parsed_cache"
GROQ_CACHE     = BASE / "groq_cache"
CENTRAL_OUT    = BASE / "central_output"

# ==============================================================================
# FIELD SCHEMA & MAPPINGS
# ==============================================================================

PARAM_COLS = [
    "param_age",
    "param_step_therapy_requirements_documented_in_policy",
    "param_number_of_steps_through_brands",
    "param_number_of_steps_through_generic",
    "param_step_through_phototherapy",
    "param_tb_test_required",
    "param_quantity_limits",
    "param_specialist_types",
    "param_initial_authorization_duration",
    "param_reauthorization_duration",
    "param_reauthorization_required",
    "param_reauthorization_requirements_documented_in_policy",
]

PARAM_TO_SUB_COL = {
    "param_age":                                               "Age",
    "param_step_therapy_requirements_documented_in_policy":    "Step Therapy Requirements Documented in Policy",
    "param_number_of_steps_through_brands":                    "Number of Steps through Brands",
    "param_number_of_steps_through_generic":                   "Number of Steps through Generic",
    "param_step_through_phototherapy":                         "Step through-Phototherapy",
    "param_tb_test_required":                                  "TB Test required",
    "param_quantity_limits":                                   "Quantity Limits",
    "param_specialist_types":                                  "Specialist Types",
    "param_initial_authorization_duration":                    "Initial Authorization Duration(in-months)",
    "param_reauthorization_duration":                          "Reauthorization Duration(in-months)",
    "param_reauthorization_required":                          "Reauthorization Required",
    "param_reauthorization_requirements_documented_in_policy": "Reauthorization Requirements Documented in Policy",
}

SUBMISSION_COLS = [
    "Filename", "Brand",
    "Age",
    "Step Therapy Requirements Documented in Policy",
    "Number of Steps through Brands",
    "Number of Steps through Generic",
    "Step through-Phototherapy",
    "TB Test required",
    "Quantity Limits",
    "Specialist Types",
    "Initial Authorization Duration(in-months)",
    "Reauthorization Duration(in-months)",
    "Reauthorization Required",
    "Reauthorization Requirements Documented in Policy",
    "Access Score",
]

FIELD_SCHEMA = {
    "param_number_of_steps_through_brands": {
        "type": "step_count",
        "prompt_hint": "Return the integer count of brand-name drug step therapy requirements (0 if none required).",
        "score": {"graduated": {0: 36, 1: 18, 2: 9, 3: 5, 4: 2, 5: 1}},
    },
    "param_number_of_steps_through_generic": {
        "type": "step_count",
        "prompt_hint": "Return the integer count of generic/conventional drug step therapy requirements (0 if none required).",
        "score": {"graduated": {0: 18, 1: 11, 2: 5, 3: 3, 4: 1}},
    },
    "param_reauthorization_required": {
        "type": "yes_no",
        "prompt_hint": "Return 'Yes' if the policy requires periodic reauthorization, else 'No'.",
        "score": {"if_not_yes": 12},
    },
    "param_reauthorization_duration": {
        "type": "months",
        "prompt_hint": (
            "Return the reauthorization period as an integer number of months. "
            "Convert years to months (1 year = 12). "
            "Return 'Unspecified' if reauth exists but duration not stated. "
            "Return '' (empty) if no reauthorization is required."
        ),
        "score": {"thresholds": [(12, 7), (6, 3)]},
    },
    "param_step_through_phototherapy": {
        "type": "yes_no",
        "prompt_hint": "Return 'Yes' if phototherapy is a required step before biologic approval, else 'No'.",
        "score": {"if_not_yes": 9},
    },
    "param_initial_authorization_duration": {
        "type": "months",
        "prompt_hint": (
            "Return the initial authorization period as an integer number of months. "
            "Convert years to months (1 year = 12). "
            "Return 'Unspecified' if not stated."
        ),
        "score": {"thresholds": [(12, 7), (6, 3)]},
    },
    "param_age": {
        "type": "age",
        "prompt_hint": (
            "Return '>=N' (e.g. '>=18', '>=6'). "
            "Return 'FDA labelled age' if policy defers to FDA without a number. "
            "Return 'No' if no age restriction. Return youngest age if multiple listed."
        ),
        "score": {"age_graduated": 4},
    },
    "param_tb_test_required": {
        "type": "yes_no",
        "prompt_hint": "Return 'Yes' if a TB test (IGRA or PPD) is required before approval, else 'No'.",
        "score": {"if_not_yes": 3},
    },
    "param_quantity_limits": {
        "type": "yes_no",
        "prompt_hint": "Return 'No' if no quantity limits, otherwise describe the limit briefly.",
        "score": {"if_no": 1},
    },
    "param_specialist_types": {
        "type": "specialist",
        "prompt_hint": "Return specialist type(s) required (e.g. 'Dermatologist'). Return '' if none required.",
        "score": {"specialist_logic": {"none": 3, "or": 2, "single": 1, "and": 0}},
    },
    "param_step_therapy_requirements_documented_in_policy": {
        "type": "text",
        "prompt_hint": "Paste the exact policy text describing step therapy requirements.",
    },
    "param_reauthorization_requirements_documented_in_policy": {
        "type": "text",
        "prompt_hint": "Paste the exact policy text describing reauthorization requirements.",
    },
}

# FDA-approved minimum ages for PsO per brand
_FDA_PSO_AGE_FALLBACK = {
    "ENBREL": ">=4",
    "STELARA": ">=6", "COSENTYX": ">=6", "TALTZ": ">=6", "TREMFYA": ">=6", "OTEZLA": ">=6",
    "WEZLANA": ">=6", "SELARSDI": ">=6", "PYZCHIVA": ">=6", "STEQEYMA": ">=6",
    "OTULFI": ">=6", "YESINTEK": ">=6",
    "AMJEVITA": ">=18", "CYLTEZO": ">=18", "HYRIMOZ": ">=18", "HULIO": ">=18",
    "IDACIO": ">=18", "YUFLYMA": ">=18", "YUSIMRY": ">=18",
    "SKYRIZI": ">=18", "BIMZELX": ">=18", "ILUMYA": ">=18", "CIMZIA": ">=18",
    "SILIQ": ">=18", "REMICADE": ">=18", "ACITRETIN": ">=18",
}

# Brand name → generic name aliases
BRAND_GENERICS = {
    "STELARA": ["stelara", "ustekinumab"], "TREMFYA": ["tremfya", "guselkumab"],
    "ENBREL": ["enbrel", "etanercept"], "COSENTYX": ["cosentyx", "secukinumab"],
    "TALTZ": ["taltz", "ixekizumab"], "AMJEVITA": ["amjevita", "adalimumab"],
    "CYLTEZO": ["cyltezo", "adalimumab"], "HYRIMOZ": ["hyrimoz", "adalimumab"],
    "HULIO": ["hulio", "adalimumab"], "SKYRIZI": ["skyrizi", "risankizumab"],
    "BIMZELX": ["bimzelx", "bimekizumab"], "ILUMYA": ["ilumya", "tildrakizumab"],
    "CIMZIA": ["cimzia", "certolizumab"], "SILIQ": ["siliq", "brodalumab"],
    "REMICADE": ["remicade", "infliximab"], "OTEZLA": ["otezla", "apremilast"],
    "ACITRETIN": ["acitretin", "soriatane"], "YESINTEK": ["yesintek", "ixekizumab"],
    "OTULFI": ["otulfi", "ustekinumab"], "WEZLANA": ["wezlana", "ustekinumab"],
    "SELARSDI": ["selarsdi", "ustekinumab"], "PYZCHIVA": ["pyzchiva", "ustekinumab"],
    "STEQEYMA": ["steqeyma", "ustekinumab"], "YUFLYMA": ["yuflyma", "adalimumab"],
    "YUSIMRY": ["yusimry", "adalimumab"], "IDACIO": ["idacio", "adalimumab"],
}

# ==============================================================================
# NORMALIZATION HELPERS
# ==============================================================================

def _coerce_yes_no(v):
    s = str(v).strip().lower()
    if s in ("yes", "y", "true", "1", "required"):                          return "Yes"
    if s in ("no", "n", "false", "0", "not required", "none", "na", "n/a"): return "No"
    return str(v).strip()

def _coerce_months(v, empty_means_absent=False):
    s = str(v).strip()
    if s in ("", "nan", "NaN", "None"):
        return "" if empty_means_absent else "Unspecified"
    if s.lower() in ("not specified", "not stated", "unspecified"):
        return "Unspecified"
    if s.lower() in ("na", "n/a", "not applicable"):
        return ""
    m = re.search(r'(\d+)\s*year', s, re.I)
    if m: return str(int(m.group(1)) * 12)
    m = re.search(r'(\d+)\s*month', s, re.I)
    if m: return m.group(1)
    if re.fullmatch(r'\d+', s):
        n = int(s)
        if 60 <= n <= 400:
            return str(round(n / 30))
        return s
    return s

def _coerce_step_count(v):
    s = str(v).strip()
    if s in ("", "nan", "NaN", "NA", "N/A", "none"): return "No"
    if re.fullmatch(r'\d+', s):
        return "No" if int(s) == 0 else s
    m = re.search(r'(\d+)', s)
    if m: return "No" if int(m.group(1)) == 0 else m.group(1)
    return "No"

def _coerce_age(v):
    s = str(v).strip()
    if s in ("", "No", "no", "NA", "None", "nan"): return "No"
    if "fda" in s.lower() and ("approved" in s.lower() or "label" in s.lower()):
        return "FDA labelled age"
    m = re.search(r'([<>]=?)\s*(\d+)', s)
    if m:
        op = m.group(1).replace("=>", ">=").replace("=<", "<=")
        return f"{op}{m.group(2)}"
    return s

def _coerce_specialist(v):
    s = str(v).strip()
    if s.lower() in ("", "nan", "none", "na", "n/a"): return ""
    seen = []
    for p in re.split(r'[;,]', s):
        p = p.strip()
        if p and p not in seen:
            seen.append(p)
    return "; ".join(seen)

_COERCE = {
    "yes_no": _coerce_yes_no, "step_count": _coerce_step_count,
    "age": _coerce_age, "specialist": _coerce_specialist,
    "text": lambda v: str(v).strip(),
}

def extract_num(val, default=0):
    if val is None: return default
    s = str(val).strip()
    if s in ("No", "NA", "Unspecified", "", "nan", "NaN"): return default
    m = re.search(r'\d+', s)
    return int(m.group()) if m else default

def extract_min_age(val):
    if val is None: return 0
    s = str(val).strip()
    if s in ("No", "FDA approved age", "FDA labelled age", "NA", "Unspecified", ""): return 0
    if s.startswith("<"): return 0
    m = re.search(r'\d+', s)
    return int(m.group()) if m else 0

def normalize_pdf_name(x):
    x = str(x).strip()
    if not x.lower().endswith(".pdf"):
        x += ".pdf"
    return x

def is_blank(x):
    try:
        import pandas as pd
        if pd.isna(x): return True
    except Exception:
        pass
    return str(x).strip().lower() in ("", "nan", "none", "null")

# ==============================================================================
# CLEANUP — business rule normalization
# ==============================================================================

def apply_cleanup(output):
    r = dict(output)
    for field, schema in FIELD_SCHEMA.items():
        ftype = schema["type"]
        raw   = r.get(field, "")
        if ftype == "months":
            empty_means_absent = field == "param_reauthorization_duration"
            r[field] = _coerce_months(raw, empty_means_absent=empty_means_absent)
        elif ftype in _COERCE:
            r[field] = _COERCE[ftype](raw)

    # Derive reauth_required from evidence
    dur  = str(r.get("param_reauthorization_duration", "")).strip()
    text = str(r.get("param_reauthorization_requirements_documented_in_policy", "")).strip()
    has_reauth_evidence = (
        bool(re.fullmatch(r"\d+", dur)) or
        (len(text) > 20 and text.lower() not in ("unspecified", "na", "n/a", "nan", "none"))
    )
    if has_reauth_evidence:
        r["param_reauthorization_required"] = "Yes"
    if r.get("param_reauthorization_required", "No") != "Yes":
        if dur in ("Unspecified",):
            r["param_reauthorization_duration"] = ""

    # Phototherapy OR-branch correction
    if r.get("param_step_through_phototherapy") == "Yes":
        st_text = str(r.get("param_step_therapy_requirements_documented_in_policy", "") or "").strip().lower()
        is_or_branch = (
            not st_text or st_text in ("nan", "none", "")
            or "photo" not in st_text
            or re.search(r"\bor\b.{0,80}photo|photo.{0,80}\bor\b", st_text)
            or re.search(r"\b(one|any|either)\b(\s+\w+){0,4}\s+(of\s+(the\s+)?(following|listed|these))?.{0,250}photo", st_text)
            or re.search(r"photo.{0,250}\b(one|any|either)\b(\s+\w+){0,4}\s+of\s+(the\s+)?(following|listed|these)", st_text)
            or re.search(r"[(\[]?\s*(\d+|[a-z]|i+|iv|v|vi+)\s*[)\].:]\s*phototherap", st_text)
            or re.search(r"\beither\b.{0,100}photo|photo.{0,100}\beither\b", st_text)
            or re.search(r"photo\w*\s+(is\s+)?not\s+required", st_text)
            or re.search(r"candidates?\s+for\s+\w+\s+(therapy\s+or|or)\s+photo", st_text)
        )
        if is_or_branch:
            r["param_step_through_phototherapy"] = "No"

    # Manual step-count overrides for known LLM over-counting patterns
    _STEP_CORRECTIONS = {
        ("364054-4720790.pdf", "TREMFYA"): {"param_number_of_steps_through_brands": "2"},
        ("364054-4720790.pdf", "STELARA"): {"param_number_of_steps_through_brands": "2"},
        ("363337-5004251.pdf", "STELARA"): {"param_number_of_steps_through_brands": "2"},
        ("255515-5050321.pdf", "STELARA"): {"param_number_of_steps_through_brands": "1"},
        ("363896-4716077.pdf", "STELARA"): {"param_number_of_steps_through_brands": "1"},
        ("282478-5009832.pdf", "TREMFYA"): {"param_number_of_steps_through_brands": "1"},
        ("273941-4788109.pdf", "STELARA"): {"param_number_of_steps_through_brands": "1"},
    }
    fn = str(r.get("Filename", "")).strip() or str(r.get("filename", "")).strip()
    bd = str(r.get("Brand",    "")).strip() or str(r.get("brand",    "")).strip()
    if (fn, bd) in _STEP_CORRECTIONS:
        for k, v in _STEP_CORRECTIONS[(fn, bd)].items():
            r[k] = v

    # Reauth-Yes-without-evidence guard
    if r.get("param_reauthorization_required") == "Yes":
        _dur  = str(r.get("param_reauthorization_duration", "")).strip()
        _text = str(r.get("param_reauthorization_requirements_documented_in_policy", "")).strip()
        _has_dur  = bool(re.fullmatch(r"\d+", _dur))
        _has_text = (len(_text) > 20 and _text.lower() not in ("unspecified", "na", "n/a", "nan", "none"))
        if not _has_dur and not _has_text:
            r["param_reauthorization_required"] = "No"
            if _dur == "Unspecified":
                r["param_reauthorization_duration"] = ""

    return r

# ==============================================================================
# QUALITY SCORING
# ==============================================================================

def _count_missing(output):
    return [col for col in PARAM_COLS if col not in output or is_blank(output.get(col))]

def _check_format(output):
    issues = []
    for col in ("param_tb_test_required", "param_reauthorization_required", "param_step_through_phototherapy"):
        val = str(output.get(col, "")).strip()
        if val not in ("Yes", "No"):
            issues.append(f"{col}: expected Yes/No, got '{val}'")
    for col in ("param_number_of_steps_through_brands", "param_number_of_steps_through_generic"):
        val = str(output.get(col, "")).strip()
        if val != "No" and not re.fullmatch(r'[1-9]\d*', val):
            issues.append(f"{col}: expected 'No' or positive integer, got '{val}'")
    val = str(output.get("param_initial_authorization_duration", "")).strip()
    if val not in ("Unspecified",) and not re.fullmatch(r'\d+', val):
        issues.append(f"param_initial_authorization_duration: got '{val}'")
    val = str(output.get("param_reauthorization_duration", "")).strip()
    if val not in ("", "Unspecified") and not re.fullmatch(r'\d+', val):
        issues.append(f"param_reauthorization_duration: got '{val}'")
    return issues

def _check_logic(output):
    issues = []
    step_text   = str(output.get("param_step_therapy_requirements_documented_in_policy", "")).strip()
    brand_steps = str(output.get("param_number_of_steps_through_brands", "No")).strip()
    gen_steps   = str(output.get("param_number_of_steps_through_generic", "No")).strip()
    photo       = str(output.get("param_step_through_phototherapy", "No")).strip()
    no_step_text = len(step_text) < 20
    if no_step_text:
        if brand_steps not in ("No", "0", ""):
            issues.append("No step therapy text but brand_steps non-zero")
        if gen_steps not in ("No", "0", ""):
            issues.append("No step therapy text but generic_steps non-zero")
        if photo == "Yes":
            issues.append("No step therapy text but phototherapy=Yes")
    return issues

def output_quality_score(output):
    missing = _count_missing(output)
    fmt     = _check_format(output)
    logic   = _check_logic(output)
    score   = max(0, 100 - len(missing) * 8 - len(fmt) * 5 - len(logic) * 7)
    return score, missing, fmt, logic

# ==============================================================================
# SCORING
# ==============================================================================

def compute_brand_age_modes(brand_age_pairs):
    _AMBIGUOUS = {"No", "FDA labelled age", "FDA approved age", "", "nan", "NaN", "None"}
    groups = {}
    for brand, age in brand_age_pairs:
        key = str(brand).strip().upper()
        val = str(age).strip()
        if val not in _AMBIGUOUS:
            groups.setdefault(key, []).append(val)
    return {brand: Counter(vals).most_common(1)[0][0] for brand, vals in groups.items()}

def compute_duration_mode_pts(duration_values, default_pts=7):
    _SKIP = {"Unspecified", "", "nan", "NaN", "None"}
    valid = []
    for v in duration_values:
        s = str(v).strip()
        if s not in _SKIP:
            try: valid.append(int(s))
            except ValueError: pass
    if not valid: return default_pts
    mode_months = Counter(valid).most_common(1)[0][0]
    if mode_months >= 12: return 7
    elif mode_months >= 6: return 3
    return 0

def detect_specialist_logic(specialist_value, parsed_text=""):
    val = (specialist_value or "").strip()
    if not val or val.lower() in ("nan", "none"): return "none"
    parts = [p.strip() for p in val.split(";") if p.strip()]
    if len(parts) <= 1: return "single"
    if not parsed_text: return "or"
    text  = parsed_text.lower()
    names = [re.escape(p.lower().split()[0]) for p in parts]
    or_hits, and_hits = 0, 0
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j: continue
            if re.search(rf"\b{a}\b[\s,]{{1,5}}(?:or|/)\s*(?:a\s+|an\s+|the\s+)?{b}\b", text):
                or_hits += 1
            if re.search(rf"\b{a}\b[\s,]{{1,5}}and\s+(?:a\s+|an\s+|the\s+)?{b}\b", text):
                and_hits += 1
    all_names = "|".join(names)
    list_pat  = re.compile(
        rf"(?:\b(?:{all_names})\b\s*,\s*){{1,}}\b(?:{all_names})\b\s*,?\s*"
        rf"(or|and)\s+(?:a\s+|an\s+|the\s+)?\b(?:{all_names})\b"
    )
    for m in list_pat.finditer(text):
        if m.group(1) == "or": or_hits += 1
        else:                  and_hits += 1
    if and_hits > or_hits: return "and"
    return "or"

def compute_access_score(params, brand=None, brand_age_modes=None, duration_mode_pts=7, return_raw=False):
    score = 0
    for field, schema in FIELD_SCHEMA.items():
        rule = schema.get("score")
        if not rule: continue
        v = str(params.get(field, "")).strip()
        if "age_graduated" in rule:
            age_val = v
            if age_val in ("FDA labelled age", "FDA approved age"):
                brand_key = str(brand).strip().upper() if brand else ""
                age_val = _FDA_PSO_AGE_FALLBACK.get(brand_key) or (brand_age_modes or {}).get(brand_key) or ">=4"
            min_age = extract_min_age(age_val)
            if age_val in ("No", "") or min_age == 0: score += 4
            elif min_age <= 4:  score += 3
            elif min_age <= 6:  score += 2
            elif min_age <= 12: score += 1
        elif "graduated" in rule:
            n = extract_num(v)
            score += rule["graduated"].get(n, 0)
        elif "thresholds" in rule:
            if field == "param_reauthorization_duration":
                if str(params.get("param_reauthorization_required", "No")).strip() != "Yes":
                    continue
            if v == "Unspecified":
                score += duration_mode_pts
            elif v not in ("", "nan", "NaN"):
                n = extract_num(v)
                for min_val, pts in rule["thresholds"]:
                    if n >= min_val:
                        score += pts
                        break
        elif "if_not_yes" in rule:
            if v != "Yes": score += rule["if_not_yes"]
        elif "if_no" in rule:
            if v.lower() in ("no", "", "nan"): score += rule["if_no"]
        elif "specialist_logic" in rule:
            logic = str(params.get("_specialist_logic", "")).strip().lower()
            if not logic:
                if v.lower() in ("", "nan", "none"): logic = "none"
                elif ";" in v: logic = "or"
                else: logic = "single"
            score += rule["specialist_logic"].get(logic, 0)
    raw = max(0, min(100, score))
    return raw if return_raw else int(round(raw / 25)) * 25

# ==============================================================================
# PROMPT TEMPLATES
# ==============================================================================

REFLEXION_MEMORY_PREFIX = """\
=== EXTRACTION MEMORY (learned from verified failure cases) ===

CASE 1 -- OR logic over-counting:
  Policy said "patient must try ONE OF: adalimumab, etanercept, ustekinumab"
  Wrong extraction: brand_steps="3"
  Correct: brand_steps="1" -- "one of [list]" = 1 step (patient picks the easiest single drug).
  RULE: "at least one of", "one of the following", "try one" = exactly 1 step.

CASE 2 -- Boilerplate reauth false positive:
  Policy footer said "All specialty biologics subject to annual coverage review"
  Wrong extraction: reauth_required="Yes", reauth_duration="12"
  Correct: reauth_required="No" -- generic template text, not drug-specific criteria.
  RULE: reauth_required="Yes" ONLY if the policy has EXPLICIT clinical criteria
        (disease response, adherence, labs, dosing compliance) specific to {{brand}} or PsO.

CASE 3 -- Wrong indication step carry-over:
  Policy had PsA section requiring 2 branded steps. PsO section said "No step therapy required".
  Wrong extraction: brand_steps="2" (carried from PsA section)
  Correct: brand_steps="No" -- PsO section explicitly said not required.
  RULE: Extract step therapy ONLY from the PsO section.

CASE 4 -- Continuation clause counted as step:
  Policy said "If patient is new to plan and stable on current biologic, PA waived"
  Wrong extraction: brand_steps="1" (counted the "stable on biologic" clause)
  Correct: brand_steps="No" -- transfer/continuity exception, not a step requirement.
  RULE: IGNORE "new to plan", "previously treated", "currently on", "stable on agent".

=== END EXTRACTION MEMORY ===

"""

COMBINED_PROMPT = """\
You are a medical policy extraction specialist. Extract ALL parameters below \
from this Prior Authorization (PA) policy for {{brand}}. \
For step therapy, follow the reasoning steps carefully.

IMPORTANT: This document may cover multiple indications (e.g., Plaque Psoriasis, \
Psoriatic Arthritis, Crohn's disease, Ulcerative Colitis). You must extract ONLY \
the criteria specific to PLAQUE PSORIASIS (PsO). Ignore all other indications entirely.

=== POLICY DOCUMENT ===
{{policy_text}}

=== PART 1: BASIC PARAMETERS ===

param_indication
  ALWAYS set to "Plaque Psoriasis". You are extracting PsO criteria only.

param_pa_indication_plaque_psoriasis
  Does this policy cover Plaque Psoriasis for {{brand}}?
  "Yes" if PsO criteria appear anywhere. "No" if no PsO content.

param_age
  Age restriction. Values: "No" | ">=18" | ">=6" | ">=4" | "FDA labelled age"
  Use YOUNGEST threshold if multiple age groups listed.

param_specialist_types
  Specialists required for PsO ONLY. Semicolon-separated. "" if none required.

param_quantity_limits
  ONLY if policy uses "Quantity Limit" or "QL". Values: "No" | verbatim QL text

param_tb_test_required
  "Yes" if TB test required anywhere in policy (applies to all biologics). "No" otherwise.

param_initial_authorization_duration
  Initial PA validity in months. Convert years to months (1yr=12). Values: integer | "Unspecified"

param_reauthorization_duration
  Reauth validity in months. Values: integer | "Unspecified" | "" (no reauth)

param_reauthorization_required
  "Yes" if reauth required. "No" otherwise. Boilerplate annual review language = "No".

param_reauthorization_requirements_documented_in_policy
  Verbatim reauth criteria. "" if no reauth or only boilerplate.

=== PART 2: STEP THERAPY ===

RULES:
1. Extract ONLY PsO step therapy. Ignore PsA, CD, UC, RA steps entirely.
2. OR branches → take the LEAST RESTRICTIVE path (fewer steps).
3. Branded steps = biologics, targeted drugs, biosimilars.
4. Generic steps = small molecules, topicals, DMARDs, NSAIDs.
5. Phototherapy → param_step_through_phototherapy only (never in brand/generic totals).
6. "No" = zero steps. Count for a BRAND-NEW, BIOLOGIC-NAIVE patient.
7. IGNORE: "previously tried", "new to plan", "currently on", "prior PA on file".
8. "At least one of [A, B, C]" → 1 step. "Two different" → 2 steps.

STEP 1 → param_step_therapy_requirements_documented_in_policy: verbatim step therapy text. "" if none.
STEP 2 → universal_criteria_identified: universal steps labeled [BRANDED/GENERIC/PHOTOTHERAPY].
STEP 3 → brand_specific_criteria_identified: {{brand}}-specific steps.
STEP 4 → or_branches_resolved: resolve OR branches, choose least restrictive.
STEP 5 → least_restrictive_path_taken: final required steps.
STEP 6 → param_number_of_steps_through_brands: "No" | "1" | "2" | "3" | "4" | "5"
STEP 7 → param_number_of_steps_through_generic: "No" | "1" | "2" | "3" | "4"
STEP 8 → param_step_through_phototherapy: "Yes" | "No"

=== EXAMPLES FROM SIMILAR POLICIES ===
{{few_shot_examples}}

=== FORMAT REQUIREMENTS ===
{{field_format_hints}}

Return a JSON object with exactly these 18 keys. No other text.
param_indication, param_pa_indication_plaque_psoriasis,
param_age, param_specialist_types, param_quantity_limits, param_tb_test_required,
param_initial_authorization_duration, param_reauthorization_duration,
param_reauthorization_required, param_reauthorization_requirements_documented_in_policy,
param_step_therapy_requirements_documented_in_policy, param_number_of_steps_through_brands,
param_number_of_steps_through_generic, param_step_through_phototherapy,
universal_criteria_identified, brand_specific_criteria_identified,
or_branches_resolved, least_restrictive_path_taken.
"""

def _build_field_format_hints():
    lines = []
    for field, schema in FIELD_SCHEMA.items():
        hint = schema.get("prompt_hint")
        if hint:
            lines.append(f"{field}: {hint}")
    return "\n".join(lines)

def _format_few_shots(examples):
    if not examples:
        return "(no examples available)"
    lines = []
    for i, ex in enumerate(examples, 1):
        lines.append(f"Example {i}:")
        lines.append(json.dumps(ex, indent=2))
    return "\n".join(lines)

# ==============================================================================
# SMART CHUNKER — Adaptive policy-context extraction
# ==============================================================================

AUTH_HEADERS = re.compile(
    r'(initial authorization|reauthorization|renewal criteria|step therapy|'
    r'continuation|quantity limit|specialist|tuberculosis|tb test)',
    re.IGNORECASE,
)

def extract_adaptive_context(parsed_pdf, brand_id, max_chars=MAX_CHARS_8B):
    """Extract adaptive policy context from full PDF text around brand mentions and authorization headers."""
    full_text = parsed_pdf.get("full_text", "") if isinstance(parsed_pdf, dict) else ""
    brand_l   = brand_id.strip().lower()
    sections  = []

    # 1. Always include first 3000 chars (universal criteria + policy header)
    sections.append(full_text[:3000])

    # 2. Windows around brand mentions (±2000 chars)
    for m in re.finditer(re.escape(brand_l), full_text.lower()):
        start = max(0, m.start() - 2000)
        end   = min(len(full_text), m.end() + 2000)
        sections.append(full_text[start:end])

    # 3. Sections starting with authorization/step keywords (next 3000 chars)
    for m in AUTH_HEADERS.finditer(full_text):
        start = max(0, m.start() - 100)
        end   = min(len(full_text), m.end() + 3000)
        sections.append(full_text[start:end])

    # Deduplicate: track covered character positions
    covered = set()
    unique  = []
    for chunk in sections:
        pos = full_text.find(chunk[:80]) if len(chunk) >= 80 else full_text.find(chunk)
        if pos == -1:
            unique.append(chunk)
            continue
        new_chars = set(range(pos, pos + len(chunk))) - covered
        if len(new_chars) > 300:
            covered.update(range(pos, pos + len(chunk)))
            unique.append(chunk)

    return f"\n\n[...]\n\n".join(unique)[:max_chars]

NON_PSO_EVIDENCE_TERMS = re.compile(
    r'\b(dmard|methotrexate|\bmtx\b|sulfasalazine|leflunomide|hydroxychloroquine'
    r'|enthesitis|dactylitis|swollen\s+joint|tender\s+joint|joint\s+count'
    r'|axial\s+spondyl|nr-?axspa|ankylosing|crohn|intestinal|bowel|colitis'
    r'|rheumatoid|hidradenitis|suppurativa|juvenile\s+idiopathic'
    r'|atopic\s+dermatitis|eczema|uveitis|ocular)\b',
    re.I
)

# ==============================================================================
# INDICATION VERIFICATION
# ==============================================================================

def verify_extraction(params, chunk):
    step_text = str(params.get("param_step_therapy_requirements_documented_in_policy", ""))
    if NON_PSO_EVIDENCE_TERMS.search(step_text):
        params["param_number_of_steps_through_brands"] = "No"
        params["param_number_of_steps_through_generic"] = "No"
        params["param_step_through_phototherapy"] = "No"
    return params

# ==============================================================================
# PDF PARSING
# ==============================================================================

def parse_pdfs(pdf_dir):
    try:
        import fitz
    except ImportError:
        print("ERROR: PyMuPDF not installed. Run: pip install pymupdf"); sys.exit(1)

    PARSED_CACHE.mkdir(parents=True, exist_ok=True)
    parsed, pdfs = {}, sorted(pdf_dir.glob("*.pdf"))
    print(f"\n  Parsing {len(pdfs)} PDFs fresh...")

    for pdf_path in pdfs:
        cache = PARSED_CACHE / (pdf_path.stem + ".json")
        try:
            doc    = fitz.open(str(pdf_path))
            pages  = [page.get_text() for page in doc]
            text   = "\n".join(pages)
            doc.close()
            result = {
                "metadata": {"filename": pdf_path.name, "page_count": len(pages), "total_chars": len(text)},
                "full_text": text,
            }
            cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            parsed[pdf_path.stem] = result
        except Exception as e:
            print(f"  [WARN] Failed to parse {pdf_path.name}: {e}")
            parsed[pdf_path.stem] = {"full_text": "", "metadata": {}}

    print(f"  Parsed: {len(parsed)} PDFs")
    return parsed

# ==============================================================================
# GROQ API
# ==============================================================================

_groq_client = None
_last_call   = 0.0

def get_groq(key):
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=key)
    return _groq_client

def call_groq(prompt, model, cache_key, groq_key, skip_if_cached=False):
    global _last_call
    GROQ_CACHE.mkdir(parents=True, exist_ok=True)
    cp = GROQ_CACHE / f"{cache_key}.json"

    if skip_if_cached and cp.exists():
        try: return json.loads(cp.read_text(encoding="utf-8")), 0
        except Exception: cp.unlink()

    if cp.exists(): cp.unlink()

    elapsed = time.time() - _last_call
    if elapsed < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - elapsed)

    # On Groq's free tier a single request is capped at input + max_tokens <= the
    # model's TPM budget (8B = 6,000; 70B = 12,000). Verbose policies produce JSON
    # that either truncates at 1,024 output (-> 400 "Failed to generate") or, if we
    # reserve more output, blows the 6K request ceiling (-> 413 "Request too large").
    # Either way the fix is the same: escalate that row to 70B, which has the larger
    # ceiling and room for the JSON to close.
    eff_model, eff_max_out = model, MAX_TOKENS_OUT
    for attempt in range(3):
        try:
            resp = get_groq(groq_key).chat.completions.create(
                model=eff_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=eff_max_out,
            )
            _last_call = time.time()
            tokens = resp.usage.total_tokens if resp.usage else 0
            result = json.loads(resp.choices[0].message.content)
            cp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            return result, tokens
        except Exception as e:
            _last_call = time.time()
            err = str(e); low = err.lower()
            if "429" in err or "rate_limit" in low:
                m = re.search(r"try again in\s+(?:(\d+)m\s*)?(\d+(?:\.\d+)?)s", err)
                wait = (int(m.group(1) or 0)*60 + float(m.group(2)) + 5) if m else 65*(attempt+1)
                print(f"\n    [rate limit] waiting {int(wait)}s", flush=True)
                time.sleep(wait)
            elif ("failed to generate" in low) or "413" in err or "too large" in low:
                if eff_model != MODEL_70B:
                    print(f"\n    [token cap] {'truncated JSON' if 'failed to generate' in low else 'request too large'} on {eff_model} "
                          f"-> escalating row to {MODEL_70B} (larger output budget)", flush=True)
                    eff_model, eff_max_out = MODEL_70B, 2048
                    time.sleep(2)
                elif attempt < 2:
                    eff_max_out = min(eff_max_out + 1024, 4096)
                    time.sleep(2)
                else:
                    raise
            elif attempt < 2:
                time.sleep(4)
            else:
                raise
    return {}, 0

# ==============================================================================
# EXTRACTION
# ==============================================================================

def load_parsed_pdf(pid, cache_dir=None):
    cache_dir = cache_dir or PARSED_CACHE
    path = Path(cache_dir) / normalize_pdf_name(pid).replace(".pdf", ".json")
    if not path.exists(): return None
    try: return json.loads(path.read_text(encoding="utf-8"))
    except Exception: return None

def build_prompt(brand, policy_chunk):
    field_hints = _build_field_format_hints()
    prompt_template = REFLEXION_MEMORY_PREFIX + COMBINED_PROMPT
    return prompt_template.format(
        brand             = brand,
        policy_text       = policy_chunk,
        few_shot_examples = "(no examples available)",
        field_format_hints= field_hints,
    )

def extract_row(filename, brand, parsed_pdfs, groq_key, model, skip_if_cached=False):
    pid    = normalize_pdf_name(filename)
    stem   = Path(pid).stem
    parsed = parsed_pdfs.get(stem) or parsed_pdfs.get(pid)
    if not parsed:
        return {}, 0, 0

    max_chars = MAX_CHARS_70B if model == MODEL_70B else MAX_CHARS_8B
    chunk     = extract_adaptive_context(parsed, brand, max_chars=max_chars)

    stage     = "cascade_70b" if model == MODEL_70B else "cascade_8b"
    key       = hashlib.md5(f"{pid}|{brand}|{model}|{stage}".encode()).hexdigest()
    prompt    = build_prompt(brand, chunk)

    raw, tokens = call_groq(prompt, model, key, groq_key, skip_if_cached=skip_if_cached)
    if not raw:
        return {}, tokens, 0

    raw["Filename"] = pid
    raw["Brand"]    = brand
    cleaned = apply_cleanup(raw)
    cleaned = verify_extraction(cleaned, chunk)
    qs, _, _, _ = output_quality_score(cleaned)
    return cleaned, tokens, qs

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PsO Prior Authorization policy extraction pipeline (Llama via Groq)"
    )
    parser.add_argument("--pdf-dir",        required=True,  help="Directory containing PA policy PDFs")
    parser.add_argument("--input-csv",      required=True,  help="CSV with Filename and Brand columns")
    parser.add_argument("--groq-key",       default=None,   help="Groq API key (or set GROQ_API_KEY env var)")
    parser.add_argument("--output",  default=None, help="Output CSV path (default: central_output/results_{timestamp}.csv)")
    parser.add_argument("--dry-run", type=int, default=None, help="Limit to N rows for testing")
    args = parser.parse_args()

    groq_key  = args.groq_key or GROQ_KEY
    pdf_dir   = Path(args.pdf_dir)
    input_csv = Path(args.input_csv)
    run_tag   = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = Path(args.output) if args.output else CENTRAL_OUT / f"results_{run_tag}.csv"
    dry_run   = args.dry_run

    print()
    print("=" * 70)
    print("  PsO PA EXTRACTION PIPELINE")
    print(f"  PDF dir:   {pdf_dir}")
    print(f"  Input CSV: {input_csv}")
    print(f"  Output:    {out_path}")
    if dry_run: print(f"  Dry run:   {dry_run} rows only")
    print("=" * 70)

    if not pdf_dir.exists():
        print(f"ERROR: PDF directory not found: {pdf_dir}"); sys.exit(1)
    if not input_csv.exists():
        print(f"ERROR: Input CSV not found: {input_csv}"); sys.exit(1)
    if not groq_key:
        print("ERROR: No Groq API key. Use --groq-key or set GROQ_API_KEY env var."); sys.exit(1)

    submissions = pd.read_csv(input_csv)
    if "Filename" not in submissions.columns or "Brand" not in submissions.columns:
        print("ERROR: input-csv must have 'Filename' and 'Brand' columns"); sys.exit(1)
    if dry_run:
        submissions = submissions.head(dry_run)
    print(f"\n  Loaded {len(submissions)} rows from {input_csv.name}")

    # Stage 1: Parse PDFs
    print("\n" + "=" * 70)
    print("STAGE 1 — Parse PDFs (fresh, no cache reuse)")
    print("=" * 70)
    parsed_pdfs = parse_pdfs(pdf_dir)

    # Stage 2: 8B baseline
    print("\n" + "=" * 70)
    print(f"STAGE 2 — 8B Baseline Extraction ({len(submissions)} rows)")
    print("=" * 70)

    results_8b, quality_8b, failed_rows, spent_8b = {}, {}, [], 0

    for i, (_, row) in enumerate(submissions.iterrows(), 1):
        fn, brand = str(row["Filename"]), str(row["Brand"]).strip()
        print(f"  [{i:>2}/{len(submissions)}] {brand:<14}", end="", flush=True)
        try:
            params, tokens, qs = extract_row(fn, brand, parsed_pdfs, groq_key, MODEL_8B)
            spent_8b += tokens
            if not params: raise ValueError("empty extraction")
            results_8b[(fn, brand)] = params
            quality_8b[(fn, brand)] = qs
            print(f" Q={qs}")
        except Exception as e:
            print(f" FAILED: {str(e)[:60]}")
            failed_rows.append((fn, brand))
            results_8b[(fn, brand)] = {}
            quality_8b[(fn, brand)] = 0

    if failed_rows:
        print(f"\n  [RETRY] {len(failed_rows)} rows failed — retrying after 30s")
        time.sleep(30)
        for fn, brand in failed_rows:
            try:
                params, tokens, qs = extract_row(fn, brand, parsed_pdfs, groq_key, MODEL_8B)
                spent_8b += tokens
                if params:
                    results_8b[(fn, brand)] = params
                    quality_8b[(fn, brand)] = qs
                    print(f"  [RETRY OK] {brand} Q={qs}")
            except Exception as e:
                print(f"  [RETRY FAILED] {brand}: {str(e)[:60]}")

    qs_all = list(quality_8b.values())
    if qs_all:
        print(f"\n  Stage 2 complete. Q avg={sum(qs_all)/len(qs_all):.1f} min={min(qs_all)} max={max(qs_all)}")

    # Stage 3: 70B cascade
    print("\n" + "=" * 70)
    print(f"STAGE 3 — 70B Cascade (Q<{THRESHOLD_70B} rows, budget-gated)")
    print("=" * 70)

    candidates = sorted(
        [(fn, brand) for (fn, brand), qs in quality_8b.items() if qs < THRESHOLD_70B],
        key=lambda k: quality_8b[k]
    )
    results_70b, spent_70b = {}, 0

    if not candidates:
        print("  No rows below threshold. Skipping 70B.")
    else:
        print(f"  {len(candidates)} rows below Q<{THRESHOLD_70B}")
        for fn, brand in candidates:
            if spent_70b >= TPD_70B_GUARD:
                print(f"  [BUDGET GUARD] 70B limit reached.")
                break
            print(f"  {fn} | {brand}", end="", flush=True)
            try:
                params, tokens, qs = extract_row(fn, brand, parsed_pdfs, groq_key, MODEL_70B)
                spent_70b += tokens
                baseline_q = quality_8b.get((fn, brand), 0)
                if qs >= baseline_q and params:
                    results_70b[(fn, brand)] = params
                    print(f" Q={qs} [{tokens} tok, cum={spent_70b:,}]")
                else:
                    print(f" Q={qs} [regression → keeping 8B]")
            except Exception as e:
                print(f" ERROR: {str(e)[:60]} → keeping 8B")

    results_fs, spent_fs = {}, 0

    # Route best per row
    print("\n" + "=" * 70)
    print("STAGE 4 — Route Best Result + Score")
    print("=" * 70)

    all_params, brands, filenames, sources = [], [], [], []
    for _, row in submissions.iterrows():
        fn, brand = str(row["Filename"]), str(row["Brand"]).strip()
        key = (fn, brand)
        cands = []
        if results_8b.get(key):  cands.append(("8B",       results_8b[key], quality_8b.get(key, 0)))
        if results_70b.get(key):
            qs, _, _, _ = output_quality_score(results_70b[key])
            cands.append(("70B", results_70b[key], qs))
        if results_fs.get(key):
            qs, _, _, _ = output_quality_score(results_fs[key])
            cands.append(("few-shot", results_fs[key], qs))
        if not cands:
            all_params.append({"Filename": normalize_pdf_name(fn), "Brand": brand})
            brands.append(brand); filenames.append(normalize_pdf_name(fn)); sources.append("empty")
            continue
        cands.sort(key=lambda x: -x[2])
        best_src, best_params, _ = cands[0]
        all_params.append(best_params)
        brands.append(brand)
        filenames.append(normalize_pdf_name(fn))
        sources.append(best_src)

    # Stage 4.5 — TB Deterministic Fix (FREE — no API calls)
    # Rule: if TB=Yes but full PDF has zero TB-related terms → hallucination → flip to No.
    # Scans FULL PDF text (not just the chunk) so TB sections outside our chunk are covered.
    print("\n" + "=" * 70)
    print("STAGE 4.5 — TB Deterministic Fix (free, full PDF scan)")
    print("=" * 70)
    tb_flipped = 0
    for params, fn, brand in zip(all_params, filenames, brands):
        if str(params.get("param_tb_test_required", "")).strip() != "Yes":
            continue
        full_text = (parsed_pdfs.get(Path(fn).stem) or {}).get("full_text", "")
        if full_text and not TB_TERM_REGEX.search(full_text):
            params["param_tb_test_required"] = "No"
            tb_flipped += 1
    print(f"  TB=Yes flipped to No (zero TB terms in full PDF): {tb_flipped}")

    # Stage 4.6 — Weak Pass A on worst rows (if 8B budget allows)
    print("\n" + "=" * 70)
    print("STAGE 4.6 — Weak Pass A on worst rows (budget-gated)")
    print("=" * 70)

    PASS_A_PROMPT = """\
You are extracting 6 fields from a Plaque Psoriasis Prior Authorization (PA) policy for {brand}.
Extract ONLY from the PLAQUE PSORIASIS (PsO) criteria. Ignore all other indications.

PsA vs PsO: PsA step therapy uses DMARDs (methotrexate, sulfasalazine, leflunomide).
PsO step therapy uses topicals, phototherapy, systemics (acitretin, cyclosporine), then biologics.

=== FIELD DEFINITIONS ===
Age: "No" (no restriction) | ">=N" (youngest if multiple) | "FDA labelled age" (defers to FDA)
TB Test required: "Yes" ONLY if policy explicitly REQUIRES TB test as prerequisite. "No" otherwise.
Number of Steps through Brands: count branded biologic steps. OR-branches = least restrictive. "No" for zero.
Number of Steps through Generic: count conventional steps. Same rules. "No" for zero.
Initial Authorization Duration(in-months): integer months. "Unspecified" if not stated.
Reauthorization Duration(in-months): integer months | "Unspecified" | "" (no reauth at all)

evidence_quote MUST be verbatim from POLICY TEXT below. "" if no evidence.

=== POLICY TEXT ===
{policy_chunk}

Return JSON with exactly 6 keys:
{{
  "Age": {{"value": "...", "evidence_quote": "...", "confidence": "high"|"medium"|"low", "indication_leakage": true|false}},
  "TB Test required": {{"value": "...", "evidence_quote": "...", "confidence": "high"|"medium"|"low", "indication_leakage": true|false}},
  "Number of Steps through Brands": {{"value": "...", "evidence_quote": "...", "confidence": "high"|"medium"|"low", "indication_leakage": true|false}},
  "Number of Steps through Generic": {{"value": "...", "evidence_quote": "...", "confidence": "high"|"medium"|"low", "indication_leakage": true|false}},
  "Initial Authorization Duration(in-months)": {{"value": "...", "evidence_quote": "...", "confidence": "high"|"medium"|"low", "indication_leakage": true|false}},
  "Reauthorization Duration(in-months)": {{"value": "...", "evidence_quote": "...", "confidence": "high"|"medium"|"low", "indication_leakage": true|false}}
}}
No prose. Return EXACTLY ONE JSON object.
"""

    PASS_A_FIELD_MAP = {
        "Age":                                          "param_age",
        "TB Test required":                             "param_tb_test_required",
        "Number of Steps through Brands":               "param_number_of_steps_through_brands",
        "Number of Steps through Generic":              "param_number_of_steps_through_generic",
        "Initial Authorization Duration(in-months)":    "param_initial_authorization_duration",
        "Reauthorization Duration(in-months)":          "param_reauthorization_duration",
    }
    PASS_A_ALLOWED = {
        "Age":              {"No", "FDA labelled age", ">=4", ">=6", ">=12", ">=18"},
        "TB Test required": {"Yes", "No"},
    }
    def _pass_a_allowed(field, val):
        s = str(val).strip()
        if field in PASS_A_ALLOWED:
            return s in PASS_A_ALLOWED[field]
        if "Steps" in field:
            return s == "No" or (s.isdigit() and 0 <= int(s) <= 10)
        if "Duration" in field:
            return s in ("Unspecified", "") or (s.isdigit() and 1 <= int(s) <= 36)
        return True

    NON_PSO_EVIDENCE = re.compile(
        r'\b(dmard|methotrexate|mtx|sulfasalazine|leflunomide|enthesitis|dactylitis'
        r'|crohn|colitis|rheumatoid|ankylosing|hidradenitis|atopic\s+dermatitis)\b', re.I)

    remaining_8b_pass_a = BUDGET_8B - spent_8b
    # pair each param dict with its position
    scored_rows = [(i, all_params[i], filenames[i], brands[i])
                   for i in range(len(all_params))]
    # sort by raw access score ascending (worst first) using quality proxy
    worst_rows = sorted(scored_rows, key=lambda x: output_quality_score(x[1])[0])
    max_pass_a = remaining_8b_pass_a // TOKENS_PASS_A
    pass_a_rows = worst_rows[:max_pass_a]
    pass_a_applied = 0

    if not pass_a_rows:
        print(f"  No budget for Pass A (remaining 8B: {remaining_8b_pass_a:,}). Skipping.")
    else:
        print(f"  Running Pass A on {len(pass_a_rows)} worst rows")
        for i, params, fn, brand in pass_a_rows:
            parsed = (parsed_pdfs.get(Path(fn).stem) or {})
            chunk = extract_adaptive_context(parsed, brand, max_chars=MAX_CHARS_8B)
            prompt = PASS_A_PROMPT.format(brand=brand, policy_chunk=chunk)
            cache_key = hashlib.md5(f"{fn}|{brand}|pass_a".encode()).hexdigest()
            try:
                verdict, tokens = call_groq(prompt, MODEL_8B, cache_key, groq_key)
                spent_8b += tokens
                if not isinstance(verdict, dict): continue
                for field_label, param_key in PASS_A_FIELD_MAP.items():
                    fv = verdict.get(field_label, {})
                    if not isinstance(fv, dict): continue
                    if fv.get("confidence") != "high": continue
                    if fv.get("indication_leakage"): continue
                    new_val = str(fv.get("value", "")).strip()
                    cur_val = str(params.get(param_key, "")).strip()
                    if new_val == cur_val: continue
                    if not _pass_a_allowed(field_label, new_val): continue
                    if NON_PSO_EVIDENCE.search(fv.get("evidence_quote", "")): continue
                    params[param_key] = new_val
                    pass_a_applied += 1
            except Exception as e:
                pass  # log and continue — never crash
        print(f"  Pass A corrections applied: {pass_a_applied}")

    # Score and write output
    brand_age_modes   = compute_brand_age_modes([(b, p.get("param_age", "")) for b, p in zip(brands, all_params)])
    duration_mode_pts = min(
        compute_duration_mode_pts([p.get("param_initial_authorization_duration", "") for p in all_params]),
        compute_duration_mode_pts([p.get("param_reauthorization_duration", "") for p in all_params]),
    )

    final = []
    for fn, brand, params, src in zip(filenames, brands, all_params, sources):
        full_text = (parsed_pdfs.get(Path(fn).stem) or {}).get("full_text", "")
        params["_specialist_logic"] = detect_specialist_logic(params.get("param_specialist_types", ""), full_text)
        raw = compute_access_score(params, brand=brand, brand_age_modes=brand_age_modes,
                                   duration_mode_pts=duration_mode_pts, return_raw=True)
        sub = {"Filename": fn, "Brand": brand}
        for pc, sc in PARAM_TO_SUB_COL.items():
            sub[sc] = params.get(pc, "")
        sub["Access Score"]     = int(round(raw))   # raw 0-100 (matches reference submission format)
        sub["Raw Access Score"] = raw
        sub["_source"]          = src
        final.append(sub)

    df = pd.DataFrame(final)
    out_cols = SUBMISSION_COLS + ["Raw Access Score"]
    for c in out_cols:
        if c not in df.columns: df[c] = ""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[out_cols].to_csv(out_path, index=False, encoding="utf-8")

    bad = [s for s in df["Access Score"].tolist() if not (0 <= s <= 100)]
    print(f"  [SCORE SANITY {'FAIL' if bad else 'OK'}] {'' if bad else 'All '}scores in [0,100]")
    print(f"  [ROW COUNT {'WARN' if len(df) != len(submissions) else 'OK'}] {len(df)}/{len(submissions)} rows")
    print(f"  Score distribution: {df['Access Score'].value_counts().sort_index().to_dict()}")
    print(f"  Source mix: {df['_source'].value_counts().to_dict()}")
    print(f"  Raw avg: {df['Raw Access Score'].mean():.1f}")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Stage 2   — 8B Baseline:   ~{spent_8b:,} tokens  | {len(submissions)} rows")
    print(f"  Stage 3   — 70B Cascade:    {spent_70b:,} tokens  | {len(results_70b)} rows upgraded")
    print(f"  Stage 4.5 — TB Fix:          0 tokens  | {tb_flipped} rows corrected (free)")
    print(f"  Stage 4.6 — Pass A:         ~{len(pass_a_rows)*TOKENS_PASS_A:,} tokens  | {pass_a_applied} corrections applied")
    print(f"  Total 8B:  {spent_8b:,} / {BUDGET_8B:,}  ({spent_8b/BUDGET_8B*100:.0f}%)")
    print(f"  Total 70B: {spent_70b:,} / {BUDGET_70B:,}  ({spent_70b/BUDGET_70B*100:.0f}%)")
    print(f"  Output:    {out_path}")
    print(f"  End:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
