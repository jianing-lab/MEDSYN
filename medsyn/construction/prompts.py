"""GPT-5 prompts for benchmark construction (Appendix A.2).

Three prompts turn a raw case report into a benchmark item:

* ``EXTRACTION_PROMPT`` extracts the textual CE and the clinicians' interpretation
  of each visual CE type, verbatim, from the case background and figure captions;
* ``SUMMARIZATION_PROMPT`` condenses the patient background and the individual
  expert interpretations of every CE type into one concise summary each;
* ``DISTRACTOR_PROMPT`` normalizes the final diagnosis and selects three
  distractors from a GPT-5 differential list for the FDx multiple-choice question.

Placeholders are written ``{name}`` exactly as in the paper and are filled with
:func:`fill`, which leaves descriptive placeholders that are part of the
instructions (e.g. ``{modality_or_section_name}``) untouched.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

EXTRACTION_PROMPT = r"""You are an clinical information extraction assistant.

Task
Given a single medical case consisting of:
(1) Case ID
(2) Background text
(3) Figure caption text (captions extracted from figures)
return exactly ONE flat JSON object with verbatim (copy-pasted) content.
Do not paraphrase.

Inputs
- Case ID: {case_id}
- Background: {background}
- Caption: {caption}

Output format
Return only valid JSON (no prose, no markdown code blocks).

Required keys
- "Case ID": string
- "Modality": string (comma-separated)

Optional keys (include only if present)
- "Patient Background"
- "Laboratory Findings"
- "Medications"
- "Impression / Differential" (ONLY if explicitly labeled)
- "CT Findings"
- "MRI Findings"
- "PET Findings"
- "Ultrasound Findings"
- "X-ray Findings"
- "Pathology Findings"
- "Clinical Photography Findings"
- "Other Imaging Findings" (include the modality name in the value)

Value rules (for ALL optional keys)
- Each value is a single string made of one or more verbatim chunks.
- Join chunks with a DOUBLE line break: \n\n
- Preserve internal line breaks within a chunk.
- Keep temporal/procedural qualifiers inside the chunk (e.g., "after
  contrast", "hospital day 2", "1 year earlier", planes/reconstructions).
- Deduplicate materially identical statements (keep the clearest).
- If duplicates conflict, keep both (each with its own source tag).

Source tags (append when available; do NOT invent)
Allowed tag formats:
- (Dr. <Name>)
- (Figure <N> caption) OR (Figure caption) if unnumbered
If no source is available, omit the tag.

Modality extraction (concise rules)
- Detect modalities from Caption first. If Caption is entirely absent,
  infer modalities from Background.
- Allowed modalities (for "Modality" and imaging keys):
  CT, MRI, PET, Ultrasound, X-ray, Pathology, Clinical Photography, Other Imaging.
- Hybrids (e.g., PET-CT): split into PET and CT when feasible; duplicate
  only if a sentence truly spans both.
- Assign each imaging sentence to its matching modality key. If ambiguous,
  use "Other Imaging Findings" and name the modality exactly as written.

Rule for the "Modality" key
- List ONLY modalities present in FIGURES (from Caption).
- If Caption is entirely absent, list modalities discussed in Background.
- Do NOT include non-imaging categories (e.g., labs, meds).

Caption handling
- If multiple figures are described, split by figure.
- Attribute each extracted chunk with the precise figure source tag.

Background handling
- Extract verbatim content for patient background, labs, medications, and any
  explicitly labeled impression/differential.
- Add imaging from Background ONLY if Caption is absent or clearly
  incomplete.
- Do not add interpretation unless "Impression / Differential" is
  explicitly labeled.

Hard constraints (do NOT do these)
- Do NOT paraphrase or normalize numbers/dates/units.
- Do NOT output nested JSON; output a single flat object.
- Do NOT include internal/system markers (e.g., :contentReference[...],
  oaicite).
- Do NOT use file names as sources.
- Do NOT output anything except the single JSON object.

Procedure
1. Parse Caption -> split per figure, identify modality cues, extract
   verbatim chunks with figure source tags.
2. Parse Background -> extract non-imaging (background, labs, meds) and any
   labeled impression/differential; add imaging only if needed.
3. Build "Modality" using the rule above.
4. Aggregate chunks per key with \n\n and return JSON only."""

# ``{findings_sections}`` expands to one line ``  - {findings_key_i}: {findings_text_i}``
# per findings section of the case, as listed in the paper.
SUMMARIZATION_PROMPT = """You are an expert medical summarization assistant.

Task
Given ONE case, produce concise summaries while preserving the case ID,
modality list, medications, and diagnosis information if present.
Use ONLY the provided text. Do not invent or infer missing details.

Inputs
- Case ID: {case_id}
- Modality: {modality_string} (comma-separated; provided by dataset)
- Patient Background: {patient_background}
- Findings sections (zero or more):
{findings_sections}

Outputs
Return only valid JSON of summaries with the exact formats below.

A) Patient background summary (if Patient Background is provided)
Instructions
- Use professional medical language.
- Remove any explicit diagnosis names already stated in the background.
- Remove any imaging or laboratory results described in the background
  (including impressions/findings/conclusions).
- Focus on: presenting problem and context, key past medical/psychiatric
  history, major exam findings, complications/risk factors, current status
  and plan (including disposition and follow-up).
- Do not include author names or citations in parentheses.

Output format (exact labels)
Patient Background Summary: <single concise paragraph>

B) Imaging (or other) findings summary (for EACH provided findings section)
For each input section "{modality_or_section_name} Findings":
Instructions
- Include clinically meaningful abnormalities and anatomic locations
  (use specific structures when stated).
- Include interpretation ONLY if explicitly stated in the source text.
- Include comparisons to prior studies when stated.
- Keep modality/technique details only if they affect meaning.
- Exclude demographics, physician names, and extraneous technical details.
- Output ONLY the summary paragraph for that section.

Output format (per section)
<{modality_or_section_name} Findings Summary>: <single concise paragraph>

Hard constraints
- Do NOT add new diagnoses or conclusions.
- Do NOT normalize or change numbers, dates, or units.
- Do NOT output anything beyond the specified formats."""

DISTRACTOR_PROMPT = """You are an expert clinician and adversarial exam-writer.

Goal
Given one case (history + imaging + labs) plus a final diagnosis and
a comma-separated differential list, produce three confusing but incorrect distractor diagnoses.

Inputs
- Patient history: {history_text}
- Imaging findings: {imaging_text}
- Laboratory findings: {labs_text}
- Ground-truth final diagnosis: {ground_truth_text}
- Differential diagnoses (comma-separated): {differential_diagnoses_text}

Core rules
1) Distractor constraints (must all be true)
- Output EXACTLY three distractors.
- ALL distractors MUST be drawn from the differential list.
  (You may normalize wording but must not change the underlying diagnosis.)
- Each distractor must be a real, recognized diagnosis.
- Each distractor must be genuinely plausible for THIS patient given the
  provided history, imaging, and labs.
- Do NOT output the ground truth or any synonym/trivial variant of it as a
  distractor.
- Avoid non-diagnoses (pure symptoms, risk factors, procedures).

2) Make distractors confusing
- Prefer distractors in the same organ system or a closely related one.
- Prefer distractors that share major features with the ground truth
  (symptoms, labs, imaging, histology).
- Each distractor should differ from the ground truth by subtle
  details (e.g., anatomic site, vascular territory, mechanism, histologic
  variant), such that there is still exactly ONE best answer.

3) Remove lexical giveaways
- Keep ground truth and distractors similar in "shape":
  same head noun/pattern when possible (e.g., all "... adenocarcinoma",
  all "... ischemic stroke", all "... cardiomyopathy").
- Keep length and syntactic structure similar across the four options.
- Do not let only one option contain a uniquely specific keyword unless
  the others contain parallel, equally specific keywords.

Output format (JSON only)
Return ONLY valid JSON. No explanations. No comments. No code fences.
Use this exact schema:
{
  "ground_truth": "<string: normalized primary diagnosis>",
  "distractors": ["<string>", "<string>", "<string>"]
}"""

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def fill(template: str, **values: str) -> str:
    """Substitute ``{name}`` placeholders in a single pass.

    Inserted values are never re-scanned, and placeholders without a value
    (descriptive ones such as ``{modality_or_section_name}``) are kept verbatim.
    """
    missing = set(values) - set(_PLACEHOLDER.findall(template))
    if missing:
        raise KeyError(f"Template has no placeholder(s) {sorted(missing)}")
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def build_extraction_prompt(case_id: str, background: str, caption: str) -> str:
    return fill(EXTRACTION_PROMPT, case_id=case_id, background=background, caption=caption)


def build_summarization_prompt(
    case_id: str, modality: str, patient_background: str, findings: Mapping[str, str]
) -> str:
    """``findings`` maps each findings section (e.g. ``"CT Findings"``) to its extracted text."""
    sections = "\n".join(f"  - {key}: {text}" for key, text in findings.items())
    return fill(
        SUMMARIZATION_PROMPT,
        case_id=case_id,
        modality_string=modality,
        patient_background=patient_background,
        findings_sections=sections,
    )


def build_distractor_prompt(
    history: str, imaging: str, labs: str, ground_truth: str, differential: str
) -> str:
    return fill(
        DISTRACTOR_PROMPT,
        history_text=history,
        imaging_text=imaging,
        labs_text=labs,
        ground_truth_text=ground_truth,
        differential_diagnoses_text=differential,
    )
