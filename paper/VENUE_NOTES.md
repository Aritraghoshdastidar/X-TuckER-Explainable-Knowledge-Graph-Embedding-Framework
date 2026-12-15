# Venue notes — SAI conferences (checked December 2026)

Sources: https://saiconference.com/IntelliSys/CallforPapers ,
https://saiconference.com/IntelliSys/Submit , AI-track page
https://saiconference.com/IntelliSys/CallforPapers/artificial-intelligence , Computing
conference intelligent-systems track https://saiconference.com/Computing/CallforPapers/intelligent-systems
(seen via web search snippets; the pages themselves were not fetched in full).

* **IntelliSys 2027** (13th Intelligent Systems Conference), 2–3 September 2027, Amsterdam.
  - Initial submission: PDF only, using the conference Word or LaTeX template.
  - **Abstract 150–250 words.** (Our abstract is within this range — re-count after results.)
  - **Double-blind review** → submit with `\anontrue` in main.tex; the code link must be an
    anonymised mirror (e.g. anonymous.4open.science) — NOT the GitHub repo with author names.
  - **Deadlines seen:** AI track *Round 2* submission deadline **1 December 2026** (already
    passed as of 7 Dec 2026), camera-ready 15 December 2026; ML track camera-ready 15 Jan 2027.
    → Check whether a later round is open, or target the **SAI Computing Conference 2027**
    (intelligent-systems / AI tracks) instead. Confirm dates on the site before planning.
  - Proceedings: earlier editions (e.g. IntelliSys 2026) were published by Springer
    (Lecture Notes in Networks and Systems). 2027 publisher not confirmed in search snippets.
  - Page limit: **not found** in the snippets; Springer LNNS volumes are typically ≤ 20 pages.
    The draft targets ~14 pages. Use the official SAI LaTeX template if it differs from llncs.
* **Template:** the draft uses Springer `llncs` (`splncs04` bibliography). No TeX engine was
  available on this machine (pdflatex/tectonic/latexmk not found); compile on Overleaf (llncs
  built in) or install MiKTeX. The `credits` environment requires llncs ≥ v2.23 (2023); it is
  only used in the non-anonymous version.
* Topic fit: "Explainable AI: techniques for making model predictions interpretable to end users
  and stakeholders, including feature attribution, surrogate models, and human-centered
  explanation design" — the paper addresses all three (exact feature attribution; the model as
  its own exact surrogate; explanation cards / head-reliance honesty signal).

## IJCNN 2027 (primary target since 2026-12-08)
- Deadline 31 Jan 2027 (regular and special-session papers); notification 15 Mar; camera-ready 12 Apr; Cape Town, 14-18 Jun 2027.
- 6 pages INCLUDING references (4 extra pages allowed at $100 each); IEEE two-column, US Letter, no page numbers; PDF via Microsoft CMT.
- Double-blind: anonymise the paper and the code link (anonymous mirror); preprints are allowed.
- Disclose AI-generated text in the acknowledgements.
- Topic area 9, "Trustworthy and Explainable AI". Candidate special session: "2nd Explainable Deep Neural Networks for Trustworthy AI" (select it under research topics in CMT).
- Draft: paper/ieee/main.tex.

## xAI World Conference 2027 (checked 2026-12-15; recommended)
- Bari, Italy, 7-9 July 2027. Submission deadline 1 Feb 2027, notification 7 Mar 2027.
- The whole conference is on explainable AI.
- Springer LNCS format (CCIS series): 16-20 pages full, 10-16 pages short, references included.
- Single-blind. No dual submission, so not together with IJCNN.
- The draft would need porting from IEEE to LNCS. The extra space suits the counting analysis.
- Re-check the call for papers before submitting.
