"""Step 1 of RAG = INGESTION: turn a resume file into clean text + metadata + chunks.

Chunking strategy: SECTION-AWARE, not fixed-size.
A resume has natural units (Experience, Projects, Skills...). Splitting on those keeps a job and its
bullet points together, so a retrieved chunk is a meaningful piece of evidence ("built X with Y at Z").
Every chunk also keeps its line numbers -> source attribution: the UI can show exactly where a claim
comes from.
"""
from __future__ import annotations

import re
from pathlib import Path

SECTION_WORDS = ("summary", "profile", "about", "experience", "employment", "work history", "projects",
                 "skills", "technical skills", "education", "certifications", "achievements", "publications",
                 "open source", "leadership", "awards")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
GITHUB = re.compile(r"github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))", re.I)
MAX_CHARS = 450          # ~100-120 tokens: small enough to be precise, big enough to hold one job/project


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "candidate"


def parse_resume(filename: str, text: str) -> dict:
    """Pull the contact basics with regex (cheap, deterministic; no LLM needed for this)."""
    lines = [ln.strip() for ln in text.splitlines()]
    first = next((ln for ln in lines if ln), filename)
    name = re.sub(r"^[#*\s]+|[*\s]+$", "", first)[:60]
    email = EMAIL.search(text)
    gh = GITHUB.search(text)
    return {
        "candidate_id": slug(Path(filename).stem),
        "filename": filename,
        "name": name,
        "email": email.group(0) if email else None,
        "github": gh.group(1) if gh else None,
        "text": text,
    }


def _is_heading(line: str) -> str | None:
    clean = re.sub(r"^[#*\s]+|[:*\s]+$", "", line).strip()
    if not clean or len(clean) > 40:
        return None
    if line.lstrip().startswith("#") or clean.lower() in SECTION_WORDS or (clean.isupper() and len(clean) > 3):
        return clean.title()
    return None


def chunk_resume(resume: dict) -> list[dict]:
    """Split into sections, then pack lines of each section into chunks of <= MAX_CHARS."""
    lines = resume["text"].splitlines()
    chunks: list[dict] = []
    section, buf, start = "Header", [], 1
    role = ""                                     # current job title inside Experience ("**Senior X, Acme**")

    def flush(end_line: int):
        body = "\n".join(buf).strip()
        if body:
            chunks.append({
                "chunk_id": f"{resume['candidate_id']}:{len(chunks)}",
                "candidate_id": resume["candidate_id"],
                "name": resume["name"],
                "section": section,
                # Prefixing the section name is "contextual chunking": the embedding of a bare
                # bullet like "- 3 years" is meaningless; "Experience: - 3 years ..." is not.
                "text": f"[{section}{' | ' + role if role and not body.startswith('**') else ''}] {body}",
                "line_start": start,
                "line_end": end_line,
            })

    for i, line in enumerate(lines, start=1):
        heading = _is_heading(line)
        if heading and not chunks and not buf and section == "Header" and heading.lower() not in SECTION_WORDS:
            heading = "Header"                   # the "# Name" line at the top is the header, not a section
        if heading:
            flush(i - 1)
            section, buf, start, role = heading, [], i + 1, ""
            continue
        is_role = line.lstrip().startswith("**")          # a new job/project title starts a new chunk
        if buf and (is_role or sum(len(b) for b in buf) + len(line) > MAX_CHARS):
            flush(i - 1)
            buf, start = [], i
        if is_role:
            role = line.strip().strip("*").split("**")[0].strip()
        if line.strip() or buf:
            if not buf:
                start = i
            buf.append(line)
    flush(len(lines))
    return chunks
