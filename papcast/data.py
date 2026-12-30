"""Reading the competition files with the standard library only.

``forecaster_questions.csv`` can contain line breaks inside quoted fields,
so every reader goes through :mod:`csv` (never ``str.split``).  PDF text
extraction is optional: if ``pypdf`` is not installed the PAP text is
simply empty, which only affects the (unused-by-default) audit column.
"""

from __future__ import annotations

import csv
import html
import os
import re
import zipfile
from typing import Any, Dict, Iterator, List, Optional

from .schema import Question, REQUIRED_QUESTION_COLS


def read_questions(path: str, limit: Optional[int] = None) -> Iterator[Question]:
    """Stream :class:`Question` records from ``forecaster_questions.csv``."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [c for c in REQUIRED_QUESTION_COLS if c not in fields]
        if missing:
            raise ValueError(f"question file is missing columns: {missing}")
        for i, row in enumerate(reader):
            if limit is not None and i >= limit:
                break
            yield Question(
                question_id=(row.get("question_id") or "").strip(),
                study_id=(row.get("study_id") or "").strip(),
                question=row.get("question") or "",
                unit=row.get("unit") or "",
                outcome=row.get("outcome") or "",
                treatment_contrast=row.get("treatment_contrast") or "",
                population=row.get("population") or "",
                follow_up=row.get("follow_up") or "",
                estimand=row.get("estimand") or "",
                supporting_definitions=row.get("supporting_definitions") or "",
            )


def read_questions_list(path: str, limit: Optional[int] = None) -> List[Question]:
    return list(read_questions(path, limit=limit))


def read_question_ids(path: str) -> List[str]:
    ids: List[str] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if "question_id" not in (reader.fieldnames or []):
            raise ValueError("question_id column missing")
        for row in reader:
            ids.append((row.get("question_id") or "").strip())
    return ids


def read_resolved(path: str) -> List[Dict[str, Any]]:
    """Read resolved questions: question_id, study_id, theta_hat, se."""
    out: List[Dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        for col in ("question_id", "study_id", "theta_hat", "se"):
            if col not in fields:
                raise ValueError(f"resolved file is missing column {col}")
        for row in reader:
            try:
                theta = float(row["theta_hat"])
                se = float(row["se"])
            except (TypeError, ValueError):
                continue
            out.append(
                {
                    "question_id": (row["question_id"] or "").strip(),
                    "study_id": (row["study_id"] or "").strip(),
                    "theta_hat": theta,
                    "se": se,
                }
            )
    return out


# ---------------------------------------------------------------------------
# Registry and PAP documents
# ---------------------------------------------------------------------------

_ID_CANDIDATES = ("study_id", "id", "registry_id", "registry id", "aeareg id", "aearegistryid")


def load_registry_fields(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Load ``registry_fields.csv`` keyed by study/registry ID."""
    if not path or not os.path.exists(path):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        id_col = None
        lowered = {f.lower().strip(): f for f in fields}
        for cand in _ID_CANDIDATES:
            if cand in lowered:
                id_col = lowered[cand]
                break
        if id_col is None and fields:
            id_col = fields[0]
        if id_col is None:
            return {}
        for row in reader:
            key = (row.get(id_col) or "").strip()
            if key:
                out[key] = dict(row)
    return out


def read_docx_text(path: str) -> str:
    """Extract plain text from a .docx file (zip + word/document.xml)."""
    try:
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    except (zipfile.BadZipFile, KeyError, OSError):
        return ""
    xml = xml.replace("</w:p>", "\n").replace("<w:br/>", "\n").replace("<w:tab/>", "\t")
    text = re.sub(r"<[^>]+>", "", xml)
    text = html.unescape(text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def read_pdf_text(path: str) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception:
        return ""
    try:
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""


def read_pap_text(path: str) -> str:
    """Read one PAP file (.txt/.md/.docx/.pdf)."""
    lower = path.lower()
    if lower.endswith((".txt", ".md", ".markdown")):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                return fh.read()
        except OSError:
            return ""
    if lower.endswith(".docx"):
        return read_docx_text(path)
    if lower.endswith(".pdf"):
        return read_pdf_text(path)
    return ""


def load_pap_texts(paps_dir: Optional[str], max_chars: int = 200_000) -> Dict[str, str]:
    """Map study_id → concatenated text of all PAP files in its folder."""
    if not paps_dir or not os.path.isdir(paps_dir):
        return {}
    out: Dict[str, str] = {}
    for study in sorted(os.listdir(paps_dir)):
        folder = os.path.join(paps_dir, study)
        if not os.path.isdir(folder):
            continue
        chunks: List[str] = []
        used = 0
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            text = read_pap_text(path)
            if not text:
                continue
            room = max_chars - used
            if room <= 0:
                break
            chunks.append(text[:room])
            used += min(len(text), room)
        if chunks:
            out[study] = "\n\n".join(chunks)
    return out
