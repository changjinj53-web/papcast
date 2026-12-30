"""Writing and validating the seven-quantile submission file."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

from .data import read_question_ids
from .quantiles import forecast_to_row
from .schema import Forecast, QUANTILE_COLS, SUBMISSION_COLS


@dataclass
class ValidationReport:
    ok: bool
    n_rows: int = 0
    n_unique: int = 0
    n_questions: Optional[int] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "n_rows": self.n_rows,
            "n_unique": self.n_unique,
            "n_questions": self.n_questions,
            "errors": self.errors[:50],
            "warnings": self.warnings[:50],
        }


def submission_row(question_id: str, forecast: Forecast) -> Dict[str, str]:
    """Format one forecast as a submission row (strings, 8 significant digits)."""
    q = forecast_to_row(forecast)
    row = {"question_id": question_id}
    row.update(dict(zip(QUANTILE_COLS, q)))
    row["p_abstract"] = ""
    row["p_paper"] = ""
    return row


def write_submission(rows: Iterable[Dict[str, str]], out_path: str) -> int:
    """Write submission rows as CSV; returns the number of rows written."""
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUBMISSION_COLS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def validate_submission(
    submission_path: str, questions_path: Optional[str] = None
) -> ValidationReport:
    """Check the upload rules stated on the competition page:
    every question has a row; all seven quantiles are finite, strictly
    increasing; optional probabilities lie in [0, 1] when present."""
    errors: List[str] = []
    warnings: List[str] = []
    seen: Set[str] = set()
    n_rows = 0

    expected_ids: Optional[Set[str]] = None
    if questions_path:
        ids = read_question_ids(questions_path)
        expected_ids = set(ids)
        if len(ids) != len(expected_ids):
            errors.append(
                f"questions file has {len(ids) - len(expected_ids)} duplicate question_id values"
            )

    with open(submission_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [c for c in ["question_id"] + QUANTILE_COLS if c not in fields]
        if missing:
            errors.append(f"submission is missing columns: {missing}")
            return ValidationReport(ok=False, errors=errors, warnings=warnings)
        unknown = [c for c in fields if c not in SUBMISSION_COLS]
        if unknown:
            warnings.append(f"extra columns will be ignored: {unknown}")
        if "p_abstract" not in fields and "p_paper" not in fields:
            warnings.append("optional p_abstract / p_paper columns are absent")

        for line_no, row in enumerate(reader, start=2):
            n_rows += 1
            qid = (row.get("question_id") or "").strip()
            if not qid:
                errors.append(f"line {line_no}: empty question_id")
                continue
            if qid in seen:
                errors.append(f"line {line_no}: duplicate question_id {qid}")
            seen.add(qid)

            values: List[float] = []
            bad = False
            for col in QUANTILE_COLS:
                raw = row.get(col)
                try:
                    v = float(raw)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    errors.append(f"line {line_no} ({qid}): {col} is not numeric: {raw!r}")
                    bad = True
                    break
                if not math.isfinite(v):
                    errors.append(f"line {line_no} ({qid}): {col} is not finite")
                    bad = True
                    break
                values.append(v)
            if bad:
                continue
            if any(values[i] >= values[i + 1] for i in range(6)):
                errors.append(f"line {line_no} ({qid}): quantiles are not strictly increasing")
            for col in ("p_abstract", "p_paper"):
                if col in row and str(row.get(col, "")).strip() != "":
                    try:
                        p = float(row[col])
                        if not (0.0 <= p <= 1.0):
                            errors.append(f"line {line_no} ({qid}): {col}={p} outside [0,1]")
                    except ValueError:
                        errors.append(f"line {line_no} ({qid}): {col} is not numeric")

    n_unique = len(seen)
    n_questions = None
    if expected_ids is not None:
        n_questions = len(expected_ids)
        missing_ids = expected_ids - seen
        extra_ids = seen - expected_ids
        if missing_ids:
            sample = sorted(missing_ids)[:5]
            errors.append(f"missing {len(missing_ids)} question rows, e.g. {sample}")
        if extra_ids:
            sample = sorted(extra_ids)[:5]
            errors.append(f"unknown {len(extra_ids)} question rows, e.g. {sample}")

    if len(errors) > 0:
        ok = False
    else:
        ok = True
    return ValidationReport(
        ok=ok,
        n_rows=n_rows,
        n_unique=n_unique,
        n_questions=n_questions,
        errors=errors[:200],
        warnings=warnings,
    )


def read_submission(path: str) -> Dict[str, List[float]]:
    """Read a submission CSV into ``question_id -> [7 quantiles]``."""
    out: Dict[str, List[float]] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            qid = (row.get("question_id") or "").strip()
            if not qid:
                continue
            out[qid] = [float(row[c]) for c in QUANTILE_COLS]
    return out
