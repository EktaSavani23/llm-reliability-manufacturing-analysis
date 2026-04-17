from __future__ import annotations

"""
Offline benchmark helper only.

Important:
- This module is NOT imported by the live runtime app.
- Keep it only for evaluation scripts if you want to compare generated answers
  against a QA benchmark later.
- Do not feed these answers to the model during live inference.
"""

import os
from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class QAItem:
    question: str
    answer: str


def _norm(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def load_qa_map(xlsx_path: str) -> Dict[str, Dict[str, QAItem]]:
    if not os.path.exists(xlsx_path):
        return {}

    xls = pd.ExcelFile(xlsx_path)
    output: Dict[str, Dict[str, QAItem]] = {}

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
        if "Question" not in df.columns or "Answer" not in df.columns:
            continue
        mapping: Dict[str, QAItem] = {}
        for _, row in df.iterrows():
            question = str(row.get("Question", "")).strip()
            answer = str(row.get("Answer", "")).strip()
            if question:
                mapping[_norm(question)] = QAItem(question=question, answer=answer)
        output[sheet_name] = mapping

    return output
