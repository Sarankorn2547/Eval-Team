"""DataLoader for the OpenThaiEval benchmark dataset.

Loads and filters the OpenThaiEval parquet data and yields standardized
question dictionaries ready for model evaluation.

Usage:
    loader = OpenThaiEvalLoader()
    for sample in loader:
        print(sample["instruction"])
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import pandas as pd


# Default data path resolved relative to this file.
_DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "DATASET" / "openthaieval" / "data" / "test.parquet"

# All valid exam types accepted by the loader.
EXAM_TYPES = frozenset({
    "all",
    "a_level",
    "tgat",
    "tpat1",
    "investment_consult",
    "facebook_belebele_th",
    "xcopa_th",
    "xnli_th",
    "onet_m3_thai",
    "onet_m3_social",
    "onet_m3_math",
    "onet_m3_science",
    "onet_m3_english",
    "onet_m6_thai",
    "onet_m6_math",
    "onet_m6_social",
    "onet_m6_science",
    "onet_m6_english",
})


class OpenThaiEvalLoader:
    """Load and iterate over the OpenThaiEval benchmark.

    Parameters
    ----------
    data_path : str | Path | None
        Path to the ``test.parquet`` file.  When *None* the loader looks
        for the file at ``DATASET/openthaieval/data/test.parquet`` relative
        to the project root.
    exam_type : str
        Exam type filter.  Use ``"all"`` (default) to load every question.
        See :data:`EXAM_TYPES` for the full list of accepted values.
    answerable_only : bool
        When *True*, skip questions where ``isAnswerable`` is *False*.
    """

    def __init__(
        self,
        data_path: str | os.PathLike | None = None,
        exam_type: str = "all",
        answerable_only: bool = False,
    ) -> None:
        if exam_type not in EXAM_TYPES:
            raise ValueError(
                f"Unknown exam_type {exam_type!r}. "
                f"Choose from: {', '.join(sorted(EXAM_TYPES))}"
            )

        self._path = Path(data_path) if data_path is not None else _DEFAULT_DATA_PATH
        self._exam_type = exam_type
        self._answerable_only = answerable_only

        self._df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def data(self) -> pd.DataFrame:
        """Return the loaded (and filtered) DataFrame.

        The DataFrame is lazily loaded on first access and then cached.
        """
        if self._df is None:
            self._df = self._load()
        return self._df

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Generator[dict, None, None]:
        """Yield one question dict per row."""
        for _, row in self.data.iterrows():
            yield self._row_to_dict(row)

    def __getitem__(self, idx: int) -> dict:
        """Return a single question dict by index."""
        return self._row_to_dict(self.data.iloc[idx])

    def exam_types(self) -> list[str]:
        """Return the distinct exam types present in the loaded data."""
        return sorted(self.data["exam_type"].unique().tolist())

    def group_by_exam_type(self) -> dict[str, pd.DataFrame]:
        """Return a mapping of ``exam_type`` → filtered ``DataFrame``."""
        return {name: group for name, group in self.data.groupby("exam_type")}

    def sample(self, n: int = 5, seed: int | None = None) -> list[dict]:
        """Return *n* random questions."""
        rows = self.data.sample(n=n, random_state=seed)
        return [self._row_to_dict(row) for _, row in rows.iterrows()]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load(self) -> pd.DataFrame:
        """Read the parquet file and apply filters."""
        if not self._path.exists():
            raise FileNotFoundError(f"Data file not found: {self._path}")

        df = pd.read_parquet(self._path)

        # Drop the redundant 'no' column if present.
        if "no" in df.columns:
            df = df.drop(columns=["no"])

        # Filter by exam type.
        if self._exam_type != "all":
            df = df[df["exam_type"] == self._exam_type].reset_index(drop=True)

        # Optionally keep only answerable questions.
        if self._answerable_only:
            df = df[df["isAnswerable"] == True].reset_index(drop=True)  # noqa: E712

        # Fill NaN values consistently.
        bool_cols = ["isAnswerable", "isMultipleChoice", "isSingleChoiceSolution"]
        str_cols = ["question_id", "exam_type", "year", "instruction", "input",
                     "result", "explanation", "note"]
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].fillna(False).astype(bool)
        for col in str_cols:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)

        # Ensure every row has a question_id.
        mask = df["question_id"] == ""
        if mask.any():
            df.loc[mask, "question_id"] = ("q_" + df[mask].index.astype(str))

        return df.reset_index(drop=True)

    @staticmethod
    def _row_to_dict(row: "pd.Series") -> dict:
        """Convert a DataFrame row to a plain dict with clean values."""
        return {
            "question_id": str(row.get("question_id", "")),
            "exam_type": str(row.get("exam_type", "")),
            "year": str(row.get("year", "")),
            "instruction": str(row.get("instruction", "")),
            "input": str(row.get("input", "")),
            "result": str(row.get("result", "")).strip(),
            "explanation": str(row.get("explanation", "")),
            "isAnswerable": bool(row.get("isAnswerable", False)),
            "isMultipleChoice": bool(row.get("isMultipleChoice", False)),
            "isSingleChoiceSolution": bool(row.get("isSingleChoiceSolution", False)),
            "note": str(row.get("note", "")),
        }
