"""``ClassificationEvaluation`` — a classifier scored on one evaluation set, its tables written beside its run.

The evaluation is a runnable (``recordstream run eval@<set>.yaml``): its ``records`` are a stream whose records hold
the truth (a class id, ``class``) and the model's answer (a class id, ``predictions``) — the stream does the
predicting, a :class:`~recordstream.ops.predict.ModelPredict` step (``kind: classification``) at its end, so any model
a wrapper answers for is evaluated the same way. The step's ``score`` (the confidence of the class it chose) and
``raw`` (the row of scores the model gave every class) are read when the records carry them. It writes
``<run>/evaluation/<name>/``:

===================  =============================================================================================
``summary.yaml``     the accuracy and the macro F1 over the classes, the accuracy over the records, the top-5
                     accuracy (with every record's scores and five classes or more), the median time per record and
                     the device the model ran on
``per_class.csv``    per class: its truth records, the records given it, the records it got right; precision, recall
                     and F1
``confusion.csv``    truth class × predicted class: the records of each pair (a pair of no record is left out)
``per_record.csv``   every record: its truth, the class given it, the confidence of that class (``score``), the
                     probability the model gave the truth (``truth_score``, with the record's scores) and whether
                     it is right (``correct``, 1 or 0)
``thresholds.csv``   per confidence 0.00, 0.05 … 0.95 (with every record's confidence): the records whose confidence
                     is at least it (``kept``), their share of all (``coverage``) and the share of them classified
                     right (``accuracy``)
``records.csv``      every record: its id (the ``record`` of ``per_record.csv``) and the file it was read from, its
                     ``file`` entry (blank when it names none)
===================  =============================================================================================

**The means are torchmetrics' macro ones** (``MulticlassAccuracy``, ``MulticlassF1Score`` and
``MulticlassAccuracy(top_k=5)``, each at its default ``average="macro"``): every class weighs the same, a class the
model gave records it never held counts 0, and a class neither side holds counts for nothing — so ``accuracy`` and
``f1_macro`` are the training's ``val/accuracy`` and ``val/f1_macro`` on the same records and model.
``overall_accuracy`` is the share of all records classified right.

**The time is the record's**: from asking the stream for it to having it, so the reading, the preprocessing and the
prediction all count; the median over the records.
"""

import csv
import math
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from confluid import configurable
from loggair import get_logger
from recordstream import is_class_id, item_data, item_value

logger = get_logger(__name__)

#: The folder under a run every evaluation lies in, one folder per evaluation set.
EVALUATION_DIR = "evaluation"
#: What each file holds — the names ``summary.yaml`` lists.
FILES = {
    "per_class": "per_class.csv",
    "confusion": "confusion.csv",
    "per_record": "per_record.csv",
    "thresholds": "thresholds.csv",
    "records": "records.csv",
}
#: The confidences ``thresholds.csv`` holds a row of.
CONFIDENCES = tuple(round(step * 0.05, 2) for step in range(20))
#: The ``k`` of the top-k accuracy.
TOP_K = 5


class _Scored:
    """One record as scored: its id, file, truth, the class given it, its confidence and its scores."""

    def __init__(
        self, record_id: str, file: str, truth: int, predicted: int, score: Optional[float], probabilities: Any
    ) -> None:
        self.record_id = record_id
        self.file = file
        self.truth = truth
        self.predicted = predicted
        self.score = score
        self.probabilities: Optional[np.ndarray] = probabilities


def _rounded(value: Optional[float]) -> Any:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 6)


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])


def probabilities(scores: Any) -> np.ndarray:
    """A row of scores as probabilities, by ModelPredict's rule: a row with a negative value or summing past 1 is
    taken for logits and softmaxed, any other is kept."""
    row = np.asarray(item_data(scores), dtype=np.float64).reshape(-1)
    if row.size and (row.min() < 0.0 or row.sum() > 1.0001):
        shifted = np.exp(row - row.max())
        row = shifted / shifted.sum()
    return row


def per_class(confusion: np.ndarray) -> Dict[str, np.ndarray]:
    """Each class's numbers from a confusion (rows the truth, columns the prediction): ``precision``, ``recall`` and
    ``f1`` — ``nan`` where a class has nothing to divide by — and ``held``, whether either side gave the class a
    record."""
    right = np.diag(confusion).astype(np.float64)
    truth = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)

    def ratio(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
        out = np.full(part.shape, np.nan)
        np.divide(part, whole, out=out, where=whole > 0)
        return out

    return {
        "precision": ratio(right, predicted),
        "recall": ratio(right, truth),
        "f1": ratio(2 * right, truth + predicted),
        "held": (truth + predicted) > 0,
    }


def macro(values: np.ndarray, held: np.ndarray) -> Optional[float]:
    """The mean over the classes either side holds, a class without a value counting 0 — ``None`` when none is
    held."""
    kept = np.nan_to_num(values[held], nan=0.0)
    return float(np.mean(kept)) if kept.size else None


def top_k_accuracy(scored: Sequence[_Scored], count: int, k: int) -> Optional[float]:
    """torchmetrics' ``MulticlassAccuracy(top_k=k)``: each class's recall — its records whose truth is among the
    ``k`` classes scored highest — averaged over the classes some record holds as its truth (torchmetrics weighs a
    class by ``tp + fn`` when ``k`` is over 1). ``None`` without every record's scores or with fewer than ``k``
    classes."""
    if count < k or not scored or any(one.probabilities is None for one in scored):
        return None
    found = np.zeros(count)
    truth = np.zeros(count)
    for one in scored:
        row = np.full(count, -np.inf)
        given = np.asarray(one.probabilities)[:count]
        row[: given.size] = given
        truth[one.truth] += 1
        if one.truth in np.argsort(-row, kind="stable")[:k]:
            found[one.truth] += 1
    recall = np.divide(found, truth, out=np.zeros(count), where=truth > 0)
    return macro(recall, truth > 0)


@configurable(task="classification", role="evaluation", framework="numpy")
class ClassificationEvaluation:
    """A classifier scored on one evaluation set, written to ``<run>/evaluation/<name>/`` (the module's table).

    Args:
        records: The evaluation set's records, each with its truth and the model's answer — a stream whose last step
            is a ``ModelPredict`` (``kind: classification``).
        run_folder: The folder of the run evaluated; the evaluation is written under it, in ``evaluation/<name>/``
            (never ``run``, which would shadow :meth:`run`).
        name: The evaluation set's name — its folder under the run's ``evaluation/``.
        truth: The record entry holding the truth: a class id, or a class name of ``class_names``.
        predictions: The record entry holding the class id the model gave (a ``ModelPredict`` step's ``output``).
        score: The record entry holding the confidence of that class (the step's ``score``); a record without it
            takes the highest of its scores.
        scores: The record entry holding the row of scores the model gave every class (the step's ``raw``); a
            record without it has no ``truth_score``, and the evaluation no top-5 accuracy.
        class_names: Each class id's name, in id order; an id past the list is named by its number.
        num_classes: How many classes the model tells apart; ``0`` takes the highest id either side holds, plus one,
            and at least the length of a record's scores.
        file: The record entry naming the file the record was read from, listed in ``records.csv``.
    """

    def __init__(
        self,
        records: Any = None,  # a stream of records — any iterable of mappings
        run_folder: str = "",
        name: str = "",
        truth: str = "class",
        predictions: str = "predictions",
        score: str = "score",
        scores: str = "scores",
        class_names: Optional[List[str]] = None,
        num_classes: int = 0,
        file: str = "file",
    ) -> None:
        self.records = records
        self.run_folder = str(run_folder)
        self.name = str(name)
        self.truth = str(truth)
        self.predictions = str(predictions)
        self.score = str(score or "")
        self.scores = str(scores or "")
        self.class_names = [str(name) for name in class_names] if class_names else []
        self.num_classes = int(num_classes)
        self.file = str(file or "")

    @property
    def run_path(self) -> Path:
        return Path(os.path.expanduser(os.path.expandvars(self.run_folder)))

    def folder(self) -> Path:
        """Where the evaluation is written: ``<run>/evaluation/<name>/``."""
        return self.run_path / EVALUATION_DIR / self.name

    def _check(self) -> None:
        if self.records is None:
            raise ValueError("ClassificationEvaluation needs `records`: the evaluation set, predicted by its last step")
        if not self.run_folder or not self.name:
            raise ValueError(
                "ClassificationEvaluation needs `run_folder` (the run's) and `name` (the evaluation set's)"
            )
        if self.num_classes < 0:
            raise ValueError(f"ClassificationEvaluation: num_classes is 0 or more, got {self.num_classes}")

    def _ids(self) -> Iterator[str]:
        try:
            from recordstream.record_id import record_ids

            yield from record_ids(self.records)
        except Exception as exc:  # noqa: BLE001 - a stream that cannot name its records is numbered
            logger.debug(f"ClassificationEvaluation: the records are numbered ({exc})")
        count = 0
        while True:
            yield str(count)
            count += 1

    def _file(self, record: Mapping[str, Any]) -> str:
        named = item_value(record.get(self.file)) if self.file else None  # a source may wrap it in a Label
        return str(named) if isinstance(named, (str, os.PathLike)) else ""

    def _device(self) -> str:
        devices = [str(getattr(op, "resolved_device", "") or "") for op in getattr(self.records, "ops", None) or []]
        return ", ".join(dict.fromkeys(device for device in devices if device))

    def _class_id(self, value: Any, side: str, record_id: str) -> int:
        """The class id a record entry holds: an id as it is, a name by its place in ``class_names``."""
        found = item_value(value)
        if is_class_id(found):
            return int(found)
        if isinstance(found, str) and found in self.class_names:
            return self.class_names.index(found)
        known = f"one of {self.class_names}" if self.class_names else "set class_names to read names"
        raise ValueError(
            f"ClassificationEvaluation: record {record_id}'s {side} is {found!r}, no class id — a name must be "
            f"{known}"
        )

    def _scored(self) -> Tuple[List[_Scored], List[float]]:
        """Every record as scored, and how long each took to come."""
        scored: List[_Scored] = []
        times: List[float] = []
        ids = self._ids()
        records = iter(self.records)
        while True:
            started = time.perf_counter()
            try:
                record = next(records)
            except StopIteration:
                break
            times.append(time.perf_counter() - started)
            record_id = str(record.get("id") or record.get("record_id") or next(ids))
            truth, found = record.get(self.truth), record.get(self.predictions)
            if truth is None or found is None:
                missing = self.truth if truth is None else self.predictions
                raise ValueError(
                    f"ClassificationEvaluation: record {record_id} has no {missing!r} — the truth is `truth`, the "
                    "model's answer `predictions` (a ModelPredict step's `output`)"
                )
            truth_id = self._class_id(truth, "truth", record_id)
            predicted = self._class_id(found, "prediction", record_id)
            raw = record.get(self.scores) if self.scores else None
            row = probabilities(raw) if raw is not None else None
            confidence = record.get(self.score) if self.score else None
            if confidence is not None:
                score: Optional[float] = float(item_value(confidence))
            elif row is not None and predicted < row.size:
                score = float(row[predicted])
            else:
                score = None
            scored.append(_Scored(record_id, self._file(record), truth_id, predicted, score, row))
        return scored, times

    def _class_count(self, scored: Sequence[_Scored]) -> int:
        if self.num_classes:
            return self.num_classes
        highest = max((max(one.truth, one.predicted) for one in scored), default=-1)
        widest = max((one.probabilities.size for one in scored if one.probabilities is not None), default=0)
        return max(highest + 1, widest, len(self.class_names), 1)

    def _confusion(self, scored: Sequence[_Scored], count: int) -> np.ndarray:
        for one in scored:
            for side, value in (("truth", one.truth), ("prediction", one.predicted)):
                if value < 0 or value >= count:
                    raise ValueError(
                        f"ClassificationEvaluation: record {one.record_id}'s {side} is the class {value}, outside "
                        f"0 … {count - 1} — set num_classes"
                    )
        truth = np.asarray([one.truth for one in scored], dtype=np.int64)
        found = np.asarray([one.predicted for one in scored], dtype=np.int64)
        return np.bincount(truth * count + found, minlength=count * count).reshape(count, count)

    @staticmethod
    def _thresholds(scored: Sequence[_Scored]) -> List[List[Any]]:
        """A row per confidence of :data:`CONFIDENCES`: the records kept at it, their share and their accuracy."""
        rows: List[List[Any]] = []
        for confidence in CONFIDENCES:
            kept = [one for one in scored if one.score is not None and one.score >= confidence]
            right = sum(1 for one in kept if one.truth == one.predicted)
            rows.append(
                [
                    confidence,
                    len(kept),
                    _rounded(len(kept) / len(scored)),
                    _rounded(right / len(kept) if kept else None),
                ]
            )
        return rows

    def run(self) -> Dict[str, Any]:
        """Score the records and write the evaluation's folder; answers its summary."""
        self._check()
        scored, times = self._scored()
        count = self._class_count(scored)
        classes = [self.class_names[i] if i < len(self.class_names) else str(i) for i in range(count)]
        total = self._confusion(scored, count)
        logger.info(f"ClassificationEvaluation: {len(scored)} records of {self.name!r} scored; writing the tables")
        writing = self.folder().with_name(f".{self.name}.writing")
        if writing.exists():
            shutil.rmtree(writing)
        writing.mkdir(parents=True)

        numbers = per_class(total)
        _write_csv(
            writing / FILES["per_class"],
            ["class", "truth", "predicted", "correct", "precision", "recall", "F1"],
            (
                [
                    classes[i],
                    int(total[i].sum()),
                    int(total[:, i].sum()),
                    int(total[i, i]),
                    *(_rounded(numbers[key][i]) for key in ("precision", "recall", "f1")),
                ]
                for i in range(count)
            ),
        )
        _write_csv(
            writing / FILES["confusion"],
            ["truth", "predicted", "count"],
            ([classes[t], classes[p], int(total[t, p])] for t in range(count) for p in range(count) if total[t, p]),
        )
        _write_csv(
            writing / FILES["per_record"],
            ["record", "truth", "predicted", "score", "truth_score", "correct"],
            (
                [
                    one.record_id,
                    classes[one.truth],
                    classes[one.predicted],
                    _rounded(one.score),
                    (
                        _rounded(float(one.probabilities[one.truth]))
                        if one.probabilities is not None and one.truth < one.probabilities.size
                        else None
                    ),
                    int(one.truth == one.predicted),
                ]
                for one in scored
            ),
        )
        files = dict(FILES)
        if scored and all(one.score is not None for one in scored):
            _write_csv(
                writing / FILES["thresholds"], ["confidence", "kept", "coverage", "accuracy"], self._thresholds(scored)
            )
        else:
            del files["thresholds"]
        _write_csv(writing / FILES["records"], ["record", "file"], [[one.record_id, one.file] for one in scored])

        metrics: Dict[str, Any] = {
            "accuracy": _rounded(macro(numbers["recall"], numbers["held"])),
            "f1_macro": _rounded(macro(numbers["f1"], numbers["held"])),
            "overall_accuracy": _rounded(np.trace(total) / len(scored) if scored else None),
        }
        top = top_k_accuracy(scored, count, TOP_K)
        if top is not None:
            metrics[f"top{TOP_K}_accuracy"] = _rounded(top)
        metrics["median_time_ms"] = _rounded(float(np.median(times)) * 1000) if times else None
        summary: Dict[str, Any] = {
            "eval_set": self.name,
            "run": str(self.run_path.resolve()),
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "records": len(scored),
            "classes": classes,
            "metrics": metrics,
            "device": self._device(),
            "machine": platform.machine(),
            "files": files,
        }
        (writing / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
        final = self.folder()
        if final.exists():
            shutil.rmtree(final)
        os.replace(writing, final)
        logger.info(f"ClassificationEvaluation: written to {final}")
        return summary


__all__ = [
    "CONFIDENCES",
    "EVALUATION_DIR",
    "FILES",
    "TOP_K",
    "ClassificationEvaluation",
    "macro",
    "per_class",
    "probabilities",
    "top_k_accuracy",
]
