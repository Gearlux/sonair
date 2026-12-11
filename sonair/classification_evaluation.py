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

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from confluid import configurable
from loggair import get_logger
from matrainer.evaluation import Evaluation, Scored, Table, rounded
from recordstream import is_class_id, item_data, item_value

logger = get_logger(__name__)

#: The confidences ``thresholds.csv`` holds a row of.
CONFIDENCES = tuple(round(step * 0.05, 2) for step in range(20))
#: The ``k`` of the top-k accuracy.
TOP_K = 5


class _Answer:
    """One record's answer as scored: its truth, the class given it, its confidence and its scores."""

    def __init__(self, truth: int, predicted: int, score: Optional[float], probabilities: Any) -> None:
        self.truth = truth
        self.predicted = predicted
        self.score = score
        self.probabilities: Optional[np.ndarray] = probabilities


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


def top_k_accuracy(scored: Sequence[_Answer], count: int, k: int) -> Optional[float]:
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
class ClassificationEvaluation(Evaluation):
    """A classifier scored on one evaluation set, written to ``<run>/evaluation/<name>/`` (the module's table; the
    folder is :mod:`matrainer.evaluation`'s).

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
        super().__init__(
            records=records, run_folder=run_folder, name=name, truth=truth, predictions=predictions, file=file
        )
        self.score = str(score or "")
        self.scores = str(scores or "")
        self.class_names = [str(name) for name in class_names] if class_names else []
        self.num_classes = int(num_classes)

    def _check(self) -> None:
        super()._check()
        if self.num_classes < 0:
            raise ValueError(f"ClassificationEvaluation: num_classes is 0 or more, got {self.num_classes}")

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

    def _answer(self, record_id: str, record: Any) -> _Answer:
        """One record's truth, the class given it, its confidence and its scores."""
        truth_id = self._class_id(record.get(self.truth), "truth", record_id)
        predicted = self._class_id(record.get(self.predictions), "prediction", record_id)
        raw = record.get(self.scores) if self.scores else None
        row = probabilities(raw) if raw is not None else None
        confidence = record.get(self.score) if self.score else None
        if confidence is not None:
            score: Optional[float] = float(item_value(confidence))
        elif row is not None and predicted < row.size:
            score = float(row[predicted])
        else:
            score = None
        return _Answer(truth_id, predicted, score, row)

    def _class_count(self, answers: Sequence[_Answer]) -> int:
        if self.num_classes:
            return self.num_classes
        highest = max((max(one.truth, one.predicted) for one in answers), default=-1)
        widest = max((one.probabilities.size for one in answers if one.probabilities is not None), default=0)
        return max(highest + 1, widest, len(self.class_names), 1)

    def _confusion(self, scored: Sequence[Scored[_Answer]], count: int) -> np.ndarray:
        for one in scored:
            for side, value in (("truth", one.value.truth), ("prediction", one.value.predicted)):
                if value < 0 or value >= count:
                    raise ValueError(
                        f"ClassificationEvaluation: record {one.record_id}'s {side} is the class {value}, outside "
                        f"0 … {count - 1} — set num_classes"
                    )
        truth = np.asarray([one.value.truth for one in scored], dtype=np.int64)
        found = np.asarray([one.value.predicted for one in scored], dtype=np.int64)
        return np.bincount(truth * count + found, minlength=count * count).reshape(count, count)

    @staticmethod
    def _thresholds(answers: Sequence[_Answer]) -> List[List[Any]]:
        """A row per confidence of :data:`CONFIDENCES`: the records kept at it, their share and their accuracy."""
        rows: List[List[Any]] = []
        for confidence in CONFIDENCES:
            kept = [one for one in answers if one.score is not None and one.score >= confidence]
            right = sum(1 for one in kept if one.truth == one.predicted)
            rows.append(
                [
                    confidence,
                    len(kept),
                    rounded(len(kept) / len(answers)),
                    rounded(right / len(kept) if kept else None),
                ]
            )
        return rows

    def run(self) -> Dict[str, Any]:
        """Score the records and write the evaluation's folder; answers its summary."""
        self._check()
        scored, times = self._scored(self._answer)
        answers = [one.value for one in scored]
        count = self._class_count(answers)
        classes = [self.class_names[i] if i < len(self.class_names) else str(i) for i in range(count)]
        total = self._confusion(scored, count)
        numbers = per_class(total)
        tables = [
            Table(
                "per_class",
                ["class", "truth", "predicted", "correct", "precision", "recall", "F1"],
                (
                    [
                        classes[i],
                        int(total[i].sum()),
                        int(total[:, i].sum()),
                        int(total[i, i]),
                        *(rounded(numbers[key][i]) for key in ("precision", "recall", "f1")),
                    ]
                    for i in range(count)
                ),
            ),
            Table(
                "confusion",
                ["truth", "predicted", "count"],
                ([classes[t], classes[p], int(total[t, p])] for t in range(count) for p in range(count) if total[t, p]),
            ),
            Table(
                "per_record",
                ["record", "truth", "predicted", "score", "truth_score", "correct"],
                (
                    [
                        one.record_id,
                        classes[one.value.truth],
                        classes[one.value.predicted],
                        rounded(one.value.score),
                        (
                            rounded(float(one.value.probabilities[one.value.truth]))
                            if one.value.probabilities is not None and one.value.truth < one.value.probabilities.size
                            else None
                        ),
                        int(one.value.truth == one.value.predicted),
                    ]
                    for one in scored
                ),
            ),
        ]
        if answers and all(one.score is not None for one in answers):
            tables.append(
                Table("thresholds", ["confidence", "kept", "coverage", "accuracy"], self._thresholds(answers))
            )
        metrics: Dict[str, Any] = {
            "accuracy": rounded(macro(numbers["recall"], numbers["held"])),
            "f1_macro": rounded(macro(numbers["f1"], numbers["held"])),
            "overall_accuracy": rounded(np.trace(total) / len(scored) if scored else None),
        }
        top = top_k_accuracy(answers, count, TOP_K)
        if top is not None:
            metrics[f"top{TOP_K}_accuracy"] = rounded(top)
        return self._write(
            records=[(one.record_id, one.file) for one in scored],
            times=times,
            fields={"classes": classes},
            metrics=metrics,
            tables=tables,
        )


__all__ = [
    "CONFIDENCES",
    "TOP_K",
    "ClassificationEvaluation",
    "macro",
    "per_class",
    "probabilities",
    "top_k_accuracy",
]
