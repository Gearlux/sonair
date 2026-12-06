"""``ClassificationEvaluation``: the numbers of a classifier's confusion, and the folder written beside the run."""

import csv
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import yaml
from recordstream import Label

from sonair.classification_evaluation import CONFIDENCES, ClassificationEvaluation

#: Seven records of the classes 0 … 3: their truth, the class given them and the model's logits (a negative value:
#: softmaxed). Class 3 is given once and never true.
TRUTH = [0, 0, 1, 1, 2, 2, 0]
LOGITS = [
    [3.0, 0.0, -1.0, -2.0],  # 0 → 0
    [0.5, 1.0, -1.0, -2.0],  # 0 → 1
    [-1.0, 4.0, 0.0, -2.0],  # 1 → 1
    [-1.0, 2.0, 1.5, -2.0],  # 1 → 1
    [2.0, -1.0, 1.0, -2.0],  # 2 → 0
    [-1.0, -1.0, 5.0, -2.0],  # 2 → 2
    [0.0, -1.0, -1.0, 0.2],  # 0 → 3
]


def _records() -> List[Dict[str, Any]]:
    return [
        {
            "record_id": f"r{place}",
            "file": f"/data/r{place}.png",
            "class": Label(truth),
            "predictions": Label(int(np.argmax(logits))),
            "scores": np.asarray(logits),
        }
        for place, (truth, logits) in enumerate(zip(TRUTH, LOGITS))
    ]


def _softmax(row: List[float]) -> np.ndarray:
    shifted: np.ndarray = np.exp(np.asarray(row) - max(row))
    probabilities: np.ndarray = shifted / shifted.sum()
    return probabilities


def _rows(file: Path) -> List[Dict[str, str]]:
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _evaluated(tmp_path: Path, records: Any = None, **settings: Any) -> Path:
    ClassificationEvaluation(
        records=_records() if records is None else records,
        run_folder=str(tmp_path),
        name="val",
        class_names=["cat", "dog", "fox", "owl"],
        **settings,
    ).run()
    return tmp_path / "evaluation" / "val"


def _metrics(folder: Path) -> Dict[str, Any]:
    return dict(yaml.safe_load((folder / "summary.yaml").read_text())["metrics"])


class TestTheNumbers:
    def test_the_means_are_the_trainings_torchmetrics_ones(self, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        classification = pytest.importorskip("torchmetrics.classification")
        metrics = _metrics(_evaluated(tmp_path))
        truth = torch.as_tensor(TRUTH)
        logits = torch.as_tensor(LOGITS)
        accuracy = classification.MulticlassAccuracy(num_classes=4, top_k=1)(logits, truth)
        f1 = classification.MulticlassF1Score(num_classes=4, average="macro")(logits, truth)
        assert metrics["accuracy"] == pytest.approx(float(accuracy), abs=1e-6)
        assert metrics["f1_macro"] == pytest.approx(float(f1), abs=1e-6)
        assert metrics["overall_accuracy"] == pytest.approx(4 / 7, abs=1e-6)

    def test_the_top5_accuracy_is_torchmetrics_one(self, tmp_path: Path) -> None:
        torch = pytest.importorskip("torch")
        classification = pytest.importorskip("torchmetrics.classification")
        generator = np.random.default_rng(0)
        logits = generator.normal(size=(40, 8))
        truth = generator.integers(0, 6, size=40)
        records = [
            {"class": int(t), "predictions": int(np.argmax(row)), "scores": row} for t, row in zip(truth, logits)
        ]
        ClassificationEvaluation(records=records, run_folder=str(tmp_path), name="val").run()
        expected = classification.MulticlassAccuracy(num_classes=8, top_k=5)(
            torch.as_tensor(logits), torch.as_tensor(truth)
        )
        assert _metrics(tmp_path / "evaluation" / "val")["top5_accuracy"] == pytest.approx(float(expected), abs=1e-6)

    def test_fewer_than_five_classes_have_no_top5_accuracy(self, tmp_path: Path) -> None:
        assert "top5_accuracy" not in _metrics(_evaluated(tmp_path))

    def test_each_class_is_counted_from_the_confusion(self, tmp_path: Path) -> None:
        folder = _evaluated(tmp_path)
        rows = {row["class"]: row for row in _rows(folder / "per_class.csv")}
        assert (rows["cat"]["truth"], rows["cat"]["predicted"], rows["cat"]["correct"]) == ("3", "2", "1")
        assert float(rows["dog"]["precision"]) == pytest.approx(2 / 3)
        assert float(rows["fox"]["recall"]) == pytest.approx(1 / 2)
        assert float(rows["owl"]["F1"]) == 0.0 and rows["owl"]["recall"] == ""
        confusion = {(row["truth"], row["predicted"]): int(row["count"]) for row in _rows(folder / "confusion.csv")}
        assert confusion == {
            ("cat", "cat"): 1,
            ("cat", "dog"): 1,
            ("cat", "owl"): 1,
            ("dog", "dog"): 2,
            ("fox", "cat"): 1,
            ("fox", "fox"): 1,
        }

    def test_a_class_neither_side_holds_counts_for_nothing(self, tmp_path: Path) -> None:
        five = _metrics(_evaluated(tmp_path / "five", num_classes=5))
        four = _metrics(_evaluated(tmp_path / "four"))
        assert (five["accuracy"], five["f1_macro"]) == (four["accuracy"], four["f1_macro"])

    def test_each_record_has_its_confidence_and_the_probability_of_its_truth(self, tmp_path: Path) -> None:
        rows = {row["record"]: row for row in _rows(_evaluated(tmp_path) / "per_record.csv")}
        second = rows["r1"]
        assert (second["truth"], second["predicted"], second["correct"]) == ("cat", "dog", "0")
        assert float(second["score"]) == pytest.approx(_softmax(LOGITS[1])[1], abs=1e-6)
        assert float(second["truth_score"]) == pytest.approx(_softmax(LOGITS[1])[0], abs=1e-6)

    def test_a_confidence_the_step_wrote_is_the_records_score(self, tmp_path: Path) -> None:
        records = [{**record, "score": Label(0.25)} for record in _records()]
        rows = _rows(_evaluated(tmp_path, records) / "per_record.csv")
        assert {row["score"] for row in rows} == {"0.25"}

    def test_each_confidence_keeps_the_records_at_or_above_it(self, tmp_path: Path) -> None:
        rows = _rows(_evaluated(tmp_path) / "thresholds.csv")
        assert [float(row["confidence"]) for row in rows] == list(CONFIDENCES)
        scores = [float(_softmax(row).max()) for row in LOGITS]
        right = [t == int(np.argmax(row)) for t, row in zip(TRUTH, LOGITS)]
        at_half = next(row for row in rows if row["confidence"] == "0.5")
        kept = [place for place, score in enumerate(scores) if score >= 0.5]
        assert int(at_half["kept"]) == len(kept)
        assert float(at_half["coverage"]) == pytest.approx(len(kept) / 7, abs=1e-6)
        assert float(at_half["accuracy"]) == pytest.approx(sum(right[p] for p in kept) / len(kept), abs=1e-6)
        assert rows[0]["kept"] == "7"


class TestTheFolderItWrites:
    def test_the_summary_names_the_files_and_the_records_their_files(self, tmp_path: Path) -> None:
        folder = _evaluated(tmp_path)
        summary = yaml.safe_load((folder / "summary.yaml").read_text())
        assert (summary["classes"], summary["records"]) == (["cat", "dog", "fox", "owl"], 7)
        assert set(summary["files"]) == {"per_class", "confusion", "per_record", "thresholds", "records"}
        assert all((folder / name).is_file() for name in summary["files"].values())
        assert _rows(folder / "records.csv")[:2] == [
            {"record": "r0", "file": "/data/r0.png"},
            {"record": "r1", "file": "/data/r1.png"},
        ]

    def test_a_file_a_source_wrapped_in_a_label_is_the_records_file(self, tmp_path: Path) -> None:
        records = [{**record, "file": Label(record["file"])} for record in _records()]
        assert _rows(_evaluated(tmp_path, records) / "records.csv")[0] == {"record": "r0", "file": "/data/r0.png"}

    def test_records_without_scores_have_no_thresholds_and_no_truth_score(self, tmp_path: Path) -> None:
        records = [{key: value for key, value in record.items() if key != "scores"} for record in _records()]
        folder = _evaluated(tmp_path, records)
        summary = yaml.safe_load((folder / "summary.yaml").read_text())
        assert "thresholds" not in summary["files"] and not (folder / "thresholds.csv").exists()
        assert {(row["score"], row["truth_score"]) for row in _rows(folder / "per_record.csv")} == {("", "")}

    def test_a_truth_given_by_name_is_read_by_its_place_in_the_class_names(self, tmp_path: Path) -> None:
        names = ["cat", "dog", "fox", "owl"]
        records = [{**record, "class": Label(names[truth])} for record, truth in zip(_records(), TRUTH)]
        assert _metrics(_evaluated(tmp_path / "named", records)) == pytest.approx(
            _metrics(_evaluated(tmp_path / "ids")), abs=1e-3
        )

    def test_a_second_evaluation_replaces_the_first_and_leaves_no_half(self, tmp_path: Path) -> None:
        folder = _evaluated(tmp_path)
        (folder / "old.csv").write_text("left over")
        _evaluated(tmp_path)
        assert not (folder / "old.csv").exists()
        assert [child.name for child in folder.parent.iterdir()] == ["val"]


class TestWhatItRefuses:
    def test_a_record_without_the_models_answer(self, tmp_path: Path) -> None:
        records = [{"record_id": "a", "class": 0}]
        with pytest.raises(ValueError, match="no 'predictions'"):
            ClassificationEvaluation(records=records, run_folder=str(tmp_path), name="val").run()

    def test_a_truth_name_without_class_names(self, tmp_path: Path) -> None:
        records = [{"record_id": "a", "class": "cat", "predictions": 0}]
        with pytest.raises(ValueError, match="set class_names"):
            ClassificationEvaluation(records=records, run_folder=str(tmp_path), name="val").run()

    def test_a_class_past_num_classes(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="set num_classes"):
            ClassificationEvaluation(records=_records(), run_folder=str(tmp_path), name="val", num_classes=3).run()

    def test_no_run_folder_or_name(self) -> None:
        with pytest.raises(ValueError, match="run_folder"):
            ClassificationEvaluation(records=_records()).run()
