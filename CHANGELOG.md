# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **A Keras or TensorFlow training keeps its class names beside its model.** `KerasClassifier` writes `class_names.json`
  in the folder its `ModelCheckpoint` callback writes to, `TensorFlowClassifier` beside its `export_dir`; before, only
  where a `metrics_sidecar_path` was set, so a later `evaluate` or `predict` on named labels found none.
- **`ImageFolderSource` reads a `val` folder.** `split: val`, as `ImageFolderSink` writes it, was refused as an unknown split.

### Changed
- **The shared conv net learns at one pace in every framework:** `KerasConvNet`, `FlaxConvNet` and `TensorFlowConvNet`
  update batch norm's running averages by a tenth per step, as `TorchConvNet` and `MlxConvNet` do, instead of a
  hundredth (`spec.BATCH_NORM_UPDATE`). A short training scores better: 40 epochs on 16 pictures end at a validation
  loss of 0.06 instead of 0.58 (JAX), 0.03 instead of 0.75 (Keras) and 0.04 instead of 0.65 (TensorFlow). A model
  trained before loads and answers as it did.
- **`ClassificationEvaluation` is a `matrainer.evaluation.Evaluation`:** the folder, its summary's common part, `records.csv` and the
  whole-folder write are matrainer's, which owns the format; the folder written is unchanged.

### Added
- **The wheel on PyPI tells a coding agent how to use sonair.** It carries the README and the docs pages as an agent
  skill, at `sonair/.agents/skills/sonair/` in the installed package.
- **A JAX or MLX training keeps its model** — `JaxClassifier` and `MlxClassifier` write
  `model.safetensors` into their `checkpoint_dir` after the last epoch, and `FlaxConvNet` and `MlxConvNet` read it back
  through `checkpoint_path`. The class names are written beside it. `sonair[jax]` installs `safetensors`.
- **`ImageFolderSink` says what reads its folder back:** `ImageFolderSink.read_by` is
  `sonair.image_folder.ImageFolderSource` (recordstream's `DatasetStorage.read_by`).
- **A timm classifier as a model package with stages** — `sonair/graphs/timm_classifier.model.yaml` runs the
  classifier on one record: the picture prepared as the training example prepares it (the same pixels), the
  classifier, and its class; beside them the logits, the pooled features its head reads and the frame the network
  saw the picture in. `examples/package_timm.yaml` writes it as a package declaring `model_input`, `latent`,
  `model_output` and `output`, so an analysis reads every record in the classifier's own space
  (`matrainer.model_stages.ModelStage`, `to: latent`).
- **`ClassificationEvaluation`** — a classifier scored on one evaluation set: the classes a stream predicted (a
  `ModelPredict` step) against their truth, written to `<run>/evaluation/<set>/` as `summary.yaml` (accuracy and
  macro F1 over the classes, accuracy over the records, top-5 accuracy, time per record), `per_class.csv`,
  `confusion.csv`, `per_record.csv`, `thresholds.csv` (the records kept at each confidence and their accuracy) and
  `records.csv`. Its means equal torchmetrics' macro ones, so they are the training's `val/accuracy` and
  `val/f1_macro`.

### Changed
- **`ImageFolderSink` says by its type that it writes a dataset**: it is a recordstream `DatasetStorage`
  (`recordstream.storage.base`), so a program offering the sinks that write a dataset finds it. sonair requires
  recordstream 0.1.0a5 (was `>=0.1.0a4`), in the core and in every extra.

## [0.1.0a2] — 2026-11-26

### Changed
- **sonair requires the newest workspace releases** — confluid 0.5.0 (was `>=0.3.1`), loggair 0.3.0 (was
  `>=0.2.0`), recordstream 0.1.0a4 (was `>=0.1.0a2`) and matrainer 0.1.0a3 (was `>=0.1.0a1`), in the core and in
  every extra; the suite is tested against them.
- **The licence is now the PolyForm Noncommercial License 1.0.0** (`LICENSE`, `pyproject.toml`): free for personal, academic and other noncommercial use; commercial use needs a separate licence from the author. It was MIT; the versions released under MIT keep that licence.

## [0.1.0a1] — 2026-09-28

First public pre-release. The surface it ships:

### Backends
- **Eight training engines over one config**, each a runnable class behind its own extra:
  `LightningClassifier` (`[lightning]`, the reference), `TorchClassifier` (`[torch]`, a
  hand-written loop), `KerasClassifier` (`[keras]`), `TensorFlowClassifier` (`[tensorflow]`,
  `tf.data` + `GradientTape`), `FastaiClassifier` (`[fastai]`), `HuggingFaceClassifier`
  (`[huggingface]`, `transformers.Trainer`), `JaxClassifier` (`[jax]`) and `MlxClassifier`
  (`[mlx]`, Apple silicon). Each runnable dispatches on `task`: `fit` / `evaluate` / `test` /
  `predict`.
- **Backend-free core:** `import sonair` loads no ML framework. Touching a backend that is not
  installed raises an `ImportError` naming the extra to install.

### Models
- `TimmModel` — any timm backbone by `model_name` (default `efficientvit_b0`).
- `KerasModel` (`keras.applications`) and `HuggingFaceModel` (any Hub image-classification
  checkpoint).
- The `sonair.convnet` package: one small ConvNet spec with five native implementations
  (`TorchConvNet`, `KerasConvNet`, `TensorFlowConvNet`, `FlaxConvNet`, `MlxConvNet`) whose
  parameter counts are checked against the spec, for comparing engines on one network.

### Data, losses and metrics
- `ImageFolderSource` / `ImageFolderSink` for the folder-per-class layout.
- Class-name string labels are encoded to ids automatically, and the same name↔id map is reloaded
  for evaluate and predict; inverse-frequency class weights balance the loss by default;
  multi-label classification.
- Upstream losses and metrics registered per engine (torch, Keras, fastai) with no wrappers;
  per-split metric choices, macro-F1 on every backend, and confusion matrices.

### Command line
- `sonair train | evaluate | predict <config.yaml> [--framework <name>]` and `sonair frameworks`;
  the same config also runs under `recordstream run`.
- Optional experiment tracking through matrainer (CSV, MLflow, TensorBoard, …) and a run record
  describing the model that was trained.
