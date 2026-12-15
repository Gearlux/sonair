# Sonair Mandates

Rules only. The reasons are the records of [`docs/architecture.md`](docs/architecture.md) (cited as §N); usage is the
[README](README.md) and [`docs/frameworks.md`](docs/frameworks.md); open work is [`TASKS.md`](TASKS.md). Workspace
rules are not repeated here. A bare `::name` is a test in the file its rule or topic names.

## What it is

Image classification on eight training engines driven by one config: `lightning`, `torch` (a hand-written loop),
`keras`, `tensorflow`, `fastai`, `huggingface`, `jax`, `mlx`. Package `sonair`, published on PyPI as a pre-release.
Entry point: the `sonair` CLI (`sonair.cli:main`: `train` / `evaluate` / `predict` / `frameworks`). The core depends
on matrainer, recordstream, confluid, loggair, `datasets` and `pillow` and installs no framework; each engine is the
extra of its name.

## Structure

One runnable module per engine, `sonair/<engine>_classifier.py` = task hooks (here) + a matrainer machinery base + its
own full flat `__init__`:

| engines | task hooks | matrainer base |
|---|---|---|
| lightning · torch · fastai | `ClassificationTorchHooks` | `LightningRunnable` · `TorchLoopRunnable` · `FastaiRunnable` |
| keras · tensorflow | `ClassificationKerasHooks` | `KerasRunnable` · `TensorFlowRunnable` |
| huggingface · jax · mlx | `ClassificationBase` | `HuggingFaceRunnable` · `JaxLoopRunnable` · `MlxLoopRunnable` |

| module | holds |
|---|---|
| `classification_base.py` | the torch-free task base: label pipeline, `num_classes`, `class_names` |
| `classification_torch.py`, `classification_keras.py` | the per-family task hooks |
| `torch_classification.py`, `keras_classification.py`, `fastai_classification.py` | the registered upstream losses and metrics, one module per engine API |
| `timm_model.py`, `keras_model.py`, `tensorflow_model.py`, `huggingface_model.py` | the zoo wrappers (`TimmModel`, `KerasModel`, `TensorFlowModel`, `HuggingFaceModel`) |
| `convnet/` | `spec.py` plus five implementations of one conv net (torch, keras, tensorflow, flax, mlx) |
| `image_folder.py` | the folder-per-class reader and writer (`ImageFolderSource`, `ImageFolderSink`) |
| `classification_evaluation.py` | `ClassificationEvaluation`: a classifier's predicted classes scored on one set, its tables in `<run>/evaluation/<set>/` |
| `graphs/` | the flow graph a model package is written from (`timm_classifier.model.yaml`) |
| `_keras.py`, `_tensorflow.py` | the Keras import shims |
| `cli.py` | the `FRAMEWORKS` table only, on `matrainer.cli` |
| `__init__.py` | lazy exports (`_BACKEND_NAMES`) |

`examples/`: `train_efficientvit_b0_mnist.yaml` (the example config), `package_timm.yaml` (writes a model package),
`sweep/` (`sweep.yaml`, `all_backends.yaml`). Docs: `docs/frameworks.md` (the engines, what each layer owns, adding
one), `docs/architecture.md` (the records).

## Architecture decisions

Each is a record of `docs/architecture.md`, by number.

- Engines: §1 the backends are written out, one `FRAMEWORKS` table and one flag (§1b) · §5 a backend adds a module
  only when it adds a wiring surface, and the conv nets are a package apart from the zoo wrappers · §4, §9 the
  TensorFlow backend has its own loop and is a sibling of the Keras one · §13 the backends run on matrainer's trainer
  bases · §14 the bare-torch backend is the control experiment.
- Registry and slots: §2 the `framework` tag · §8 a deferred slot names its type · §16 `trackers` is one constructor
  slot, engine callbacks a second.
- Task: §3 task defaults are sentinels resolved at `initialize()` · §11 one name per quantity · §12 every engine must
  be able to compute a named quantity.
- Models: §7 a wrapper subclasses its engine's model base · §10 a raw-TensorFlow module stays off `tf.initializers` ·
  §15 a random build is seeded at build time.
- Environment: §6 `KERAS_BACKEND` is pinned in three places · §17 the `tensorflow` extra carries no protobuf pin.

## Rules

### Ownership

- **recordstream owns** records, batching, collate, `LabelMap` and its file format; **matrainer owns** the trainer
  machinery, tracking, artifacts, metric naming and merging, the CLI factory and the sweep driver; **sonair owns** the
  classification hooks, models, conv spec, registrations and configs. Never add a filesystem, vocabulary, batching,
  collate or CLI helper here: first ask which package owns the helper's vocabulary.

### Backends

- **One module per engine, each with its FULL flat `__init__`:** introspection reads it; no `**kwargs`
  (`tests/test_tensorflow_classifier.py::test_the_constructor_mirrors_the_keras_backends_knobs`,
  `tests/test_torch_classifier.py::test_the_constructor_mirrors_the_lightning_backends_knobs`).
- **Extend through the hooks, never shadow the machinery (§13):** `_build_trainer`, `_run_eval`,
  `_report_epoch_metrics`, `fit`, `_score`, `_epoch_metrics`, `_log_run_context`, `_live_trackers` are matrainer's;
  never derive hyperparameters privately. A machinery change goes into matrainer, with every consumer updated
  (`tests/test_tracking_parity.py`).
- **A new engine joins every list:** `FRAMEWORKS`, an extra, an entry point, `_BACKEND_NAMES`, `EXPECTED_FRAMEWORKS`
  (`tests/test_cli_frameworks.py`), `BACKENDS` / `METRIC_BRIDGES` (`tests/test_tracking_parity.py`), `SERVED`
  (`tests/test_metric_slots.py`) and the sweep's `MATRIX`; the lists are checked against `*_classifier.py` on disk.
  Recipe: `docs/frameworks.md`.
- **`torch` imports no training framework (§14)**
  (`tests/test_torch_classifier.py::test_it_needs_no_training_framework`).
- **`tensorflow` is a sibling of `KerasClassifier`, never a subclass (§9):** it imports keras/tf only through
  `sonair._tensorflow`, and both agree on the classification half (`tests/test_tensorflow_classifier.py`,
  `::test_the_shared_classification_half_agrees_with_the_keras_backend`).
- **`huggingface` has no loss set, no convnet and no `train_metrics`.** Its test fakes return a real
  `ImageClassifierOutput`, because `Trainer` subscripts the output.
- **`fastai`, `jax` and `mlx` take losses, metrics and optimizers by NAME.** Never add a wrapper class to make them
  registrable.

### Config and CLI

- **The backend is a flag (§1b):** `--framework X` → `!scope:framework=X`. No backend subcommands, no CLI machinery
  in `cli.py`; it lives in `matrainer.cli`.
- **`runnable`, `model`, `metrics` and `preprocess` are TOP-LEVEL siblings:** `runnable:` sits inside each
  `!scope:framework=` block, `default_scopes: [framework=lightning]` picks the default; never nest `model:` in
  `runnable:` (`tests/test_cli_frameworks.py::test_every_declared_framework_resolves_to_a_complete_runnable`).
- **A non-torch block sets `metrics: null` and `val_metrics: null`**
  (`::test_no_framework_inherits_a_metric_set_its_engine_cannot_consume`). Each scope block keeps its
  `import: sonair.<engine>_classification` line.
- **A config feeds the model through `Stream(source=…, ops=!ref:preprocess)`:** the HuggingFace source does not
  tensorize. `preprocess` is defined once and reused for both splits; torch chains end in `ToTensor`; Keras chains
  stop before it and do not normalize for `keras.applications`.
- **A loader kwarg `recordstream.loaders.loader_slots` bakes (`persistent_workers`) needs a constructor knob;** an
  unbaked one (`multiprocessing_context`) arrives by broadcasting.
- **The five extra-gated example blocks stay commented out** (tensorflow, fastai, huggingface, jax, mlx;
  `tests/test_examples_load.py`). The sweep overlay is where they run.

### Registrations and discovery

- **Register upstream classes; never reimplement one (§2).** The only shims are for what cannot be registered as it
  is: `SigmoidFocalLoss` and `SparseF1Score`.
- **One registration module per engine API, each with its own entry point (§2, §4);** there is no
  `tensorflow_classification.py`. A new loss or metric goes in the `_CLASSIFICATION_*` tuple AND the literal
  `__all__` (`tests/test_categories.py`, `tests/test_keras_classification.py`).
- **Every registering module gets its `confluid.configurables` entry point in the SAME change:** entries are modules,
  never `module:attr` (`tests/test_entry_points.py`).
- **Every class carries `task`, `role` and `framework` tags:** `framework` is the API the class is wired to — the
  TensorFlow classes are `keras`, the fastai losses `torch` (`tests/test_categories.py`).
- **torchmetrics register with `broadcast="declared"`, and `classification_torch.py` imports
  `sonair.torch_classification` ON PURPOSE** (`tests/test_metric_broadcast.py`).
- **A registration module imports its framework at module level ON PURPOSE:** a missing engine drops its whole set.
- **Keras is imported through `sonair._keras` or `recordstream.keras` and used as `keras.losses.X`;** never
  `import keras` / `from keras.losses import X`. Every crossentropy on this logits head takes `from_logits=True`
  (`tests/test_keras_classifier.py::test_the_default_loss_reads_its_input_as_logits`).

### Task pipeline

- **A sequence as the first target means multi-label (§3).** There is no `multilabel:` knob.
- **Train targets are walked AT MOST ONCE,** for the label fit, `num_classes` and the weights. *(unpinned)*
- **A concrete model's head is authoritative for `num_classes`;** eval reads the count off the model. A `LabelMap`
  is fitted on train only and reloaded on eval, never refit
  (`tests/test_classification_trainer.py::test_concrete_model_num_classes_is_authoritative`,
  `tests/test_classification_evaluator.py::test_string_targets_encoded_via_checkpoint_class_names`).
- **`loss_fn` / `metrics` default to `None` and resolve before the balancing probe (§3);** a wired one is never
  replaced (`::test_an_explicitly_wired_loss_is_never_replaced`).
- **Class weights: recordstream computes the statistic, the family hook `apply_class_weights()` injects it**
  (`::test_the_weight_STATISTIC_comes_from_recordstream`, `::test_balancing_hooks_are_overridable_per_framework`).
- **There is no sonair collate.** `_targets` picks float multi-hot or explicit int64
  (`::test_the_classifier_names_int64_for_single_label_targets`); a new target shape is a recordstream primitive plus
  a branch here.
- **Predictions are `ClassificationOutput`, never raw logits** (`tests/test_predictions.py`).
- **Call bare `flow(x)`, with no `isinstance(x, Fluid)` guard, and flow the model unconditionally.** A guard stays
  only to read `.target` / `.kwargs`, to pass runtime kwargs, or to catch a bare `type`
  (`tests/test_keras_classifier.py::test_a_live_model_is_left_exactly_as_it_arrived`).

### Slots, metrics, outputs

- **Every slot flowed at run time is `Partial[T]` (§8):** never `Any`, never `Union[X, Fluid]`. A `model` slot names
  its framework's module type, or a union alias where two types meet (`tests/test_lazy_slots.py`).
- **`trackers` is a constructor param (§16),** `Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`,
  stored verbatim. There is no `logger:` slot. `callbacks` is `Optional[List[...]]`, not `Iterable`
  (`tests/test_tracking_parity.py`).
- **Every backend declares `metric_names` (§11):** default names are words every engine can produce (`accuracy`,
  `f1_macro`); never rename one a user wrote.
- **Per-split metrics are combined only through `matrainer.metric_slots`:** matrainer owns the merge. Who serves
  which split is `tests/test_metric_slots.py::SERVED`, checked in both directions. Never re-run the model in eval
  mode for train metrics (§12).
- **`trained_model`, `computed_metrics` and `class_names` are read-only `@property @output`s that raise before a
  run;** `model` is `Mandatory` (`tests/test_classification_trainer.py`, `tests/test_classification_evaluator.py`).

### Models

- **A wrapper subclasses its engine's model base (§7).** Never write `getattr(self.model, "model", self.model)`.
- **Every model builds once and caches:** `solidify()` runs more than once per run
  (`::test_flowing_a_LIVE_model_builds_it`). `TimmModel` does no work in `__init__`, builds into the public read-only
  `classifier` (a property over `_modules["classifier"]`), shares one cache between `solidify()`, `backbone` and
  `forward`, and forwards its knobs to `timm.create_model` unchanged (`tests/test_timm_classifier.py`,
  `tests/test_final_config_roundtrip.py`).
- **A wrapper with a random build seeds at build time and does not restore the RNG (§15);** `TensorFlowModel` has no
  seed (`::test_the_seed_actually_reproduces_the_weights` and its keras and huggingface twins).
- **`model_refs` reads stored config only:** `[]` when nothing external was loaded, entries built with
  `hf_model_ref` / `file_model_ref` (`tests/test_model_refs.py`).
- **The `convnet/` package (§5):** each implementation is `<framework>_convnet.py` → `*ConvNet` and IS its
  framework's module type; all share one knob set, `seed` included, and read `input_shape` as `(H, W, C)`;
  `__init__.py` imports nothing; `TorchConvNet` serves all three torch backends; `huggingface` gets no convnet
  (`tests/test_convnet_spec.py`, `tests/test_torch_convnet.py`).
- **A raw-`tf.nn` module never uses `tf.initializers`, `tf.keras`, `tf.losses`, `tf.metrics` or `tf.optimizers`
  (§10)** (`tests/test_tensorflow_convnet.py`).
- **`sonair/graphs/*.model.yaml` are the flow graphs a model package is written from,** shipped as package data. The
  stages are declared by the config that writes the package (`examples/package_timm.yaml`), never in the graph. The
  graph prepares the picture with recordstream's ops into its own entry (`model_input`) and gives the same pixels as
  the training example's `preprocess`; the resize writes the `model` frame (`ResizeDetection(frame=)`)
  (`tests/test_staged_package.py::test_the_picture_is_prepared_as_the_training_example_prepares_it`).

### Datasets

- **The folder-per-class format lives here:** it is a classification convention. `ImageFolderSource` forwards the
  whole source protocol, `project` included (`tests/test_image_folder.py::TestTheDelegateKeepsItsReadersEfficiency`).
- **`ImageFolderSink(delete_original=…)` keeps all five guards** (`::TestDeleteOriginalIsAMove`): off by default; the
  original is deleted only after the new file exists; never when source and destination are the same file; a failed
  removal leaves the write standing; a record with no source path is written without moving anything.
- **`ImageFolderSink` is a recordstream `DatasetStorage`:** what a sink writes is its type, and it writes every record
  as a dataset its reader reads back (`::test_the_writer_says_by_its_type_that_it_writes_a_dataset`); it names
  that reader for a host, `read_by`: `sonair.image_folder.ImageFolderSource`.

### Evaluation

- **`ClassificationEvaluation` SCORES records and predicts nothing:** the stream it is given predicts (a `ModelPredict`
  step, `kind: classification`), so every model is evaluated the same way. It is no backend's evaluator — a backend's
  `test` task stays its own. Its numbers come from ONE confusion over every record; `accuracy`, `f1_macro` and
  `top5_accuracy` are torchmetrics' `MulticlassAccuracy` / `MulticlassF1Score` at their default `average="macro"`,
  so they equal the training's `val/accuracy` and `val/f1_macro`; `overall_accuracy` is the share of all records
  (`tests/test_classification_evaluation.py::TestTheNumbers`).
- **It is a `matrainer.evaluation.Evaluation`, tagged `role="evaluation"`:** the folder `<run>/evaluation/<name>/`,
  `summary.yaml`'s common part, `records.csv`, the record loop and the whole-folder write are matrainer's (its
  `docs/evaluation.md`); this class keeps only its settings, its scoring and its tables — never a folder constant, a
  CSV writer or a record loop of its own (`tests/test_classification_evaluation.py::TestTheFolderItWrites`).

### Sweep

- **`examples/sweep/sweep.yaml` is the 13-cell matrix, `all_backends.yaml` its overlay;** the driver is
  `matrainer sweep backends|trackers|all` (`tests/test_sweep_config.py`).
- **In the overlay:** a framework block is restated in full (`include:` does not deep-merge scope blocks); the
  per-engine `!scope:model=convnet` nests inside its framework block; tracker blocks use `!ref:experiment_name` /
  `!ref:run_name`; only metrics every engine can produce are asked for.

### Packaging and release

- **`pip install sonair` installs no framework.** Each Keras-family extra names its own engine; `_BACKEND_NAMES`
  stays in step with the extras (`release.yml` smoke test,
  `tests/test_cli_frameworks.py::test_every_framework_names_a_declared_pip_extra`).
- **`fastcore<2` and `fastprogress<1.1` are upstream breaks, not hardcoded versions:** the symptoms are in
  `pyproject.toml`, their removal in the workspace `TASKS.md`.
- **Releases go through the hand-written `.github/workflows/release.yml`.** README links are absolute GitHub URLs
  (`tests/test_docs_links.py`); the newest CHANGELOG entry is the declared version (`tests/test_packaging.py`); the
  wheel ships the configs and graphs (`tests/test_wheel_ships_configs.py`).
- **No file names a private project or a company, and the docs name no project that depends on this one**
  (`tests/test_no_private_names.py`).

## Standing user rulings

- The framework axis is the training engines: one module per engine, as the table in "Structure" lists them. A new
  engine joins the list; it never replaces one.
- Each release raises every workspace floor, core and extras, to the newest release and runs the suite there; a
  dependent's next release raises its `sonair>=` the same way.
- `huggingface` reports no training metrics by default: a second forward pass over the train split per epoch is not
  paid. If it lands it is a `train_metrics` slot that is off unless wired (`TASKS.md`).

## Working on it

- **Gates:** from this folder `../.venv/bin/isort .`, `../.venv/bin/black .`, `../.venv/bin/flake8`; mypy from the
  workspace root; `pytest` here. After touching an entry point or a `_CLASSIFICATION_*` tuple:
  `uv pip install -e ./sonair --no-deps` from the workspace root.
- **A suite skips without its extra** (fastai, huggingface, jax, mlx, tensorflow): install the extra before trusting
  a change there.
- **TF-engine tests skip unless Keras runs on TensorFlow (§6):** `tests/test_on_the_tensorflow_engine.py` runs them in
  a process of their own, so a full run and CI cover them; a new `test_tensorflow_*.py` joins by its name.
  By hand: `KERAS_BACKEND=tensorflow pytest tests/test_tensorflow_*.py tests/test_convnet_spec.py`.
  Never add a module-level `importorskip` to those files.
- **Leave the TF-first import in `tests/conftest.py`:** never delete it or make it unconditional, and keep
  `multi_label=True` in `test_auc_is_the_metric_that_carries_from_logits`. The conftest docstring says why.
- **CI (`.github/workflows/ci.yml`) runs `mypy .` here with only this project's extras:** every extra-gated import
  is listed in `[[tool.mypy.overrides]]`. `--cov-branch` is required (`tests/test_coverage_config.py`).
- **A new constructor param on any classifier makes a consumer's generated examples stale:** regenerate them in
  the same change, and revert files where only the date stamp changed.
