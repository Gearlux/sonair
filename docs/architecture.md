# Architecture Decisions

Why sonair is shaped the way it is. Each record answers one "why does this exist?" question as
**Context → Decision → Consequences → Example → What you may change**, and states the decision as it stands.

This file is design *rationale*. How to USE a mechanism belongs in the user docs:
[training backends](frameworks.md) and the [README](../README.md). The rules an agent follows are `AGENTS.md`.

---

## 1. Backends are a table written out, not a registry module

**Context.** The training engine is a dimension of the CLI. The first implementation generated the CLI from a
registry: a `Framework` dataclass with `implemented` / `target_module` / `install_hint` properties, a `BY_NAME`
index and a `frameworks.py` module. That indirection made the one working backend harder to read than plain code,
and it added no behaviour the plain version lacked.

**Decision.** No registry module. `sonair/cli.py` holds one dict, `FRAMEWORKS`, written out row by row: the
backend's name → its description and the module that registers its losses and metrics. How the CLI uses the table
is §1b.

**Consequences.**

- A backend is greppable: its name leads to one row, not to a factory that synthesizes it.
- A backend that is not built is absent from the table. There are no stub or template rows.

**Example.**

```python
FRAMEWORKS: Dict[str, Framework] = {
    "keras": Framework("Keras 3 — one API over PyTorch / TensorFlow / JAX (set KERAS_BACKEND to pick).",
                       "sonair.keras_classification"),
    "jax":   Framework("JAX — a jitted optax loop over a Flax model (functional transforms)."),  # nothing to register
}
```

**What you may change.** Add rows. Do not reintroduce a registry module, and do not give a backend properties a
dataclass could express but no real backend needs: generalise from what the written-out backends have in common.

### 1a. The backend sub-apps were generated from a table

One sub-app per backend, built by a factory from a table of two values (description, registrations module), with
per-backend behaviour kept out of the table. Replaced by §1b, which keeps the table and that rule and drops the
sub-apps.

### 1b. The backend is a flag: three verbs, one table

**Context.** With a subcommand per backend (`sonair keras train cfg.yaml`), eight backends mounted 24 commands. Each
did the same thing: import the backend's registrations module, dispatch the verb, and append
`--scope framework=<backend>`. The verb never *selected* a backend; the config's `!scope:framework=<name>` block
did. Two things followed, both measured:

1. **Nothing compared the verb to the config.** `sonair keras train <a config with no keras block>` resolved to
   `LightningClassifier`, imported the Keras loss set, and trained, silently. So did any typo.
2. **The sub-apps differed in two values**, a name and a registrations module. That is a dict.

liquifai already binds `--KEY VAL` for any dimension a config declares (`flags.bind_dimension_flags` →
`confluid.discover_dimensions`), so the subcommand layer only spared the user a flag the layer below provided.

**Decision.**

- Three verbs (`train`, `evaluate`, `predict`) plus `sonair frameworks`; the backend is `--framework <name>`. The
  verbs are built once for all backends, so a new row of `FRAMEWORKS` adds no command.
- The machinery is `matrainer.cli` (`make_trainer_app`, `trainer_main`; matrainer's record 10). `sonair/cli.py` is
  the table, the verb help texts and those two calls.
- `--framework` is **rewritten** to `--scope framework=<name>` (`normalize_framework_flag`), not appended. liquifai
  binds the flag only for *declared* dimensions, so against a config with no `framework` blocks a bare
  `--framework keras` would be read as a config override; rewriting makes it mean one thing either way.
- The check the verb could never do lives one layer down: confluid raises when an active scope value matches no
  block, and lists the values the document declares.

**Consequences.**

- **The CLI imports registrations only for a backend named on the command line** (`register_frameworks`). There is
  no safe guess: importing the default's set would drag torch into a keras-only install. So each scope block keeps
  its `import: sonair.<engine>_classification` line, which is what registers the set on a bare run. A block without
  it fails with a loud `UnknownClassError` on a bare registered name, not with a wrong result.
- **The default backend is a block like every other, named by `default_scopes: [framework=lightning]`.** The
  confluid check binds the default too, so a config states which backends it supports and which one it means.
- **Per-backend behaviour stays out of the table.** The Keras engine pin (§6) would be a third column that is
  `None` seven times out of eight; it is `pin_keras_backend`, called by `trainer_main`.

**Example.**

```bash
sonair train cfg.yaml --framework keras     # the config's `!scope:framework=keras` block
sonair frameworks                           # what the backends are
```

```python
app = make_trainer_app(name="sonair", description="…", frameworks=FRAMEWORKS, verb_docs={...})

def main() -> None:
    # requested framework → engine pin → registrations → flag rewrite → app.run()
    trainer_main(app, FRAMEWORKS)
```

**What you may change.** Add rows to `FRAMEWORKS`. Do not reintroduce a backend subcommand, do not grow `Framework`
to carry per-backend *behaviour*, and do not add CLI machinery to `sonair/cli.py`: it goes into `matrainer.cli`.

---

## 2. The framework axis: an explicit tag, with MRO inference as fallback

**Context.** Sonair registers off-the-shelf losses and metrics rather than wrapping them: `torch.nn.CrossEntropyLoss`,
the `torchmetrics.classification.Multiclass*` family. The tags `task="classification", role="loss"` say **what a
class is for**, never **which engine it runs on**. With a second backend that is wrong by construction: a picker
asked for "a classification loss" offers `torch.nn.CrossEntropyLoss` to a Keras trainer, and the config fails at
run time with a type error far from its cause.

**Decision.** `framework` is a **third orthogonal axis** of confluid's registry, beside `task` and `role`: an
explicit tag first, MRO inference as a consumer-side fallback.

The unit is the **API, not the tensor runtime**: a `keras.losses.Loss` is `"keras"` whether Keras runs on
TensorFlow, JAX or PyTorch, because the API decides whether a trainer can consume it.

**Consequences.**

- confluid stamps `__confluid_framework__`, indexes `_by_framework`, and takes `framework=` among
  `list_classes`'s intersecting filters. It is **not** folded into `category`, which stays `f"{task}_{role}"`.
- **Explicit, not inferred**, for the same reason `role` is: a `register()`-ed builder *function* has no MRO to
  read. Inference exists only as a consumer-side fallback for untagged classes.
- **Exclusion requires two claims.** A candidate that declares no framework is never filtered out, and a runnable
  that declares none filters nothing. An untagged project behaves as before: the axis is opt-in per class.
- **Framework is enforcement, task is guidance.** A discovery service may offer cross-*task* options, ranked after
  the preferred tier ("a model is a model"). Cross-*framework* options are not offered at all: they cannot run.
- **One registration module per engine API** (`torch_classification.py`, `keras_classification.py`,
  `fastai_classification.py`), each its own `confluid.configurables` entry point. The tag alone is not enough: on a
  torch-only install the Keras module fails to import and the scanner skips it, so the registrations are absent
  because the engine is. The import cost is also paid only by whoever installed that backend.
- **The entry-point list is derived from the tree by a test.** Forgetting an entry point costs nothing a developer
  notices: a dotted path in YAML imports the module itself, so configs and runs keep working, and only discovery
  goes blind, by *offering fewer options*. Eight registering modules of five backends once shipped without one.
  `tests/test_entry_points.py` finds the expectation by `ast`-scanning the package for `@configurable` classes and
  `configurable(...)` / `register(...)` calls. It is static on purpose: no venv has every backend installed, so an
  import-based scan would check only the local extras.
- **The registry is keyed by class NAME, which curates the set.** Keras publishes thirteen names under both
  `keras.losses` and `keras.metrics` (`BinaryCrossentropy`, `Hinge`, `KLDivergence`, …); registering both spellings
  would silently overwrite the loss with the metric, so the Keras metric set omits the duplicates. A second
  curation: `keras.metrics.Accuracy` wants already-argmaxed class ids and the `PrecisionAtRecall` family sweeps
  thresholds over `[0, 1]` with no `from_logits` knob, so against this project's raw-logits head they report a
  wrong number instead of failing. Neither exclusion blocks anything: registration governs DISCOVERY, and
  `!class:keras.metrics.Accuracy` still resolves from YAML.

**Example.**

```python
# tag at registration — classes and builder functions alike, one module per engine API
register(nn.CrossEntropyLoss, task="classification", role="loss", framework="torch")              # torch_classification.py
register(keras.losses.BinaryCrossentropy, task="classification", role="loss", framework="keras")  # keras_classification.py

list_classes(task="classification", role="loss", framework="keras")   # -> no torch losses
```

**What you may change.** Tag a class's framework whenever it is engine-bound; leave it off when it is not (a
pure-python op, a path-based source). Add an engine by adding a `<framework>_classification.py` and its entry
point, not by widening an existing module. Do not fold framework into `category`, and do not make an untagged
class excluded by default: the opt-in asymmetry is what lets untagged projects keep working.

---

## 3. Task defaults are sentinels, resolved at `initialize()`

**Context.** A minimal config trains without naming a loss or a metric set. The obvious spelling is a live default
in the constructor signature (`loss_fn=nn.CrossEntropyLoss()`). Multi-label targets break it: they need a
*different* loss (`BCEWithLogitsLoss` over a float multi-hot `[N, C]`, not `CrossEntropyLoss` over int64 ids `[N]`)
and a *different* metric family (`Multilabel*` sized by `num_labels`, not `Multiclass*` sized by `num_classes`).
Which one is right is a property of the DATA, which is first read in `initialize()`. A live default also destroys
the information needed to fix it later: once the slot holds a `CrossEntropyLoss`, nothing can tell whether the user
asked for it. Overwriting it discards a deliberate choice; leaving it trains a multi-label model on the wrong loss.

**Decision.** `loss_fn` and `metrics` default to **`None`**, a sentinel meaning *not chosen*, not *no loss*.
`_resolve_task_defaults()` (the matrainer family base's) fills a `None` slot from the task hooks once
`initialize()` has set `self.multilabel` from the first target, and is a no-op for anything already set. The hooks
are `_default_loss()` / `_default_metrics()` in `classification_torch.py` and `_default_keras_loss()` /
`_default_keras_metrics()` in `classification_keras.py`. `_metric_flow_dims()` returns `{"num_labels": n}` or
`{"num_classes": n}` for `build_metric_collection`.

**Consequences.**

- A wired loss or metric is never replaced, whatever the data looks like
  (`::test_an_explicitly_wired_loss_is_never_replaced`).
- The defaults are right for both target shapes with no `multilabel:` knob to keep in step with the dataset.
- The slots are `None` between construction and `initialize()`. The step functions therefore call
  `_resolve_task_defaults()` themselves, so a directly invoked `training_step` (tests, a custom loop) still works.
- Resolution ORDER matters inside `ClassificationBase._initialize_fit`: the class-balancing probe asks
  `accepts_class_weights()`, and an unresolved `None` loss answers "cannot be balanced". Resolution comes first.

**Example.**

```python
# sonair/classification_torch.py — the hooks `_resolve_task_defaults()` fills a `None` slot from
def _default_loss(self) -> nn.Module:
    return nn.BCEWithLogitsLoss() if self.multilabel else nn.CrossEntropyLoss()

def _default_metrics(self) -> MetricsSpec:
    if self.multilabel:
        return {"accuracy": PartialClass[Metric](MultilabelAccuracy), ...}
    return {"accuracy": PartialClass[Metric](MulticlassAccuracy, top_k=1), ...}   # `accuracy`: see §11
```

**What you may change.** Add task-shaped defaults to the hooks: they are the one place that answers "what does this
data need?". Do not reintroduce a live default in a constructor signature, and do not add a `multilabel:` config
knob: the target item type already says it, and a knob could disagree with the data.

---

## 4. The TensorFlow backend exists only for its own loop

**Context.** Does `--framework tensorflow` need a runnable at all? `KERAS_BACKEND=tensorflow sonair train cfg.yaml
--framework keras` already runs the identical config on TensorFlow, because Keras 3 IS `tf.keras` in
TensorFlow >= 2.16. A backend whose only content is "the Keras backend again" would make the project's central
claim, that a backend costs almost nothing, true by tautology instead of by evidence.

**Decision.** The backend exists only for what Keras 3 does not expose:

- a `tf.data` pipeline (`Dataset.from_generator` over the same `RecordSequence`, plus `prefetch`);
- `tf.GradientTape` under `@tf.function`, which is what makes `jit_compile` (XLA) a knob;
- the SavedModel export.

That loop is `matrainer.tensorflow.TensorFlowRunnable` (`_dataset`, `_train_step_fn` / `_eval_step_fn` /
`_predict_step_fn`, `_export`). `TensorFlowClassifier` is `(ClassificationKerasHooks, TensorFlowRunnable)` and adds
only its flat constructor. The classification half is the hooks it shares with `KerasClassifier` (§13); how the two
classes relate is §9.

**Consequences.**

- The tag is `framework="keras"`, not `"tensorflow"`: the axis names the API a class is wired TO (§2), and this
  class is wired to `keras.losses`, `keras.metrics` and `KerasModel`. It joins the Keras picker.
- There is **no `tensorflow_classification.py`**. A second module would register the same `keras.losses` classes
  under a second framework tag, and a bare `!class:SparseCategoricalCrossentropy@role=loss` would become ambiguous
  wherever a discovery service bootstraps every entry point.
- The constructor **restates every parameter** and takes no `**kwargs`. Static introspection (`to_pydantic` → form
  specs, tool schemas, editor widgets) reads the signature; `**kwargs` would type-check and erase the config
  surface (`tests/test_tensorflow_classifier.py::test_the_constructor_mirrors_the_keras_backends_knobs`).
- The default metrics are objects, not the `"accuracy"` alias. `compile()` resolves that alias *contextually*,
  against the loss and the target shape. A hand-written loop has no `compile()`, and
  `keras.metrics.get("accuracy")` returns the elementwise-equality function, which reports `0.0` forever against a
  raw-logits head. So `_default_keras_metrics` returns the concrete classes `compile()` would have chosen, and
  `ClassificationKerasHooks._as_metric` maps the alias the same way
  (`::test_the_accuracy_alias_resolves_the_way_compile_would`).

**Example.**

```python
# matrainer/tensorflow/loop.py — TensorFlowRunnable._train_step_fn
@tf.function(jit_compile=True if self.jit_compile else None)
def train_step(x, y):
    with tf.GradientTape() as tape:
        logits = _call_network(network, x, training=True)
        loss = loss_fn(y, logits)
    variables = network.trainable_variables
    optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
    for metric in metrics:
        metric.update_state(y, logits)
    return loss
```

**What you may change.** TensorFlow-specific behaviour (a distribution strategy, another export format) goes into
matrainer's loop base. Classification behaviour goes into `ClassificationKerasHooks`, where both Keras-family
backends get it. Do not add a `tensorflow_classification.py`.

---

## 5. A backend adds a module only when it adds a wiring surface

**Context.** With one backend, "a backend is a runnable + a model wrapper + a loss set" looked like the shape of
the thing. Then backends arrived that need only the first. The temptation was symmetry: the same three files for
every backend. That is duplication: a zoo wrapper over `tf.keras.applications` would be `KerasModel` with the class
name changed, and a `fastai_model.py` would be `timm_model.py` again, because fastai *is* torch.

**Decision.** A backend contributes a module only where it contributes something a config can WIRE.

| Backend | Runnable | Zoo wrapper | Conv net (`convnet/`) | Loss/metric set |
|---|---|---|---|---|
| `lightning` | `lightning_classifier.py` | `timm_model.py` | `torch_convnet.py` | `torch_classification.py` |
| `torch` | `torch_classifier.py` | *reuses `TimmModel`* | *reuses `TorchConvNet`* | *reuses the torch set* |
| `keras` | `keras_classifier.py` | `keras_model.py` | `keras_convnet.py` | `keras_classification.py` |
| `tensorflow` | `tensorflow_classifier.py` | `tensorflow_model.py` | `tensorflow_convnet.py` | *reuses the Keras set (§4)* |
| `fastai` | `fastai_classifier.py` | *reuses `TimmModel`* | *reuses `TorchConvNet`* | `fastai_classification.py` |
| `huggingface` | `huggingface_classifier.py` | `huggingface_model.py` | *none* | *none: the model computes its own loss* |
| `jax` | `jax_classifier.py` | *none: no zoo* | `flax_convnet.py` | *none: optax ships functions, not classes* |
| `mlx` | `mlx_classifier.py` | *none: no zoo* | `mlx_convnet.py` | *none: `mlx.nn` losses are named, not tagged* |

**fastai** gets a loss module because its `*Flat` family is new wiring. It is tagged `framework="torch"`, because a
Lightning run consumes those losses just as well.

**tensorflow** gets a model module because the rule excludes a duplicate *zoo wrapper over `keras.applications`*
and nothing else. `TensorFlowModel` loads a **SavedModel** (`tf.saved_model.load`): the format Kaggle Models serves
and any `model.export()` writes. (`tensorflow-hub` is unused on purpose: its last release is 2024-01-30.)
`TensorFlowConvNet` is the shared conv spec in raw `tf.nn` ops on a `tf.Module`. Both are tagged
`framework="keras"`: `TensorFlowClassifier`, the only trainer that consumes them, declares `"keras"` itself (§2),
and a `"tensorflow"` tag would hide both from the one picker that should offer them. A record's reasoning is scoped
to what it examined: "no `TensorFlowModel`" was a conclusion about zoo wrappers, not a ban on the module.

**The conv nets are a package, apart from the zoo wrappers.** A zoo wrapper exists to reach somebody else's
weights; its knobs are about the zoo (a Hub id, `pretrained`, a SavedModel path). A conv net implements
[`convnet/spec.py`](../sonair/convnet/spec.py) and wraps nothing; its knobs are the architecture (`widths`,
`dropout`, `seed`), and it exists for a claim about the *other* conv nets: every framework implements the same
network. So:

- Every implementation of the spec lives in `sonair.convnet`; the zoo wrappers stay at the top level, one
  `<backend>_model.py` each. Package membership says "this is a spec implementation", which a flat directory could
  not: the JAX and MLX ones looked like zoo wrappers, because those backends have none to be told apart from.
- **The filename names the class**: `<framework>_convnet.py` → `*ConvNet`. Naming the modules for the framework
  alone (`keras.py`, `flax.py`) was tried and rejected: every other module here is named for the class it exports,
  so the package became the one place where `ls` and `grep KerasConvNet` disagreed. `spec.py` exports no class.
- **Batch norm averages at one pace** (`spec.BATCH_NORM_UPDATE`, passed by all five): the engines' own defaults differ
  tenfold, which the parameter count does not see, and the slow one scores a short training on averages still near
  their start (`tests/test_convnet_spec.py::test_batch_norm_averages_at_the_specs_pace_in_every_implementation`).
- **The classes are `*ConvNet`, not `*Model`**: "Model" would say they wrap somebody's weights.
- **Each conv net IS its framework's module type** (§7, §8): `TorchConvNet` a `torch.nn.Module`, `KerasConvNet` a
  `keras.Model`, `TensorFlowConvNet` a `tf.Module`, `FlaxConvNet` an `nnx.Module`, `MlxConvNet` an `mlx.nn.Module`.
- **`sonair/convnet/__init__.py` imports nothing.** `sonair/__init__.py` resolves every backend-owned name lazily
  so a Keras-only install never imports torch. A re-exporting `__init__` would import keras, tensorflow, flax and
  mlx the moment anything in the package, the dependency-free `spec.py` included, is touched.
- **`input_shape` is `(H, W, C)` in all five**, so one config line drives any of them. `TorchConvNet` is the one
  channels-FIRST implementation and still reads the knob that way. Reading it as NCHW would build `Conv2d(224, …)`
  instead of `Conv2d(3, …)`: runnable, silently another network (`tests/test_torch_convnet.py` pins
  `in_channels == 3`).
- **Five conv nets for eight backends, and neither shortfall is a gap.** `lightning`, `torch` and `fastai` all take
  `TorchConvNet`, for the reason they share `TimmModel`; `tensorflow` can take `KerasConvNet` too. `huggingface`
  has none on purpose: `transformers.Trainer` calls the model with `labels=` and subscripts `outputs["loss"]`. A
  conv net returning bare logits does not meet that contract, and meeting it would mean a `PreTrainedModel`
  subclass with a `transformers` config: the zoo machinery the spec exists to avoid.
- `TorchConvNet` buys nothing for torch *users* (`TimmModel` reaches about a thousand pretrained backbones). It
  buys the **comparison**: the from-scratch baseline on the framework everything else is measured against.

Two MLX specifics shape `MlxConvNet`, both measured:

- `nn.Module.valid_parameter_filter` ends in `and not key.startswith("_")`, so the lazily built network lives in
  the **public** attribute `net`. As `_model`, the name its Keras twin uses, it is filtered out of `parameters()`:
  the optimizer sees nothing, and the loop applies gradients to an empty tree forever without an error.
- MLX carries train/eval as module **state**, not as a per-call argument, so `__call__(x, training=None)` leaves
  the mode alone by default. A `training: bool = False` default would flip the network to eval on every forward,
  including the one `nn.value_and_grad` makes inside the training step, which passes no flag. The classifier sets
  the mode once per phase instead.

**Consequences.**

- A SavedModel needs two branches, both measured. A `tf.Module` has no `keras.Model.export`, so
  `TensorFlowRunnable._export` branches on the capability and falls back to `tf.saved_model.save` with an
  explicitly traced signature. And `tf.saved_model.load` restores tracked DATA, not the Python class, so
  `tf.Module.variables`, a computed property, is **gone** from the restored object: `_restored_trainable_variables`
  (`tensorflow_model.py`) takes the declared list when there is one and otherwise walks the trackable tree. Without
  it every exported SavedModel would look un-fine-tunable.
- `_BACKEND_NAMES` in `sonair/__init__.py` has a lazy name per wiring surface, not three per backend.
- The asymmetry is visible in the docs: the "what each layer owns" table of `docs/frameworks.md` says *sometimes*
  for the model wrapper, the conv net and the loss set.
- This is the strongest evidence for the project's own claim: the `fastai` block of
  `examples/train_efficientvit_b0_mnist.yaml` changes the runnable class and its metric names, and reuses the
  model, the preprocessing chain, the batch shape and the trackers verbatim.

**Example.**

```yaml
# the whole cost of the fastai backend, in config
fastai: !scope:framework=fastai
  import: sonair.fastai_classification
  runnable: !class:sonair.FastaiClassifier
    metrics: [accuracy, f1_macro]         # NAMES: fastai metrics are plain functions
  val_metrics: null                       # the torchmetrics above have no reader here
```

```yaml
model: !lazy:sonair.KerasModel      # keras_model.py            — a keras.applications backbone
model: !lazy:sonair.KerasConvNet    # convnet/keras_convnet.py  — the shared spec, wrapping nothing
model: !lazy:sonair.FlaxConvNet     # convnet/flax_convnet.py   — the same spec, in flax.nnx
```

**What you may change.** Add a model wrapper or a loss module when the backend introduces one: a zoo wrapper is
`<backend>_model.py` at the top level, a spec implementation `<backend>_convnet.py` in `convnet/`. Do not add a
module for symmetry: a wrapper that differs from an existing one only by name is a rename. Do not flatten the
package back to the top level, do not rename a module away from the class it exports, and do not add a conv net
that is not an instance of its framework's own module type.

---

## 6. `KERAS_BACKEND` is pinned in three places, on purpose

**Context.** Keras 3 binds its compute engine ONCE, at import time, from `KERAS_BACKEND`. `recordstream.keras` sets
a default: the first engine *installed*, in the order torch → tensorflow → jax. That is right for a Keras run (any
engine will do) and wrong for `TensorFlowClassifier`, whose `tf.GradientTape` loop cannot differentiate a
torch-backed `keras.Model`. On a machine that also has `sonair[lightning]` the default is `torch`. Left alone, the
failure surfaces deep inside the tape, minutes into a run, and says nothing about import order.

**Decision.** Two pins, each covering an entry path the other cannot reach, and a check that turns any remaining
miss into one clear line.

1. **`matrainer.cli.pin_keras_backend`**, the CLI path, called by `trainer_main` for `--framework tensorflow`. It
   runs before liquifai resolves the config: resolving `!class:sonair.TensorFlowClassifier` *imports* the runnable,
   and therefore keras. A verb handler would be too late.
2. **`sonair/_tensorflow.py`**, the import path, for callers that never touch this CLI
   (`recordstream run cfg.yaml --scope framework=tensorflow`). It also re-exports `keras`, `keras_backend` and
   `RecordSequence`, so a TensorFlow-touching module takes all of them from ONE module. That removes an ordering
   hazard instead of documenting it: isort sorts `sonair._keras` *above* `sonair._tensorflow`, and a
   `recordstream.keras` line into the third-party group above every `sonair` line, so importing either from its
   usual home would load keras before the default meant to steer it. Measured: with the variable unset,
   `import recordstream.keras` leaves it at `torch`.
3. **`TensorFlowRunnable.run()` → `_require_tensorflow_backend()`**, the check. If keras is bound to another
   engine it raises, naming the engine it found and the variable to set in a fresh process.

Both pins use `setdefault`, so an explicit `KERAS_BACKEND=jax` still wins and is then *reported* by the check.

**Consequences.**

- The import ordering in `tensorflow_classifier.py` is load-bearing, so tests read the module as TEXT
  (`tests/test_tensorflow_classifier.py::test_keras_is_imported_through_the_tensorflow_boundary` and its two
  neighbours). They run even where TensorFlow is absent: those are the machines that can break the ordering.
- **One engine per process** is inherited from Keras. A full test run binds torch first, so the TensorFlow loop
  tests skip and run as their own invocation (`AGENTS.md` → "Working on it"). A marker that pretended otherwise
  would report coverage that never executed.

**Example.**

```python
# sonair/_tensorflow.py — the setdefault MUST precede both imports
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import tensorflow as tf                                                   # noqa: E402
from recordstream.keras import RecordSequence, keras, keras_backend       # noqa: E402
```

**What you may change.** Add a pin for a further entry path if one appears. Do not replace `setdefault` with an
assignment (it would silently override a deliberate choice), and do not drop the `run()` check because "the CLI
already sets it": the check is what makes the pins debuggable when they miss.

---

## 7. A model wrapper subclasses its engine's model base

**Context.** `KerasModel` wraps a `keras.applications` backbone plus a fresh head. As a plain class holding the
built network in an attribute, every call site that wanted to *drive* the network wrote:

```python
network = getattr(self.model, "model", self.model)
network.compile(...)
```

A bare `keras.Model` has **no `.model` attribute** (measured), so that fallback spans two incompatible shapes at
every use. The torch twin needs no such line: `TimmModel` IS an `nn.Module`. Delegating the surface by hand
(`def compile(self, **kw): self.model.compile(**kw)`, and the same for `fit`, `evaluate`, `predict`, `export`,
`save`) was tried first. It works, but it re-declares an interface inheritance gives for free, and every member
added upstream is one the wrapper silently lacks.

**Decision.** The wrapper subclasses its engine's model base: `TimmModel(nn.Module)` ⇒ `KerasModel(keras.Model)`.
`compile`, `fit`, `evaluate`, `predict`, `export`, `save`, `save_weights` and `trainable_variables` are inherited,
and a classifier addresses whatever is wired into its `model` slot with no unwrapping step.

Two members stay hand-written, each for a measured reason:

- **`build(input_shape)`** carries the lazy build. Keras forbids a layer from adding sub-layers once built, so
  creating the network on the first `call()` dies with *"You cannot add new elements of state … to a layer that is
  already built"*. `build()` runs before that first call, which keeps a directly constructed, never flowed instance
  usable. The normal path never reaches it: `flow()` fires `solidify()` first, and the cache makes the second
  trigger free.
- **`output_shape`** is Functional-only; a subclassed model raises `AttributeError` for it. The inner network IS
  functional, so it is one hop.

**Consequences.**

- `KerasModel()` constructs, builds nothing, and validates required config at build time.
- `KerasRunnable._compile()` compiles the WIRED OBJECT, so its Keras-owned state reads back off `self.model`.
- `trained_model` returns the wrapper. The wrapper carries `num_classes`, which an evaluation run reads straight
  off its model slot, so the output docks into a downstream classifier; a bare `keras.Model` never could.
- The `getattr` had doubled as a TYPE escape hatch (it returns `Any`): deleting it surfaced 14 mypy `union-attr`
  errors, because a method call through the `Fluid` arm of `Partial[...]` is rejected. The answer is the
  annotation, not an accessor (one was written and thrown away): the ATTRIBUTE carries the real type
  (`self.model: keras.Model`), the CONSTRUCTOR param keeps the `Partial[...]` marker, the only place it is
  machine-read. What the param's `T` names is §8.

**Example.**

```python
@configurable(task="classification", role="model", lazy=True, framework="keras")
class KerasModel(keras.Model):
    def build(self, input_shape=None):   # the ONE place a subclass may create state
        self.solidify()
        super().build(input_shape)

    def call(self, x, training=False):   # the twin of TimmModel.forward
        return self.model(x, training=training)

# ...so the classifier just drives it, and a bare keras.Model works identically:
self.model.compile(optimizer=..., loss=..., metrics=[...])
```

**What you may change.** Add a member only when inheritance cannot supply it, and say which measured behaviour
forced it. Do not reintroduce `getattr(self.model, "model", self.model)`: if a call site seems to need it, the
wrapper is missing a base class, not a fallback.

---

## 8. A deferred slot names its type; `Partial[Any]` is half a declaration

**Context.** Every backend's `model` is a deferred slot: a config wires `model: !partial:sonair.TimmModel` and the
classifier flows it at run time with the dataset-derived width (`flow(self.model, num_classes=…)`). `Partial[T]`,
that is `Annotated[Union[T, Fluid], "__confluid_partial__"]`, declares it: the marker is machine-read by
`confluid.partial_param_names`, so liquifai's auto deep-flow skips the slot instead of building a target that still
needs a runtime kwarg. Spelled `Mandatory[Partial[Any]]`, the slot declares the deferral and nothing else. Three
arguments were made for leaving it so: the ATTRIBUTE already carries the real type (§7), a narrower `T` buys
nothing in the generated schema for a torch model, and some slots admit two unrelated types. Only the first is a
reason to keep `Any` on the attribute; none is a reason to keep it on the param.

**Decision.** Each backend's `model` param names what that backend accepts:

| backend | slot type | why |
| --- | --- | --- |
| lightning, torch, fastai | `Partial[torch.nn.Module]` | all three run on torch |
| keras | `Partial[keras.Model]` | the class calls `compile`/`fit`/`export` through the slot |
| tensorflow | `Partial[TensorFlowNetwork]` | `Union[keras.Model, tf.Module]`, see below |
| jax | `Partial[nnx.Module]` | `nnx.Optimizer(model, …)` and `nnx.value_and_grad` require one |
| mlx | `Partial[nn.Module]` (`mlx.nn`) | `nn.value_and_grad(model, …)` / `optimizer.update(model, …)` take the module |
| huggingface | `Partial[HuggingFaceNetwork]` | `Union[HuggingFaceModel, torch.nn.Module]`; `_network()` unwraps either |

Six of the eight name their framework's own module BASE, not a concrete sonair class. That works because every
conv net IS its framework's module type (§5), the rule §7 sets for the zoo wrappers: a user's own module fits.

Where two types meet in one slot, the union is a module-level alias with a `#:` comment, never widened back to
`Any`. `TensorFlowNetwork` is the real case: under the TensorFlow engine a `keras.Model` descends
`Layer -> TFLayer -> KerasAutoTrackable`, so it is NOT a `tf.Module`, and the nearest shared ancestor is
`tf.__internal__.tracking.AutoTrackable`, a private API this must not name. `HuggingFaceNetwork`'s second arm is
`torch.nn.Module`, not `transformers.PreTrainedModel`: every `AutoModelFor*` is one, and naming the transformers
class would force a module-level `import transformers` that this backend defers to the methods that need it.

**Consequences.**

- What the narrowing buys differs by arm, both measured. For a torch model it changes NOTHING downstream:
  `confluid.pydantic_export` coerces `torch` / `numpy` types to `Any` (`_OPAQUE_TOP_MODULES`). For the rest it is
  real: `to_pydantic(HuggingFaceClassifier)` offers the wrapper's own config in the `model` field where it offered
  an open `{}`, because `HuggingFaceModel` is `@configurable` and the exporter recurses into it.
- The JSON schema of a narrowed slot loses the "anything goes" arm: `KerasClassifier.model` reports
  `$ref: FluidConfig`, not `anyOf: [{}, FluidConfig]`. Pydantic still VALIDATES a live instance; only the JSON
  projection drops the un-schemable arm. A form-spec consumer sees "wire a config here", which is what the slot is
  for.
- `TensorFlowClassifier` is the only slot where two FRAMEWORKS meet. The arms are told apart where they differ, not
  at the boundary: `_export` on `export` being there, `_restored_trainable_variables` on the declared variable list
  (§5).
- **The narrowing has RUNTIME teeth.** `@configurable` validates constructor kwargs against `to_pydantic(cls)`
  (`confluid.validation.validate_kwargs`), so a live object that is not an instance of the declared type is
  rejected AT CONSTRUCTION instead of failing inside the loop. A `!lazy:` / `!class:` marker is a `Fluid`, and
  deferred fields are validated after the flow, so normal wiring is unaffected. `model` is `Mandatory`: `None` is
  not legal, and 28 test call sites had passed it under cover of `Any`. A test that never touches the model wires a
  cheap legal stand-in: `_NO_MODEL = torch.nn.Identity()` on the torch side, and a `_no_model()` FACTORY returning
  `tf.Module()` in the TensorFlow suite, whose source-only tests must keep running where TensorFlow is absent.

**Example.**

```python
# matrainer/tensorflow/loop.py — the one slot where two frameworks meet
TensorFlowNetwork = Union[keras.Model, tf.Module]

# sonair/tensorflow_classifier.py
class TensorFlowClassifier(ClassificationKerasHooks, TensorFlowRunnable):
    def __init__(self, model: Optional[Mandatory[Partial[TensorFlowNetwork]]] = None, ...) -> None:
        super().__init__(model=model, ...)   # the PARAM declares the deferral; the base stores the ATTRIBUTE (§7)

# ...and everywhere else the type is the framework's own base:
class TorchClassifier(ClassificationTorchHooks, TorchLoopRunnable):
    def __init__(self, model: Optional[Mandatory[Partial[nn.Module]]] = None, ...) -> None:
        super().__init__(model=model, ...)
```

**What you may change.** A new backend picks the type its loop requires and says so; if it needs two, add a
`<Backend>Network` union alias with its `#:` comment. `Partial[Any]` stays legal in confluid for an open slot; no
sonair `model` slot is one. `tests/test_lazy_slots.py::test_no_classifier_declares_its_model_slot_as_lazy_any`
reads the SOURCE: most backends need a framework a default install lacks, so an import-based check would skip
exactly where a copy-pasted slot lands.

---

## 9. A backend is a sibling, not a subclass

**Context.** `tf.keras` **is** Keras 3 in TensorFlow >= 2.16, so the TensorFlow backend and the Keras backend use
the same model wrapper, losses, metrics and batch shape. Making `TensorFlowClassifier` a subclass of
`KerasClassifier` was tried. Two facts about that code argued against it, and neither is a matter of taste:

- Of the seven methods the subclass overrode, **five never called `super()`** (`fit`, `test`, `predict`,
  `_compile`, `_resolve_task_defaults`). A base class whose behaviour is replaced outright carries code reuse, not
  substitutability.
- It **narrowed a precondition**. `_require_tensorflow_backend()` raises where a `KerasClassifier` runs fine, so a
  picker offering "any `KerasClassifier`" can hand out one that cannot run. The framework axis cannot catch it:
  both declare `framework="keras"`.

**Decision.** The two are siblings: neither inherits the other. What they share, they share through bases both
sit on: the classification hooks (`ClassificationKerasHooks`) and matrainer's Keras family base (§13). They differ
in the machinery base: `KerasRunnable` (compile / fit) and `TensorFlowRunnable` (the loop of §4).

**Consequences.**

- `tests/test_tensorflow_classifier.py::test_it_is_not_a_keras_classifier` pins the relationship.
- The agreement on the classification half is pinned by **behaviour**, not structure
  (`::test_the_shared_classification_half_agrees_with_the_keras_backend`): both classes are driven over the
  same string-labelled records and must agree on `num_classes`, `multilabel`, the class names, the batch shape and
  the target dtype.
- The class names are written beside the saved model — the folder a `ModelCheckpoint` callback writes to, the parent
  of the TensorFlow loop's `export_dir` — where `matrainer.artifacts.load_class_names` looks for them; a run saving no
  model writes them beside its `metrics_sidecar_path`.
- Importing `sonair.tensorflow_classifier` does not register `KerasClassifier` as a side effect; each module is
  its own entry point (§2).

**Example.**

```python
class KerasClassifier(ClassificationKerasHooks, KerasRunnable): ...            # compile / fit
class TensorFlowClassifier(ClassificationKerasHooks, TensorFlowRunnable): ...   # tf.data + GradientTape

assert not issubclass(TensorFlowClassifier, KerasClassifier)
```

**What you may change.** A backend that truly specializes another (it calls `super()`, widens nothing, narrows
nothing) may subclass it; none does. Do not make `TensorFlowClassifier` a `KerasClassifier` again: shared behaviour
goes into the hooks or a matrainer base.

---

## 10. A raw-TensorFlow module may not touch `tf.initializers`

**Context.** `TensorFlowConvNet` is the shared conv spec written in raw `tf.nn` ops; that is its whole reason to
exist beside `KerasConvNet`, which runs on whichever engine Keras is bound to. It built its weights with
`tf.initializers.GlorotUniform`, which looks like TensorFlow and is not. In TF >= 2.16 `tf.keras` **is** Keras 3,
so `tf.initializers.GlorotUniform` is `keras.initializers.GlorotUniform`: `is`-identical, measured, not a wrapper.
In a process where Keras is bound to the **torch** engine (§6) it returns a **torch tensor**, and `tf.Variable`
then dies converting an MPS tensor to numpy.

**Decision.** Compute Glorot-uniform weights locally from `tf.random.stateless_uniform`, and treat every `tf.keras`
/ `tf.initializers` / `tf.losses` / `tf.metrics` / `tf.optimizers` reach-through as a Keras import in disguise.

**Consequences.**

- The failure is invisible unless both engines share one interpreter: the same file passes alone and fails after
  any Keras test has run. It was found in a sibling project's twin of this module, whose suite exercises both in
  one session. So the guard is a SOURCE scan across the package that runs on a machine with no TensorFlow
  installed, where the next such module gets written
  (`tests/test_tensorflow_convnet.py::test_no_tensorflow_module_reaches_back_into_keras_through_a_tf_alias`).
- `stateless_uniform` is also the better primitive: the stateful `tf.random.uniform` reads a GLOBAL seed another
  library can move, so a `seed:` knob would not reproduce.

**Example.**

```python
def _glorot_uniform(shape, seed):
    receptive_field = 1
    for dim in shape[:-2]:
        receptive_field *= int(dim)
    if len(shape) == 2:                       # a Dense kernel (in, out) — no receptive field
        fan_in, fan_out = int(shape[0]), int(shape[1])
    else:                                     # a conv kernel (..., in, out)
        fan_in, fan_out = int(shape[-2]) * receptive_field, int(shape[-1]) * receptive_field
    limit = (6.0 / float(fan_in + fan_out)) ** 0.5
    return tf.random.stateless_uniform(shape, seed=(seed, 0), minval=-limit, maxval=limit, dtype=tf.float32)
```

**What you may change.** The initializer, if the spec's comparability is kept: the parameter COUNT is what
`spec.trainable_parameter_count` pins, not the distribution. Do not reach back into `tf.initializers` for brevity.

---

## 11. One name per quantity, chosen where the name is chosen

**Context.** `matrainer sweep backends examples/sweep/sweep.yaml` trains ONE config on every installed backend so
the runs can be compared in one table. They could not be: every tracker records the key it is handed, so each run
landed its engine's own spelling. Measured from the header line of each `metrics.csv` of a 13-run sweep:

```
lightning     train/loss_epoch  train/accuracy_top1  val/loss  val/accuracy_top1
torch         train/loss        train/accuracy_top1  val/loss  val/accuracy_top1
fastai        train_loss        valid_loss           accuracy  top_k_accuracy
keras         loss              accuracy             val_loss  val_accuracy
tensorflow    loss              sparse_categorical_accuracy    val_loss  val_sparse_categorical_accuracy
huggingface   train_loss        eval_loss            eval_accuracy
jax / mlx     loss              val_loss             val_accuracy
```

The report printed the union of those keys: one quantity in four columns, every row mostly blank.

**Decision.** The fix is split by WHERE each name is decided; neither half can do the other's job.

- *The split prefix and the loss* are decided by the engine, so they are TRANSLATED at the boundary: each backend
  hands what it reports through `matrainer.MetricNames` (matrainer's record 6), declaring its own `source`, on the
  way to a tracker and to the metrics sidecar. Only the backend knows which engine wrote the names and which split
  an unprefixed key belongs to: fastai's bare `accuracy` is a VALIDATION metric where Keras' is a training one.
- *The metric's own name* is decided by whoever wires the metric, so it is fixed THERE, not mapped. The torch
  defaults and the example config say `accuracy`, not `accuracy_top1`; the Keras-family defaults pass
  `name="accuracy"` to the metric object, so `compile()` does not expand the alias into
  `sparse_categorical_accuracy`. It goes this way round because the other backends cannot be moved: fastai, JAX,
  MLX and HuggingFace take a metric's name from the function's `__name__`, so `accuracy` is the only word all
  eight can produce. Renaming in code would rewrite a name the user WROTE in a config, which is worse than
  translating one an engine generated.

**Consequences.**

- Every backend records `train/loss`, `val/loss` and `val/accuracy`, on CSV and MLflow alike.
- A metric only one backend computes keeps its own column: the report shows the union, because those are
  different measurements. That is a property of the report, not of one config.
- The Lightning base logs the loss TWICE, as `train/loss` (`on_epoch`) and `train/loss_step` (`on_step`). Lightning
  appends `_step` / `_epoch` only when one name carries both, and `train/loss_epoch` is a name no other backend
  writes. The per-step series stays: nothing else shows the loss moving within an epoch. The sweep report folds it
  away by default under its own reason (`is_within_epoch_series`, not `BOOKKEEPING`): a one-row-per-run table
  cannot show a finer axis, and calling a real result "bookkeeping" would be wrong.
- The HuggingFace base passes `metric_key_prefix="test"` to `Trainer.evaluate()` for the held-out split. Left at
  HF's `eval` default, those scores would be translated into the `val/` columns.
- Every backend has a `metric_names:` constructor slot, so one top-level key reaches all eight, `target:`
  included, which records a whole sweep in another engine's spelling.
- What an engine hands its OWN callbacks is untouched: `EarlyStopping(monitor="val_loss")` still finds Keras' name,
  and the Keras `history` keeps Keras' columns while `computed_metrics` carries the translated ones.

**Example.**

```yaml
metrics:
  accuracy: !partial:torchmetrics.classification.MulticlassAccuracy { top_k: 1 }

metric_names: !class:matrainer.MetricNames    # optional; the default is <split>/<name>
  target: keras
```

```
| run           | val/accuracy | val/f1_macro | val/loss | train/loss |
| keras_zoo     |       0.69   |       0.6612 |   0.9272 |     0.7906 |
| lightning_zoo |       0.2411 |       0.1498 |   2.3028 |     1.1786 |
```

**What you may change.** A new backend declares the slot and calls `as_metric_names(self.metric_names)` where it
reports (pinned for every backend by `tests/test_tracking_parity.py`). Name a new metric with the word every
engine can produce. Do NOT translate a name the user wrote in a config, and do not push the translation down into
`Tracker.log_metrics`: a tracker cannot know which engine or which split produced a bare key.

---

## 12. Naming a quantity is half the job; every engine must be able to COMPUTE it

**Context.** With the names agreed (§11), the sweep's columns were consistent and mostly empty: `val/f1_macro`
reached two backends of eight and the training columns three. Nothing was misnamed. The engines could not produce
the measurement:

- Keras publishes `F1Score`, but it compares two `[N, C]` tensors, and a single-label run here produces int64 class
  ids `[N]`: wired as it stands it dies on the first batch.
- `fastai.metrics` publishes `F1Score` as a FACTORY, so the only thing a config can name is the factory itself.
- The JAX, MLX and HuggingFace metric sets held two functions each, neither an F1.
- Three backends computed no training metrics, and Lightning computed them per STEP, which `log_every_n_steps`
  discarded on any run shorter than 50 steps.

**Decision.** Each engine family gets the smallest thing that lets it compute the SAME quantity, and the
arithmetic that is truly shared lives upstream.

- `keras` / `tensorflow`: **`sonair.keras_classification.SparseF1Score`**, a shim for what cannot be registered as
  it is. It one-hots `y_true` and delegates; it has no F1 arithmetic of its own. Its name is DERIVED as
  `f1_<average>`, so `average="micro"` cannot be recorded under the macro name.
- `fastai`: **configured aliases** (`f1_macro` / `f1_micro` / `f1_weighted`, `FastaiClassifier._metric_aliases`)
  resolving to a BUILT and renamed `F1Score(average=…)`.
- `jax` / `mlx`: a **`_CONFUSION_METRICS`** table beside the per-batch `_METRICS`, partitioned by NAME before
  resolution.
- `huggingface`: a numpy `_f1_macro`; its hook already sees the whole split at once.
- The counting and the reduction are ONE implementation in `matrainer.metric_functions` (matrainer's record 7).
- Training metrics: every backend but `huggingface` takes `train_metrics`, scored on the outputs the training pass
  already produced, at the epoch end.

**Consequences.**

- **A per-class metric may not be averaged over batches.** Batch-averaged macro-F1 reads three to five points LOW
  (0.8849 where the truth is 0.9182, on 10 classes at batch 32) and always downward, because a class absent from a
  batch scores 0 for that batch. In the sweep that would be a systematic penalty on exactly the backends that own
  their loop. So a confusion metric accumulates one `C×C` matrix over the split and reduces once, as `torchmetrics`
  does internally.
- **Only a NAMED metric can be confusion-accumulated.** Nothing here can know what a user-supplied callable would
  want accumulated.
- **A multi-label run DROPS a confusion metric with a warning** (`_split_confusion`). A multi-hot row has no single
  cell to land in, and a number under the name `f1_macro` computed some other way is worse than a gap.
- **No backend runs a second forward pass for training metrics.** It would cost a pass AND measure a different
  network, because `training=True` leaves dropout and batch norm in train mode. The JAX and MLX steps return their
  outputs as an aux beside the loss; fastai turns on its `Recorder`'s `train_metrics`. A training metric therefore
  measures the network as it trained, and a gap against validation is expected (the BatchNorm note of §14).
- **`huggingface` has no training metrics**, and that one IS the engine: `compute_metrics` is its evaluation hook
  (`AGENTS.md` → "Standing user rulings").

**Example.**

```yaml
keras: !scope:framework=keras
  metrics:
    - !class:keras.metrics.SparseCategoricalAccuracy { name: accuracy }
    - !class:sonair.SparseF1Score                      # -> "f1_macro"

jax: !scope:framework=jax
  runnable: !class:sonair.JaxClassifier
    metrics: [accuracy, f1_macro]        # f1_macro is ACCUMULATED, accuracy per batch
    train_metrics: [accuracy, f1_macro]  # no second forward pass — the step returns its outputs
```

**What you may change.** Add a metric derived from a confusion matrix (per-class recall, kappa): it is a reduction
in `matrainer.metric_functions` plus a name in each backend's table. Add an engine's own metric where it ships
one. Do NOT average a per-class metric over batches to avoid the accumulator, do NOT approximate a confusion metric
for a multi-label run, and do NOT re-run the model in eval mode to produce training metrics.

---

## 13. Every backend runs on matrainer's trainer bases

**Context.** Four task projects each carried the same merged train / evaluate / test / predict runnable per engine.
Measured: the Lightning modules were 40–61% byte-identical ACROSS projects (tracker wiring, trainer construction,
step skeletons, epoch reporting, sidecars, outputs), and the task logic was near-identical WITHIN each project
across its engines. A shared base needed several engines to be designed against.

**Decision.** The trainer machinery lives in matrainer (its `docs/architecture.md` record 9 has the full shape): a
neutral API base, a family base that pins the framework's types, and one machinery base per engine. This project
keeps only the task half, written once for all engines:

- `classification_base.py` (`ClassificationBase`): torch-free, importable by every backend. The label pipeline,
  `num_classes`, the class names.
- `classification_torch.py` and `classification_keras.py`: the hooks typed for a framework family. The batch
  dtypes, the loss and metric defaults by target shape (§3), the prediction contract.
- Each concrete class is the composition plus its own full flat constructor, the confluid introspection surface.
  The table of compositions is `AGENTS.md` → "Structure".

What a concrete class adds beyond its constructor is task vocabulary, as hooks: the class-names artifact
(`_after_fit`, `_before_fit` for the Keras family); fastai's defaults and aliases (`_default_fastai_loss`,
`_default_fastai_metrics`, `_metric_aliases`); for `huggingface` the `problem_type` placement, the batch builder
and the numpy metrics; for `jax` / `mlx` the split-state hooks (`_new_split_state`, `_score_batch`,
`_split_scores`) that accumulate `f1_macro` over one confusion matrix per split (§12).

**Consequences.**

- One task behaviour is one hook implementation, not one copy per engine.
- The drift tests check "inherits the shared base and does not shadow its wiring"
  (`tests/test_tracking_parity.py`), not per-module source patterns.
- matrainer is load-bearing for training: removing it does not leave a class that trains.
- Every backend's `evaluate` scores the VAL split and `test` the held-out one.

**Example.**

```python
@configurable(task="classification", role="trainer", framework="torch")
class LightningClassifier(ClassificationTorchHooks, LightningRunnable):
    def __init__(self, model=None, train_set=None, ..., label_map=None):
        super().__init__(model=model, train_set=train_set, ...)   # shared slots
        self.label_map = label_map                                 # task-specific state
```

**What you may change.** Hook implementations and task state freely; the concrete signature (it is the config
surface). Do not shadow the inherited machinery (`_build_trainer`, `_live_trackers`, `_run_eval`,
`_report_epoch_metrics`): extend through the hooks, or change the base in matrainer with every consumer updated in
the same change.

---

## 14. The bare-torch backend is the control experiment

**Context.** Each of the other seven backends shows the same thing: swap the runnable, keep the config. None of
them shows the opposite. If a knob only works because a training framework implements it, a Lightning run, a fastai
run and a `transformers.Trainer` run all hide that.

**Decision.** `TorchClassifier` runs with no training framework underneath. Its loop,
`matrainer.torch.TorchLoopRunnable` (§13), calls `zero_grad` / `backward` / `step` itself, picks the device
explicitly, switches `model.train()` / `model.eval()` explicitly, and wraps the eval pass in `torch.no_grad()`. It
uses the same `TimmModel`, the same `preprocess` chain, the same `torch.nn` losses (`FRAMEWORKS["torch"]` points at
`sonair.torch_classification`, like `lightning`), the same torchmetrics and the same task hooks.

**Consequences.**

- **It has no callback protocol, no distributed strategy and no multi-GPU, on purpose.** That is Lightning's job; a
  partial Trainer here would be a worse Trainer. It tracks through `trackers:` like every other backend.
- **It has three knobs the other backends do not:**
  - `device` is `Literal["auto", "cpu", "cuda", "mps"]`. `auto` tries CUDA, then MPS, then CPU. An explicit value
    is used as given, so a CPU-vs-GPU benchmark cannot fall back silently (`matrainer.torch.resolve_device`).
  - `checkpoint_dir` holds a plain `state_dict`: there is no framework format.
  - `grad_clip`.
- **The metric helpers live outside `matrainer.lightning`.** `build_metric_collection` and `scalar_metrics` are in
  `matrainer.torch.metrics` (matrainer's record 5), because importing `matrainer.lightning` requires
  `pytorch_lightning`. `tests/test_torch_classifier.py::test_it_needs_no_training_framework` scans this module's
  imports so that a Lightning import cannot come back.
- **`flow()` builds a live model too.** Building only a deferred spec let a model that was already live reach the
  optimizer unbuilt: *"optimizer got an empty parameter list"*. So `solidify()` runs more than once in a run, and
  every wrapper must build once and cache. Both ends are pinned:
  - `tests/test_timm_classifier.py::test_flowing_a_LIVE_model_builds_it`
  - `tests/test_torch_classifier.py::test_a_LIVE_lazy_model_is_built_before_the_optimizer_reads_it`
- **On a short run, validation scores far below training, and that is BatchNorm, not a bug.** Same weights, same
  data, after 16 optimizer steps:

  | BatchNorm statistics | accuracy |
  |---|---|
  | eval mode (running statistics, still mostly ImageNet's) | 0.314 |
  | batch statistics | 0.871 |

  Every torch backend behaves like this on a short run. Do not "fix" the eval pass.

**Example.**

```yaml
torch: !scope:framework=torch
  import: sonair.torch_classification   # the same set lightning uses
  runnable: !class:sonair.TorchClassifier
  #   device: auto            # auto | cpu | cuda | mps
  #   checkpoint_dir: ./runs/torch/mnist
  #   grad_clip: 1.0
```

The block names a runnable and nothing else: the model, data, metrics and trackers are all inherited.

**What you may change.** You may add a knob that a hand-written loop needs. Do not add a callback protocol, a
distributed strategy or anything else Lightning already provides, and do not import a training framework into this
module.

---

## 15. Every model wrapper with a random build is seeded at build time

**Context.** The conv nets take a `seed` (§5). The zoo-backed sweep rows took their head initialization from
whatever state the global RNG was in: even a pretrained load initializes a fresh `num_classes` head randomly. Two
sweeps of the identical config gave:

| row | metric | sweep 1 | sweep 2 |
|---|---|---|---|
| `keras_zoo` | val/accuracy | 0.76 | 0.70 |
| `torch_zoo` | val/accuracy | 0.938 | 0.958 |

**Decision.** Each wrapper with a random build takes `seed` and applies it in its build's own idiom, at BUILD time,
without restoring the RNG afterwards:

| class | how it seeds | when |
|---|---|---|
| `TimmModel` | `torch.manual_seed` | before `timm.create_model` |
| `KerasModel` | `keras.utils.set_random_seed` | before the factory |
| `HuggingFaceClassifier` | `transformers.set_seed`, default `seed: int = 42` (the transformers default) | before the model is built |

The seed sits on the huggingface classifier, not on its model wrapper, because the machinery base builds the model.
It also goes into `_argument_floor()`, so the head's initialization and the Trainer's data order use one value.

Rejected: saving and restoring the RNG state around the build. A sibling project measured it: it reproduced the
model inside a run that still did not reproduce. Seeding at build time is a run-level seed applied at the earliest
useful moment.

**Consequences.**

- **`TensorFlowModel` has NO seed, on purpose.** Its build only deserializes (`tf.saved_model.load`): every weight
  comes from the artifact and nothing random is drawn. A `seed` knob there would seed nothing.
- **Reruns match exactly.** Measured: the `keras_zoo` and `huggingface_zoo` train losses were identical to the last
  digit across two runs, and the MLflow sweep matched the CSV runs byte for byte.
- **One residual remains on MPS.** Under the sweep's sequential load, a torch-family conv-net cell sometimes drifts
  slightly (train/loss 2.1762 against 2.1759). Direct reruns reproduce, on both trackers, so this is not a tracker
  effect.

**Example.**

```yaml
model: !partial:sonair.TimmModel
  model_name: efficientvit_b0
  pretrained: true
  seed: 0          # applied before timm.create_model; the fresh head is reproducible
```

**What you may change.** You may add `seed` to a new wrapper whose build draws random numbers, applied at build
time in that framework's own idiom. Do not restore the RNG after the build, and do not add a seed to a wrapper that
only deserializes. Pins:
- `tests/test_timm_classifier.py::test_the_seed_actually_reproduces_the_weights`
- `tests/test_keras_classifier.py::test_the_model_seed_actually_reproduces_the_weights`
- `tests/test_huggingface_classifier.py::TestTheSeedCoversTheModelBuild`

---

## 16. A run's output wiring is one constructor slot; engine callbacks are a second

**Context.** Every backend had a `logger:` knob, and it meant two different things: Lightning's held
`pytorch_lightning.loggers.*`, the other backends held framework callbacks under that misleading name. Meanwhile
`trackers` was a post-construction attribute typed `Optional[List[Tracker]]`. A `trackers: [...]` key did nothing,
silently, because confluid only broadcasts a list onto a slot whose ANNOTATION accepts a list. The whole tracking
chain (manifest, provenance, per-epoch metrics) could not be reached from YAML, and every unit test still passed,
because the tests set `.trackers` in Python.

**Decision.**

- **There is no `logger` slot.** `trackers:` is the only output wiring, on every backend. Lightning adapts trackers
  through `matrainer.lightning.TrackerLogger`.
- **`trackers` is a constructor param** annotated `Optional[Union[Partial[Tracker], Iterable[Partial[Tracker]]]]`,
  stored VERBATIM. Normalizing it in `__init__` would iterate the value, and a deferred `Fluid` is not iterable.
  `_live_trackers()` (matrainer) normalizes and flows it once, then writes the result back to the same slot. A
  `Fluid` flowed twice would start two MLflow runs for one training run.
- **Framework callbacks have their own, honestly named `callbacks` param** on the six backends that have a callback
  protocol:

  | backends | element type |
  |---|---|
  | keras, tensorflow, fastai | the engine's own `Callback` class |
  | huggingface | `HuggingFaceCallback`, which is `Any` (see below) |
  | jax, mlx | `EpochCallback`, a plain `Callable[[int, Dict[str, float]], None]` |

  `lightning` reaches callbacks through its Trainer slot, and `torch` has none (§14).

**Consequences.**

- **`callbacks` is typed `List[...]`, not `Iterable[...]`.** Both pass confluid's list broadcast. But `to_pydantic`
  turns an `Iterable[X]` field into a bare `Any`, while `List[X]` keeps `X`: the keras field is
  `Optional[List[Union[keras.callbacks.Callback, Fluid, FluidConfig]]]`, not `Optional[Any]`. `trackers` keeps
  `Iterable`, because its single-tracker arm already carries the type.
- **The huggingface element stays `Any`.** The honest type is `transformers.TrainerCallback`. Naming it would force
  a module-level `import transformers`, and a `TrainerCallback` inherits nothing lighter that could stand in.

**Example.**

```yaml
trackers:                                      # every backend
  - !class:matrainer.CsvTracker { save_dir: ./runs }
keras: !scope:framework=keras
  callbacks:                                   # this engine only
    - !class:keras.callbacks.EarlyStopping { patience: 3 }
```

**What you may change.** You may add a tracker kind or a callback element type. Do not move `trackers` off the
constructor, narrow it to a bare `List`, normalize it in `__init__`, or bring back a `logger:` slot. Pins:
- `tests/test_tracking_parity.py::test_no_backend_keeps_a_logger_slot`
- `tests/test_tracking_parity.py::test_a_list_valued_callbacks_key_reaches_the_slot`
- `tests/test_classification_trainer.py::test_flowing_twice_does_not_rebuild_a_deferred_tracker`

---

## 17. The `tensorflow` extra is an ordinary extra: no protobuf pin

**Context.** `pyproject.toml` once said that TensorFlow could not be installed beside the tracking stack: it "forces
protobuf 3.20.3 -> 7.35.1 and breaks" wandb, mlflow and the OpenTelemetry packages. The claim came from one
observation, `uv pip install tensorflow` into a long-lived venv. uv moves only what it must, so protobuf jumped
while `wandb` 0.25.0 (`<7`), `grpcio-status` 1.80.0 (`<7`) and `opentelemetry-proto` 1.27.0 (`<5`) stayed where
they were. That is drift of an old environment, not a conflict of the packages.

**Decision.** `tensorflow` is declared like every other backend extra, with no protobuf pin, no override and no
warning that it conflicts. The README says what a complaint from `uv pip check` means and how to clear it: let the
tracking packages upgrade, or recreate the environment.

**Consequences.** Measured: a clean resolve of `tensorflow` + `wandb` + `mlflow` + `tensorboard` +
`opentelemetry-proto` + `grpcio-status` landed on ONE protobuf, 6.33.6, that all of them accepted; the three
packages above had each relaxed to `protobuf<8` in a release already out. A pin would have frozen the tracking
stack for a problem that upgrading removes.

**Example.**

```bash
pip install 'sonair[tensorflow]'      # resolves like any other extra
uv pip check                          # complains only in a venv whose tracking packages are old
```

**What you may change.** You may raise the `tensorflow` floor. Do not add a protobuf pin or override for it; when a
resolve fails, resolve it in a fresh environment first and record what that shows.
