# sonair — backlog

Open work for this project. Cross-cutting / multi-project initiatives live in the
workspace root `TASKS.md`. Completed items are not archived here — git history is the record.

- [ ] **The Keras registration set is imported only when `--framework keras` is on the command line** @low
  @framework — `matrainer.cli.register_frameworks` imports a registration module for the framework named on ARGV, and
  nothing else imports `sonair.keras_classification` (`sonair/classification_keras.py` and `sonair/keras_classifier.py`
  have no import of it; the torch family has one in `sonair/classification_torch.py`). A keras run started another
  way (`recordstream run cfg.yaml`, or a config whose `default_scopes:` names keras) fails on bare registered names
  and dumps the keras losses and metrics as placeholders in `final.yaml`. Done: `classification_keras.py` imports
  `sonair.keras_classification` as the torch hooks do, a test materializes a keras config without the flag, and it
  is decided whether the keras `**kwargs` metric classes register with `broadcast="declared"`.
- [ ] **A non-deep-learning backend** (`sklearn`, or XGBoost / LightGBM) @low @framework — none exists in
  `sonair/*_classifier.py`. No epochs and no autograd, so it tests that the `runnable:` + `task:` shape does not
  assume an engine. Done: a ninth `FRAMEWORKS` entry that trains and evaluates the example config.
- [ ] Drive classification from local annotation corpus + IQ→spec→render pipeline (parity with deltaid). @medium
- [ ] **Multi-label predictions sink** @feature — `recordstream.predictions.ClassificationPredictionsSink` records
  the `top_k` classes of one softmax per record (`confidence_threshold` filters on the top-1 probability only), and
  `recordstream.outputs.classification_output` builds `probs` with a softmax and `class_idx` with an argmax even for
  a multi-label run. Missing: a per-class threshold on the sink and a definition of a multi-label run's `probs`.
  Done: `sonair predict` on a multi-label config writes every class over its threshold. Multi-label training and
  evaluation are built.
- [ ] **`huggingface` training metrics behind an opt-in knob** @low — `sonair/huggingface_classifier.py` has no
  `train_metrics` slot, which leaves `train/accuracy` / `train/f1_macro` blank in the sweep's table.
  `compute_metrics` is a `transformers.Trainer`'s evaluation hook, so the route is an epoch-end `TrainerCallback`
  calling `trainer.evaluate(train_set, metric_key_prefix="train")`: a second forward pass over the train split every
  epoch, not paid by default (user decision 2026-08-04). Done: a `train_metrics` slot that is off unless wired, and
  `tests/test_metric_slots.py::SERVED` lists `train` for `huggingface` in the same change.
- [ ] **`docs/architecture.md` §4 and §9 describe a `TensorFlowClassifier` that extends `ProgressReporting`** @docs
  @small — §9's Decision and Example (`class TensorFlowClassifier(ProgressReporting)`) and §4's banner say so; the
  class is `(ClassificationKerasHooks, TensorFlowRunnable)` (`sonair/tensorflow_classifier.py`) and shares the
  classification half with `KerasClassifier` through `ClassificationKerasHooks` (§13). Needs a user decision on how
  a record a later one overtook is marked (a banner like §4's, or a rewrite). Done: both records agree with the class.
- [ ] **An open-set classifier: embedding, prototype head, family head** @medium @feature — no such model exists in
  `sonair/`. A model wrapping any timm backbone, joining a vector of scalars to the pooled features, producing an
  L2-normalised embedding (256), with two heads: a prototype head (one learned prototype per class, logits a fixed
  scale times the cosine, cross-entropy with label smoothing) and a family head (a linear layer over a coarser
  vocabulary, each class mapped to one family by a table in the config). The prediction carries the best cosine and
  the family probabilities, so a consumer's verdict rule can refuse a crop as unknown by distance, not by softmax.
  Scope it as code first (workspace rule). Done: the model, its config example and a test of both heads.
