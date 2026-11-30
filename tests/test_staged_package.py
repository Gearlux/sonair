"""A timm classifier as a model package with stages: the shipped graph, run end to end.

A small timm model with random weights stands in for a trained classifier. What is checked is what an analysis
relies on: the package prepares a picture exactly as the training example does, its `latent` is the pooled features
the classifier's head reads, its logits are the trained model's own, and the frames take the network's picture back
to the stored one.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from matrainer.model_package import PackageModel  # noqa: E402
from matrainer.model_stages import AnalysisModel, ModelStage, stage_space_id  # noqa: E402
from recordstream import Stream  # noqa: E402
from recordstream.frames import frames_of  # noqa: E402

from sonair.timm_model import TimmModel  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_GRAPH = _ROOT / "sonair" / "graphs" / "timm_classifier.model.yaml"
_SLOT = "flow.classify.op.model.checkpoint_path"

# A small ResNet: its pooled features are `global_pool` inside TimmModel's `classifier`, 512 numbers.
_SMALL: Dict[str, Any] = {
    "flow.classify.op.model.model_name": "resnet10t",
    "flow.classify.op.model.num_classes": 3,
    "flow.classify.op.taps": {"latent": "classifier.global_pool"},
    "flow.classify.op.device": "cpu",
}


@pytest.fixture(scope="module")
def trained() -> TimmModel:
    model = TimmModel(model_name="resnet10t", num_classes=3, pretrained=False, seed=1)
    model.solidify()
    return model.eval()


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory, trained: TimmModel) -> str:
    folder = tmp_path_factory.mktemp("staged")
    weights = folder / "classifier.pt"
    torch.save(trained.state_dict(), weights)
    example = (_ROOT / "examples" / "package_timm.yaml").read_text()
    declared = yaml.safe_load(example[example.index("  stages:") :].replace("  stages:", "stages:", 1))["stages"]
    return PackageModel(
        graph=str(_GRAPH), weights={_SLOT: str(weights)}, output_dir=str(folder / "package"), stages=declared
    ).run()


def _record() -> Dict[str, Any]:
    """An MNIST-like picture as stored: 28x28 grey levels, a bright stroke on a dark ground."""
    picture = np.zeros((28, 28), dtype=np.uint8)
    picture[6:22, 12:16] = 255
    picture[3, 3] = 40
    return {"image": picture}


def _training_input(record: Dict[str, Any]) -> np.ndarray:
    """What the training example hands its model for the record: its own `preprocess` ops, as written."""
    import confluid

    preprocess = confluid.load(str(_ROOT / "examples" / "train_efficientvit_b0_mnist.yaml"))["preprocess"]
    (prepared,) = list(Stream(source=[dict(record)], ops=preprocess))
    return np.asarray(prepared["image"].detach().numpy())


def test_the_example_declares_the_stages_the_graph_gives(package: str) -> None:
    stages = AnalysisModel(package).stages()
    assert list(stages) == ["model_input", "latent", "model_output", "output"]
    assert {name: stages[name].type for name in stages} == {
        "model_input": "Image",
        "latent": "Embedding",
        "model_output": "Logits",
        "output": "Label",
    }
    assert [stages[name].step for name in stages] == ["tensor", "classify", "classify", "classify"]
    assert [stages[name].entry for name in stages] == ["model_input", "latent", "logits", "predictions"]
    assert all(stages[name].per == "record" for name in stages)
    assert stages["model_input"].frame == "model" and stages["output"].frame == ""


def test_the_picture_is_prepared_as_the_training_example_prepares_it(package: str) -> None:
    record = _record()
    handed = AnalysisModel(package, overrides=_SMALL).transform(record, to="model_input")
    assert tuple(handed.shape) == (3, 224, 224)
    assert np.allclose(np.asarray(handed), _training_input(record), atol=1e-6)
    assert record["image"].shape == (28, 28), "the stored picture is left as it was"


def test_the_frames_take_the_networks_picture_back_to_the_stored_one(package: str) -> None:
    out = ModelStage(path=package, to="model_input", overrides=_SMALL)(_record())
    assert out is not None
    assert frames_of(out).into("model") == pytest.approx((224 / 28, 224 / 28, 0.0, 0.0))


def test_latent_and_logits_are_the_trained_classifiers_own(package: str, trained: TimmModel) -> None:
    record = _record()
    model = AnalysisModel(package, overrides=_SMALL)
    handed = torch.as_tensor(np.asarray(model.transform(record, to="model_input")))[None]
    network: Any = trained.backbone  # timm's own model: its features, and its head before the last layer
    with torch.no_grad():
        pooled = network.forward_head(network.forward_features(handed), pre_logits=True)[0].numpy()
        logits = trained(handed)[0].numpy()
    latent = np.asarray(model.transform(record, to="latent"))
    assert latent.shape == (512,) and np.allclose(latent, pooled, rtol=1e-5, atol=1e-6)
    assert np.allclose(np.asarray(model.transform(record, to="model_output")), logits, rtol=1e-5, atol=1e-6)
    assert model.transform(record).value == int(np.argmax(logits))


def test_the_latents_space_does_not_depend_on_the_classifiers_head(package: str) -> None:
    """The pooled features come before the head: another class count is another output, the same latent space
    only where the network before the pooling is the same — and another architecture is another space."""
    other_net = {**_SMALL, "flow.classify.op.model.model_name": "resnet14t"}
    assert stage_space_id(package, "model_input", _SMALL) == stage_space_id(package, "model_input", other_net)
    assert stage_space_id(package, "latent", _SMALL) != stage_space_id(package, "latent", other_net)
