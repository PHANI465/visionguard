from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pytest

from backend.tracking.appearance import OnnxEmbedder


@pytest.mark.parametrize("clip", [False, True])
def test_onnx_embedder_uses_cpu_and_expected_input(
    clip: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.onnx"
    path.touch()
    runs = []

    class Session:
        def __init__(self, model, options, *, providers):
            assert model == str(path)
            assert options.intra_op_num_threads == 1
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="pixels")]

        def run(self, outputs, inputs):
            runs.append((outputs, inputs["pixels"]))
            return [np.array([[3, 4]], dtype=np.float32)]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    embedder = OnnxEmbedder(path, clip=clip)
    vector = embedder.embed(np.zeros((30, 20, 3), dtype=np.uint8))
    assert vector.tolist() == pytest.approx([0.6, 0.8])
    ((names, tensor),) = runs
    assert names == (["image_embeds"] if clip else None)
    assert tensor.flags.c_contiguous
    assert tensor.dtype == np.float32
    assert tensor.shape == ((1, 3, 224, 224) if clip else (1, 3, 256, 128))
    with pytest.raises(FileNotFoundError):
        OnnxEmbedder(tmp_path / "missing.onnx", clip=clip)
