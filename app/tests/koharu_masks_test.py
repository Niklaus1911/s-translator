"""Koharu: don't build full-size masks that predict immediately discards. CPU, no weights.
Run from app/: .venv/bin/python -I tests/koharu_masks_test.py
"""
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from rfdetr.models.postprocess import PostProcess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detect  # noqa: E402


def main():
    rng = torch.Generator().manual_seed(410)
    # First image: two classes on the same query, one exactly on the threshold, one below.
    # Second: no survivors. Third: all survive (more than one interpolation chunk).
    logits = torch.full((3, 10, 2), -8.)
    logits[0, :2] = torch.tensor([[4., 3.], [0., -1.]])
    logits[2] = 4.
    data = {"pred_logits": logits, "pred_boxes": torch.rand(3, 10, 4, generator=rng),
            "pred_masks": torch.randn(3, 10, 5, 7, generator=rng)}
    sizes = torch.tensor([[83, 91], [59, 41], [67, 55]])
    ref = PostProcess(num_select=20)
    expected = ref(data, sizes)
    detect.lean_mask_postprocess()
    for row, want in zip(ref(data, sizes), expected, strict=True):
        assert all(torch.equal(row[k], want[k]) for k in want)  # unrelated users still get all queries
    fast = PostProcess(num_select=20)
    fast._koharu_threshold = 0.5
    with patch.object(F, "interpolate", wraps=F.interpolate) as resize:
        got = fast(data, sizes)
    assert sum(call.args[0].size(0) for call in resize.call_args_list) == 22
    for row, want, n in zip(got, expected, (2, 0, 20), strict=True):
        keep = want["scores"] > 0.5
        assert len(row["scores"]) == n
        for key in want:
            assert torch.equal(row[key], want[key][keep]), key
    # No masks: leave ordinary box postprocessing alone.
    del data["pred_masks"]
    plain = fast(data, sizes)
    assert all("masks" not in row and len(row["scores"]) == 20 for row in plain)
    print("all passed: strict threshold, repeated queries, empty/full batches, exact masks and no-mask fallback")


if __name__ == "__main__":
    main()
