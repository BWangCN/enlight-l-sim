"""datagen/scripts/select_ckpt.py: the checkpoint rule."""

from datagen.scripts.select_ckpt import pairs, select

LOG = """Epoch: 1, global_step=0
Evaluating
eval_success_once_mean=0.0
model saved to runs/r/ckpt_1.pt
Epoch: 2, global_step=102400
Epoch: 26, global_step=2560000
Evaluating
eval_success_once_mean=0.5
model saved to runs/r/ckpt_26.pt
Epoch: 51, global_step=5120000
Evaluating
eval_success_once_mean=0.25
model saved to runs/r/ckpt_51.pt
Epoch: 76, global_step=7680000
Evaluating
eval_success_once_mean=0.5
model saved to runs/r/ckpt_76.pt
Epoch: 77, global_step=7782400
model saved to runs/r/final_ckpt.pt
"""


def test_pairs_and_rule():
    ps = pairs(LOG)
    assert [p[2] for p in ps] == ["runs/r/ckpt_1.pt", "runs/r/ckpt_26.pt", "runs/r/ckpt_51.pt", "runs/r/ckpt_76.pt"]
    assert ps[1][:2] == (2560000, 0.5)
    # highest evaluation, the later one on ties; final_ckpt.pt (no evaluation) is never a candidate
    assert select(ps)[2] == "runs/r/ckpt_76.pt"
