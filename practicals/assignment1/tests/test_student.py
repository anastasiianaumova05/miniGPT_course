"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""

from contextlib import nullcontext
from pathlib import Path
import math
import sys
import torch

sys.path.insert(0, "assignment1/code")
import os; print(os.getcwd())
from model import Config, GPT
from train import make_targets, train_step

torch.set_num_threads(2)

SMALL = dict(vocab_size=32, context=8, layers=1, heads=2, width=16)

def test_untied_embeddings_use_their_own_output_matrix():
    torch.manual_seed(0)
    tied = GPT(Config(**SMALL))
    torch.manual_seed(0)
    untied = GPT(Config(**SMALL, tie_embeddings=False))

    assert tied.lm_head is None
    extra = (sum(p.numel() for p in untied.parameters()) - sum(p.numel() for p in tied.parameters()))
    assert extra == SMALL["vocab_size"] * SMALL["width"]
    for name, value in tied.state_dict().items():
        assert torch.equal(value, untied.state_dict()[name]), name
    ids = torch.randint(32, (2, 8))
    _, loss = untied(ids, ids)
    loss.backward()

    assert untied.lm_head.weight.grad is not None
    assert untied.lm_head.weight.grad.abs().sum() > 0

    with torch.no_grad():
        untied.lm_head.weight.zero_()
    assert torch.count_nonzero(untied(ids)[0]) == 0 

def test_attention_cannot_see_future_tokens():
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16)).eval()
    ids = torch.randint(32, (1, 8))
    changed = ids.clone()
    changed[0, 5] = (ids[0, 5] + 1) % 32

    with torch.no_grad():
        before, after = model(ids)[0], model(changed)[0]
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)
    assert not torch.allclose(before[:, 5:], after[:, 5:])

def test_train_step_reports_preclip_norm_and_updates_weights():
    torch.manual_seed(0)
    config = Config(**SMALL)
    model = GPT(config)
    x, y = make_targets(torch.randint(32, (2, 9)))

    reference = GPT(config)
    reference.load_state_dict(model.state_dict())
    _, expected_loss = reference(x, y)
    expected_loss.backward()
    expected_norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in reference.parameters()
                                       if p.grad is not None)).item()
    assert expected_norm > 1.0, "test batch must trigger cliping"

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]
    loss, grad_norm = train_step(model, optimizer, x, y, nullcontext())

    assert math.isclose(loss, expected_loss.item(), rel_tol=1e-5)
    assert math.isclose(grad_norm, expected_norm, rel_tol=1e-4)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
