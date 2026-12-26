"""The shared rollout loss is EXACTLY the expression tools/train_rollout.py trained roll2..roll5 with."""
import torch

from mtg_az.rollout_loss import finite_ref, gap_readout, masked_kl, pairwise_pg


def _case(seed=0, B=64, K=9):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, K, generator=g, requires_grad=True)
    mask = (torch.rand(B, K, generator=g) > 0.3).float()
    mask[:, :2] = 1.0
    lp = torch.log_softmax(logits.masked_fill(mask <= 0, float("-inf")), dim=-1)
    ref = torch.log_softmax(torch.randn(B, K, generator=g).masked_fill(mask <= 0, float("-inf")), dim=-1)
    ref = torch.where(mask > 0, ref, torch.zeros_like(ref))
    alt = torch.zeros(B, dtype=torch.long)
    grd = torch.ones(B, dtype=torch.long)
    A = (torch.randint(0, 3, (B,), generator=g) - 1).float() * 2
    return logits, lp, ref, mask, alt, grd, A


def test_pairwise_pg_matches_the_gameplay_expression():
    logits, lp, ref, mask, alt, grd, A = _case()
    a, g = alt.unsqueeze(1), grd.unsqueeze(1)
    old = -(0.5 * A * (lp.gather(1, a).squeeze(1) - lp.gather(1, g).squeeze(1))).mean()
    new = pairwise_pg(lp, alt, grd, A)
    assert torch.equal(old, new)
    (ga,) = torch.autograd.grad(old, logits, retain_graph=True)
    (gb,) = torch.autograd.grad(new, logits)
    assert torch.equal(ga, gb)


def test_masked_kl_matches_and_is_zero_against_itself():
    logits, lp, ref, mask, alt, grd, A = _case(1)
    old = ((lp.exp() * (lp.clamp(min=-30.0) - ref)) * mask).sum(-1).mean()
    assert torch.equal(old, masked_kl(lp, ref, mask))
    same = finite_ref(lp.detach(), mask)
    assert abs(float(masked_kl(lp, same, mask))) < 1e-5


def test_pairwise_moves_exactly_two_logits():
    logits, lp, ref, mask, alt, grd, A = _case(2, B=1)
    A = torch.tensor([2.0])
    (gr,) = torch.autograd.grad(pairwise_pg(lp, alt, grd, A), logits)
    nz = (gr.abs() > 1e-9).nonzero()[:, 1].tolist()
    assert sorted(nz) == [0, 1] and gr[0, 0] < 0 < gr[0, 1]     # descent raises alt, lowers greedy


def test_gap_readout():
    r = gap_readout([0.0, 0.0, 1.0], [0.5, -0.5, 1.0], [2.0, -2.0, 0.0])
    assert r["decisive"] == 2 and r["gain"] == 0.5 and r["right_after"] == 1.0
