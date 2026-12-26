"""Does every trainer get its step speedups and its allocator cap from mtg_az/train_speed, instead of rediscovering them?

A trainer here is ANY module that takes a gradient step (`.backward(`): gameplay, draft, build, mana, sideboard,
mulligan, distillation. Detecting trainers by the gameplay corpus reader (`iter_batches(`) left every draft and build
trainer invisible to this test, so they skipped the allocator cap and spilled into system RAM unseen. A new trainer
must go through `train_speed` (`compiled` / `compile_heads` / `compile_net`). The tools in LEGACY predate the module;
each is wired when it is next used, and its entry is removed then -- the test fails if a listed tool already uses the
module, so the list can only shrink.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LEGACY = {
    "tools/distill_policy_onto_trunk.py", "tools/distill_representation.py",
    "tools/fit_hold_columns.py", "tools/grad_snr.py",
    "tools/train_delta_rank.py", "tools/train_solver_rank.py",
    # found when the test stopped requiring iter_batches(: draft, build, mana, sideboard and mulligan trainers
    "mtg_deckbuild/train_deckbuild_limited.py", "mtg_deckbuild/train_draft.py", "mtg_deckbuild/train_draft_rl.py",
    "mtg_deckbuild/train_sideboard.py", "mtg_deckbuild/train_warmstart.py",
    "tools/fold_land_offset.py", "tools/land_stop.py", "tools/mana_option_net.py",
    "tools/opp_count_estimator.py", "tools/opp_pool_estimator.py", "tools/play_estimate.py", "tools/pool_strength.py",
    "tools/train_builder_sideboard.py",
    "tools/train_combo_ranker.py", "tools/train_constructed_builder.py",
    "tools/train_deck_value.py", "tools/train_mulligan_opp.py", "tools/train_mulligan_v2.py",
    "tools/train_rate_head_pickpass.py", "tools/train_sideboard_from_devs.py", "tools/train_sideboarder.py",
}


def _trainers():
    for d in ("tools", "mtg_az", "mtg_deckbuild"):
        for f in sorted((ROOT / d).glob("*.py")):
            s = f.read_text(encoding="utf-8", errors="replace")
            if ".backward(" in s:
                yield f.relative_to(ROOT).as_posix(), s


def test_every_trainer_uses_train_speed():
    missing = [rel for rel, s in _trainers() if "train_speed" not in s and rel not in LEGACY]
    assert not missing, ("these trainers build their own step without mtg_az/train_speed (compile the step with "
                         "train_speed.compiled / compile_heads): %s" % missing)


def test_legacy_list_only_shrinks():
    wired = [rel for rel, s in _trainers() if rel in LEGACY and "train_speed" in s]
    assert not wired, "these LEGACY tools now use train_speed; remove them from LEGACY: %s" % wired


def test_train_speed_caps_the_gpu_allocator():
    """Every trainer reaches train_speed, so the allocator cap lives there: a CUDA spill into system RAM must raise at
    the step that caused it, never crawl unseen. Both entry points must apply it, compiled or eager."""
    import inspect
    from mtg_az import train_speed
    assert "set_per_process_memory_fraction" in inspect.getsource(train_speed.cap_gpu)
    assert "cap_gpu()" in inspect.getsource(train_speed._can_compile)
    for fn in (train_speed.compiled, train_speed.compile_net):
        assert "_can_compile(" in inspect.getsource(fn), "%s does not cap the allocator" % fn.__name__
    assert "cap_gpu()" in inspect.getsource(train_speed.compile_heads)
    assert "compile_net(" in inspect.getsource(train_speed.prepare_net)


def test_the_feed_caps_the_allocator_before_any_batch():
    """The choke point: every GPU consumer of a corpus builds a NetFeed before its first batch, and some run batches
    before they compile anything (a scorer never does). The feed must cap the allocator for the device it is given."""
    import inspect
    from mtg_az.rnad_feed import NetFeed
    assert "train_speed.cap_gpu(device)" in inspect.getsource(NetFeed.__init__)


def test_cap_gpu_caps_each_cuda_device_once_and_never_a_cpu_one(monkeypatch):
    """Idempotent per device, and a CPU consumer opens no CUDA context. Exercised against a recorder, never a card."""
    import torch
    from mtg_az import train_speed
    calls = []
    monkeypatch.setattr(train_speed, "_CAPPED", set())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, i: calls.append((f, i)))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: (_ for _ in ()).throw(AssertionError("touched CUDA")))
    train_speed.cap_gpu("cpu")
    train_speed.cap_gpu(torch.device("cpu"))
    assert calls == []
    train_speed.cap_gpu("cuda:1")
    train_speed.cap_gpu(torch.device("cuda:1"))
    assert calls == [(train_speed.GPU_FRACTION, 1)]


def test_drafter_and_builder_nets_cap_the_allocator_on_their_own():
    """The choke point for the draft and build side: a DraftNet or DeckBuilderNet moved onto CUDA caps the allocator
    itself, so even a LEGACY trainer that never reaches train_speed cannot spill unseen."""
    import inspect
    from mtg_deckbuild.net import CapsGpu, DeckBuilderNet
    from mtg_deckbuild.draft_net import DraftNet
    assert "cap_gpu(" in inspect.getsource(CapsGpu._apply)
    for cls in (DeckBuilderNet, DraftNet):
        assert issubclass(cls, CapsGpu) and cls.__mro__.index(CapsGpu) < cls.__mro__.index(__import__("torch").nn.Module)


def test_card_tokens_static_table_matches_the_dense_layer():
    """The per-card static table is the dense first layer split in two: same tokens to float rounding, for an expanded
    table and a batch-1 table, and rows with their own static rows keep the dense path."""
    import torch
    from mtg_deckbuild.net import card_tokens, COUNT_DIM
    torch.manual_seed(0)
    S, d, N, B = 40, 16, 12, 5
    proj = torch.nn.Sequential(torch.nn.Linear(S + COUNT_DIM, d), torch.nn.LayerNorm(d), torch.nn.GELU(),
                               torch.nn.Linear(d, d)).double()
    table = torch.randn(1, N, S, dtype=torch.float64)
    cf = torch.rand(B, N, COUNT_DIM, dtype=torch.float64)
    dense = card_tokens(proj, table.expand(B, -1, -1), cf, table=False)
    for st in (table.expand(B, -1, -1), table):
        assert torch.allclose(card_tokens(proj, st, cf, table=True), dense, atol=1e-12)
    own = torch.randn(B, N, S, dtype=torch.float64)
    assert torch.equal(card_tokens(proj, own, cf, table=True), card_tokens(proj, own, cf, table=False))
