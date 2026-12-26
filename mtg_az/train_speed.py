"""How does a trainer run its per-batch work fast? The one place every gameplay trainer gets its step speedups from.

*** EVERY TRAINER GOES THROUGH HERE. *** Trainers written fresh on `RnadCorpus` rediscovered the same bottleneck again and
again: one Python thread issuing the forward and backward as many small GPU operations, the GPU idle between them,
one CPU core pinned. Batch assembly is NOT that bottleneck (`RnadCorpus.iter_batches` already vectorises it and
overlaps it on a prefetch thread; a process pool was measured and rejected on Windows because every worker re-opens
each memmap and pays a spawn per epoch). The per-operation overhead of the step is, and compiling the step removes it.
`tests/test_trainers_use_train_speed.py` fails for any trainer that builds its own step loop without this module.

`compiled(fn)` wraps a per-batch function (a forward, a loss) in `torch.compile`. Shapes vary across batches (the last
batch, a library tail's width, a batch's candidate count), so it compiles with dynamic shapes rather than recompiling
per shape. It REFUSES, rather than silently running eager, when compilation is on and Triton is missing: an eager
fallback is the slow path nobody notices. `--no-compile` (or `enabled=False`) is the deliberate eager arm, for an
equivalence check or a model the compiler cannot trace.
"""
from __future__ import annotations

import importlib.util
import os
import sys

# *** SHORT CACHE PATHS, OR COMPILATION FAILS ON WINDOWS. *** Triton and inductor name their cache files after the fused
# kernel, which runs to well over a hundred characters, under a per-process temp directory; below the default
# %TEMP%\torchinductor_<user> the full path passes Windows' 260-character limit and the compile dies with
# FileNotFoundError. A short root keeps every path under it. An explicitly set variable wins.
if os.name == "nt":
    os.environ.setdefault("TRITON_CACHE_DIR", r"C:\tc\triton")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"C:\tc\inductor")


def add_args(ap) -> None:
    """The flags every trainer exposes for its step."""
    ap.add_argument("--compile", action=__import__("argparse").BooleanOptionalAction, default=True,
                    help="compile the per-batch step (torch.compile, dynamic shapes); --no-compile runs it eager")
    ap.add_argument("--static-table", action=__import__("argparse").BooleanOptionalAction, default=True,
                    help="drafter/builder nets: the card projection's static part once per card, not per row "
                         "(mtg_deckbuild.net.card_tokens); off = the dense first layer")


# *** NO TRAINER SPILLS INTO SYSTEM RAM. *** On Windows the driver lets CUDA allocations overflow into shared system memory
# instead of failing: VRAM pegs, the GPU reads "busy" at a fraction of its power, and every step crawls over PCIe with
# nothing in the log to say so. One wide batch (a spell decision offered once per legal target pads its batch to its
# own width) is enough to tip a 12 GB card over, and the caching allocator then keeps the spilled pages. Capping the
# allocator turns that into an out-of-memory error at the step that caused it. The cap lives here, not in each
# trainer, because copies of it kept being left out of new trainers; every trainer reaches this module (enforced by
# tests/test_trainers_use_train_speed.py). `rnad_feed.NetFeed` applies it too, because every GPU consumer of a corpus
# builds a feed before its first batch, and some (scorers, a pre-training pass) run batches before any compile.
GPU_FRACTION = 0.95
_CAPPED = set()


def cap_gpu(device=None) -> None:
    """Cap the CUDA caching allocator below the card's memory, once per device, so a spill raises instead of crawling.

    A `device` that is not CUDA is left alone: a CPU consumer must not open a CUDA context just to cap a card it never
    uses. No device means the current one (the compile entry points below)."""
    import torch
    if not torch.cuda.is_available():
        return
    dv = None if device is None else torch.device(device)
    if dv is not None and dv.type != "cuda":
        return
    idx = dv.index if dv is not None and dv.index is not None else torch.cuda.current_device()
    if idx in _CAPPED:
        return
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, idx)
    _CAPPED.add(idx)
    print("train_speed: CUDA allocator capped at %.0f%% of device %d (a spill raises, never crawls)"
          % (100 * GPU_FRACTION, idx), file=sys.stderr, flush=True)


def _can_compile(enabled: bool, name: str) -> bool:
    """Whether to compile `name`: False (said aloud) when disabled or without CUDA; exits when Triton is missing."""
    cap_gpu()
    if not enabled:
        print("train_speed: %s runs EAGER (--no-compile)" % name, file=sys.stderr, flush=True)
        return False
    import torch
    if not torch.cuda.is_available():
        print("train_speed: %s runs EAGER (no CUDA device)" % name, file=sys.stderr, flush=True)
        return False
    if importlib.util.find_spec("triton") is None:
        sys.exit("train_speed: compiling %s needs Triton (pip install triton-windows matching torch %s), or pass "
                 "--no-compile to run it eager on purpose" % (name, torch.__version__))
    if os.name == "nt":
        # *** AND SHORT KERNEL NAMES. *** The short cache root above is not enough on its own: inductor names a fused
        # kernel's files after every op fused into it, and a loss that fuses a dozen ops (the R-NaD policy core) yields
        # a file name that passes 260 characters by itself. Generic names change nothing but the file names.
        import torch._inductor.config as inductor_config
        inductor_config.triton.descriptive_names = False
    return True


def compiled(fn, enabled: bool = True, name: str = "step"):
    """`fn` compiled for the GPU, or `fn` itself when disabled. Refuses to run eager by accident."""
    if not _can_compile(enabled, name):
        return fn
    import torch
    print("train_speed: %s compiled (torch.compile, dynamic shapes)" % name, file=sys.stderr, flush=True)
    return torch.compile(fn, dynamic=True)


# A trainer that holds several nets of one class (a builder's three roles and their anchors, a drafter and its anchor)
# compiles the class's forward once per distinct structure and call pattern. The default limit of compiled variants per
# frame is below that count, and past it dynamo runs the frame EAGER with only a log warning: the silent slow path.
# The limit is raised so every variant compiles, and hitting it anyway raises instead of falling back.
RECOMPILE_LIMIT = 64


def compile_net(net, enabled: bool = True, name: str = "net"):
    """Compile `net`'s whole call (`nn.Module.compile`, dynamic shapes) in place and return it: every `net(...)` call
    site of a trainer gets the compiled forward without being rewritten. The state dict's keys are unchanged (unlike
    wrapping the module), so checkpoints save and load as before. Other methods (`encode_format`, a head called on
    its own) stay eager."""
    if not _can_compile(enabled, name):
        return net
    import torch._dynamo.config as dyn
    dyn.cache_size_limit = max(int(dyn.cache_size_limit), RECOMPILE_LIMIT)
    if hasattr(dyn, "fail_on_cache_limit_hit"):
        dyn.fail_on_cache_limit_hit = True
    print("train_speed: %s compiled (nn.Module.compile, dynamic shapes)" % name, file=sys.stderr, flush=True)
    net.compile(dynamic=True)
    return net


def compile_heads(net, enabled: bool = True):
    """Attach a compiled (logits, value) function to `net`; `train_rnad.heads` uses it for that net from then on.

    Only the net's part is compiled, over tensors: the state encoding, the target-slot vectors, candidate scoring and
    the value head. The feed's embedding gathers and candidate-argument assembly stay outside, because the feed is a
    per-corpus Python object and compiling across it would recompile once per corpus. Tools that never call this keep
    the eager `heads`, unchanged.
    """
    cap_gpu()
    def fn(z, s, l, e, tslot, cand):
        hidden, per_card, _ = net.encode_state(z, s, lib_zones=l, card_edges=e, return_cards=True)
        tv = net.target_slot_vectors(per_card, tslot) if net.target_slot_proj is not None else None
        logits = net.score_candidates(hidden, target_vec=tv, **cand)
        return logits, net.value_head(hidden).squeeze(-1)
    net._az_heads = compiled(fn, enabled=enabled, name="policy/value heads") if enabled else None
    return net


def prepare_net(net, args, name: str = "net", compile_it: bool = True):
    """A drafter/builder net set up the way the trainer's flags say: the per-card static table (`--static-table`) and,
    when `compile_it`, the compiled call (`--compile`). Reference nets that only answer under no_grad take the table
    too, so a ratio or a KL compares two nets computed the same way. Prints the resolved settings."""
    if hasattr(net, "static_table"):
        net.static_table = bool(getattr(args, "static_table", True))
    print("train_speed: %s static_table=%s" % (name, getattr(net, "static_table", None)), file=sys.stderr, flush=True)
    if compile_it:
        compile_net(net, enabled=bool(getattr(args, "compile", True)), name=name)
    return net
