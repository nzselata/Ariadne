"""Build a PolicyValueNet from a checkpoint -- ONE definition, not eight.

*** EVERY SHAPE FIELD A CHECKPOINT RECORDS MUST BE CONSUMED HERE. ***
A checkpoint stores the shape it was trained at precisely so a caller does not have to guess, and
each field that went unread has cost a debugging session: `scalar_dim` (trunk.0 built at the
historical 21), `num_zones` (built at 6 after exile took it to 8 -- exactly the 1024 trunk.0 was
missing), and the three run_config architecture flags (`format_pool`/`card_edges`/
`deck_card_context`, which made every checkpoint trained after 2026-08-05 unloadable for play:
trunk.0 wanted 5705 and the caller built 4169). `trunk_norm` is the one whose omission is SILENT
rather than a size mismatch -- LayerNorm adds tensors instead of resizing one, so a net built
without it swallows them as "unexpected" and runs an unnormalised trunk on normalised weights.

Before 2026-08-16 this block was duplicated across `self_play.build_agent`, `train_large` and five
`tools/` scripts. That is the same shape as the bridge-launch drift recorded in `bridge_lib.ps1`:
each copy carried its own subset of the lessons, so a fix in one never reached the others. Add new
shape fields HERE.
"""
from __future__ import annotations

from pathlib import Path

import torch

from mtg_az.encoding import CARD_FEAT_DIM, MAX_ACTIONS, MAX_CARDS
from mtg_az.layout import check as check_layout
from mtg_az.candidate_layout import cand_feat_dim
from mtg_az.network import PolicyValueNet


def run_config(payload: dict) -> dict:
    """A checkpoint's run_config, or {} for older checkpoints that carry none."""
    return (payload.get("run_config") or {}) if isinstance(payload, dict) else {}


def load_payload(model: Path, device) -> dict:
    """The raw checkpoint dict, or {} when the path does not exist (fresh-net bootstrap).

    *** REFUSES A CHECKPOINT BUILT AT A DIFFERENT ENCODER LAYOUT. ***
    Every consumer that loads a net comes through here, which is why the check lives here and not
    in each caller -- the same argument this module's docstring makes about shape fields. The
    weights address feature slots BY POSITION, so a layout whose slots moved silently repoints all
    of them: no error, correct shapes, plausible outputs, different function. That failure has
    already happened once here (2026-08-01, a Java encoder at 4 zones / 10 scalars against Python's
    6-plus-per-card-features) and went unnoticed because nothing raised.

    A checkpoint with NO layout_hash predates the check and is warned about, not refused -- see
    mtg_az.layout.check for why that asymmetry is deliberate.
    """
    model = Path(model)
    if not model.exists():
        return {}
    payload = torch.load(model, map_location=device, weights_only=False)
    if isinstance(payload, dict):
        check_layout(payload.get("layout_hash"), what="checkpoint", path=str(model))
    return payload


def _required(payload: dict, key: str):
    """Read a shape field, or refuse. A default here silently builds the wrong network."""
    if payload.get(key) is None:
        raise ValueError(
            "checkpoint does not record %r, so the network cannot be rebuilt at the shape it was "
            "trained at. Loading it anyway would construct a differently shaped net and fill it "
            "with strict=False, producing a partly random model that still exports and still "
            "scores." % key)
    return payload[key]


def build_net_from_payload(payload: dict, *, card_dim: int, device) -> PolicyValueNet:
    """Construct a PolicyValueNet shaped by what `payload` says it was trained at."""
    cfg = run_config(payload)
    return PolicyValueNet(
        card_dim=card_dim,
        max_actions=MAX_ACTIONS,
        # *** NO SILENT FALLBACK. *** These were payload.get(..., 512) and (..., 2), so a
        # checkpoint missing them was rebuilt at a DIFFERENT SHAPE and then loaded with
        # strict=False -- which drops every mismatched tensor and yields a partly random net that
        # exports and runs and scores plausibly. This function's own contract note says exactly
        # that. A checkpoint that cannot say its own shape cannot be rebuilt; say so.
        hidden_dim=int(_required(payload, "hidden_dim")),
        trunk_depth=int(_required(payload, "trunk_depth")),
        # card_feat_dim absent => a legacy name-only checkpoint (trained before per-card features
        # existed) or no checkpoint at all. Fall back to the CURRENT encoding constant, not a stale
        # literal: state_to_indices always emits CARD_FEAT_DIM-wide features regardless of what an
        # old checkpoint claims, so a from-scratch net must match that or every forward shape-fails.
        card_feat_dim=int(payload.get("card_feat_dim", CARD_FEAT_DIM)),
        pool_mode=str(payload.get("pool_mode", "mean")),
        # 21 is the historical width of any checkpoint predating the field; _fit_scalars then trims
        # today's wider encoder vector down for it.
        scalar_dim=int(payload.get("scalar_dim", 21)),
        num_zones=int(payload.get("num_zones", 6)),
        num_lib_zones=int(payload.get("num_lib_zones", 0)),
        plan_feat_dim=int(payload.get("plan_feat_dim", 0)),
        # cand_feat_dim and max_cards_per_zone were absent here, so a checkpoint trained WITH
        # per-candidate features rebuilt without them and then loaded with strict=False. That
        # combination is the dangerous one: strict=False forgives missing keys, and only the SIZE
        # MISMATCH on candidate_scorer.0.weight (1699 vs 1412 = exactly cand_feat_dim) made it
        # loud. Default to the current constants for the same reason card_feat_dim does -- a
        # from-scratch net must match what the encoder emits today, not a stale literal.
        cand_feat_dim=int(payload.get("cand_feat_dim", cand_feat_dim())),
        max_cards_per_zone=int(payload.get("max_cards_per_zone", MAX_CARDS)),
        format_pool=bool(cfg.get("format_pool")),
        card_edges=bool(cfg.get("card_edges")),
        deck_card_context=bool(cfg.get("deck_card_context")),
        trunk_norm=str(cfg.get("trunk_norm", "none")),
        deck_dropout=float(cfg.get("deck_dropout", 0.0)),
        # Read from the WEIGHTS, not the run config: every net train_rnad.build_net builds carries the projection, and
        # a rebuild without it would drop a trained one under strict=False and export a different function.
        target_slot="target_slot_proj.weight" in payload.get("model_state_dict", {}),
        lib_context="lib_ctx.weight" in payload.get("model_state_dict", {}),
    ).to(device)


def load_policy_value_net(model: Path, *, card_dim: int, device,
                          eval_mode: bool = True) -> tuple[PolicyValueNet, dict]:
    """(net, payload) for `model`, built at the checkpoint's own recorded shape and loaded.

    strict=False forgives MISSING keys (an older checkpoint predating an additive head). UNEXPECTED
    keys are never benign -- the checkpoint carries weights this net has no slot for, i.e. the
    architecture was rebuilt wrong and the dropped tensors change what the net computes -- so they
    are announced loudly rather than raised, keeping a stale-key checkpoint loadable but not silent.
    Note strict=False does NOT cover a size mismatch, which is the one mercy that makes a wrong
    `scalar_dim`/`num_zones` loud instead of silent.
    """
    payload = load_payload(model, device)
    net = build_net_from_payload(payload, card_dim=card_dim, device=device)
    if payload:
        inc = net.load_state_dict(payload.get("model_state_dict", payload), strict=False)
        if getattr(inc, "unexpected_keys", None):
            ks = list(inc.unexpected_keys)
            print(f"*** WARNING: {len(ks)} checkpoint tensors had no slot in the net and were "
                  f"DROPPED: {ks[:6]}{' ...' if len(ks) > 6 else ''} -- the net was almost "
                  f"certainly built from the wrong run_config and is computing a different "
                  f"function than the one trained.", flush=True)
    if eval_mode:
        net.eval()
    return net, payload
