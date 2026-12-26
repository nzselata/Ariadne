"""Interactive card-embedding viewer: pick a light-encoder checkpoint, search for a card (by name
or oracle text) to prepopulate its oracle text and 34-d structured feature vector, hand-edit any of
it, and get back both the checkpoint's predicted rate/strength metrics and its 10 nearest cards --
a debugging/qualitative-eval tool for the embedding models, with no bearing on the AZ/deckbuild
training or play pipeline. Run with:
    python -m mtg_embed.web
or via tools/run_embed_viewer.ps1, which also opens an ngrok tunnel for remote access.
"""

from __future__ import annotations

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from mtg_deckbuild.card_features import STRUCTURED_DIM, CardFeatureTable, feature_vector, parse_segment
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.model import RateHead
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_light_strength import StrengthHead
from mtg_embed.web_frontend import HOME_HTML

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = ROOT / "checkpoints"
DEFAULT_CATALOG = ROOT / "data" / "catalog.json"
CACHE_DIR = ROOT / "data" / "viewer_cache"

# Light checkpoints are a few MB; DistilBERT-era checkpoints (checkpoints/checkpoint-*.pt,
# clean/, functional/) run 250-800 MB and must never be torch.load'd during the metadata scan.
SCAN_SIZE_LIMIT = 50 * 1024 * 1024
DEFAULT_STRENGTH_TARGETS = ("gih", "iwd", "ata")


def scan_checkpoints(root: Path) -> list[dict[str, Any]]:
    """Discover every light-encoder checkpoint under root, without ever loading a heavy
    (non-light) one -- see SCAN_SIZE_LIMIT."""
    versions: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.pt")):
        try:
            if p.stat().st_size > SCAN_SIZE_LIMIT:
                continue
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(ckpt, dict) or not ckpt.get("light"):
            continue
        vid = p.relative_to(root).with_suffix("").as_posix()
        versions.append({
            "id": vid,
            "path": p,
            "step": ckpt.get("step"),
            "has_strength": "strength_head_state_dict" in ckpt,
            "has_matchup": "matchup_net_state_dict" in ckpt,
            "val_mean_r": ckpt.get("val_mean_r"),
            "val_detail": ckpt.get("val_detail"),
        })
        del ckpt
    versions.sort(key=lambda v: v["id"])
    return versions


class AppState:
    def __init__(self, catalog_path: Path, device: torch.device) -> None:
        self.device = device
        self.catalog_path = catalog_path
        self.catalog: list[dict] = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.oracle_texts = [oracle_text_only(c.get("segment", "")) for c in self.catalog]
        self.names_lower = [c["name"].lower() for c in self.catalog]
        self.texts_lower = [t.lower() for t in self.oracle_texts]
        self.name_index = {name_l: i for i, name_l in enumerate(self.names_lower)}

        features = CardFeatureTable(catalog_path)
        self.feature_matrix = np.stack(
            [features.vector(c["name"]) for c in self.catalog]
        ).astype(np.float32)  # (N, 34), model units

        mean = self.feature_matrix.mean(axis=0)
        std = self.feature_matrix.std(axis=0)
        std = np.clip(std, 0.05, None)  # floor so a near-constant dim can't blow up standardization
        self.feature_mean = mean
        self.feature_std = std

        standardized = (self.feature_matrix - mean) / std
        norms = np.linalg.norm(standardized, axis=1, keepdims=True)
        norms[norms < 1e-6] = 1.0
        self.catalog_feat_norm = torch.tensor(
            standardized / norms, dtype=torch.float32, device=device
        )  # (N, 34), unit rows, independent of which encoder version is selected
        self.catalog_feat_raw = torch.tensor(self.feature_matrix, dtype=torch.float32, device=device)

        self.versions = scan_checkpoints(CHECKPOINTS_DIR)
        self.bundles: dict[str, "VersionBundle"] = {}

    def version_meta(self, version_id: str) -> dict[str, Any]:
        for v in self.versions:
            if v["id"] == version_id:
                return v
        raise HTTPException(status_code=404, detail=f"Unknown version '{version_id}'")


class VersionBundle:
    def __init__(
        self,
        tokenizer: MtgTokenizer,
        encoder: LightCardEncoder,
        rate_head: RateHead,
        strength_head: StrengthHead | None,
        strength_targets: tuple[str, ...],
        max_len: int,
        catalog_emb: torch.Tensor,
        catalog_emb_norm: torch.Tensor,
        rate_scores_sorted: np.ndarray,
        strength_scores_sorted: dict[str, np.ndarray],
    ) -> None:
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.rate_head = rate_head
        self.strength_head = strength_head
        self.strength_targets = strength_targets
        self.max_len = max_len
        self.catalog_emb = catalog_emb
        self.catalog_emb_norm = catalog_emb_norm
        self.rate_scores_sorted = rate_scores_sorted
        self.strength_scores_sorted = strength_scores_sorted


def _embed_batched(
    encoder: LightCardEncoder, tokenizer: MtgTokenizer, texts: list[str], max_len: int,
    device: torch.device, batch_size: int = 512,
) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids = tokenizer.batch(texts[i:i + batch_size], max_len, device)
            chunks.append(encoder(ids))
    return torch.cat(chunks, dim=0)


def _cache_path(version_id: str, ckpt_path: Path, catalog_path: Path) -> Path:
    safe_id = version_id.replace("/", "__")
    key = f"{ckpt_path.stat().st_mtime_ns}-{catalog_path.stat().st_mtime_ns}"
    return CACHE_DIR / f"{safe_id}-{key}.pt"


def build_bundle(state: AppState, version_id: str) -> VersionBundle:
    meta = state.version_meta(version_id)
    ckpt = torch.load(meta["path"], map_location=state.device, weights_only=False)

    tokenizer = MtgTokenizer.from_checkpoint(ckpt)
    encoder = LightCardEncoder(
        tokenizer.vocab_size, embedding_dim=ckpt["embedding_dim"], d_model=ckpt["d_model"],
        n_layers=ckpt["n_layers"], max_len=ckpt["max_len"],
    ).to(state.device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()

    rate_head = RateHead(ckpt["embedding_dim"], feature_dim=STRUCTURED_DIM).to(state.device)
    rate_head.load_state_dict(ckpt["rate_head_state_dict"])
    rate_head.eval()

    strength_head = None
    strength_targets: tuple[str, ...] = ()
    if "strength_head_state_dict" in ckpt:
        strength_targets = tuple(ckpt.get("targets", DEFAULT_STRENGTH_TARGETS))
        strength_head = StrengthHead(
            ckpt["embedding_dim"], feature_dim=STRUCTURED_DIM, n_targets=len(strength_targets),
        ).to(state.device)
        strength_head.load_state_dict(ckpt["strength_head_state_dict"])
        strength_head.eval()

    cache_path = _cache_path(version_id, meta["path"], state.catalog_path)
    cached = None
    if cache_path.exists():
        try:
            cached = torch.load(cache_path, map_location=state.device, weights_only=False)
        except Exception:
            cached = None

    if cached is not None:
        catalog_emb = cached["catalog_emb"].to(state.device)
        rate_scores_sorted = cached["rate_scores_sorted"]
        strength_scores_sorted = cached["strength_scores_sorted"]
    else:
        print(f"[embed viewer] building catalog cache for {version_id} ({len(state.catalog)} cards)...")
        catalog_emb = _embed_batched(encoder, tokenizer, state.oracle_texts, ckpt["max_len"], state.device)
        with torch.no_grad():
            rate_logits = rate_head.score(catalog_emb, state.catalog_feat_raw).cpu().numpy()
            rate_scores_sorted = np.sort(rate_logits)
            strength_scores_sorted = {}
            if strength_head is not None:
                preds = strength_head(catalog_emb, state.catalog_feat_raw).cpu().numpy()
                for i, t in enumerate(strength_targets):
                    strength_scores_sorted[t] = np.sort(preds[:, i])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({
            "catalog_emb": catalog_emb.cpu(),
            "rate_scores_sorted": rate_scores_sorted,
            "strength_scores_sorted": strength_scores_sorted,
        }, cache_path)
        print(f"[embed viewer] cached {version_id} -> {cache_path.name}")

    catalog_emb_norm = F.normalize(catalog_emb, dim=-1)
    return VersionBundle(
        tokenizer, encoder, rate_head, strength_head, strength_targets, ckpt["max_len"],
        catalog_emb, catalog_emb_norm, rate_scores_sorted, strength_scores_sorted,
    )


def get_bundle(state: AppState, version_id: str) -> VersionBundle:
    bundle = state.bundles.get(version_id)
    if bundle is None:
        bundle = build_bundle(state, version_id)
        state.bundles[version_id] = bundle
    return bundle


def percentile_of(sorted_arr: np.ndarray, value: float) -> float:
    if sorted_arr.size == 0:
        return 0.0
    idx = np.searchsorted(sorted_arr, value, side="right")
    return 100.0 * float(idx) / float(sorted_arr.size)


class CardFeaturesResponse(BaseModel):
    name: str
    segment: str
    oracle_text: str
    features: list[float]


class DeriveRequest(BaseModel):
    name: str = ""
    segment: str


class EvaluateRequest(BaseModel):
    version: str
    oracle_text: str = ""
    features: list[float] = Field(min_length=STRUCTURED_DIM, max_length=STRUCTURED_DIM)
    top_k: int = Field(default=10, ge=1, le=50)
    feature_weight: float = Field(default=0.25, ge=0.0, le=1.0)


def create_app(catalog_path: Path = DEFAULT_CATALOG) -> FastAPI:
    state: dict[str, AppState] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not catalog_path.exists():
            raise RuntimeError(f"Missing catalog at {catalog_path}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[embed viewer] loading catalog + scanning checkpoints on {device}...")
        state["app"] = AppState(catalog_path, device)
        print(f"[embed viewer] ready: {len(state['app'].catalog)} cards, "
              f"{len(state['app'].versions)} light checkpoints")
        yield

    app = FastAPI(title="MTG Card Embed Viewer", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def home() -> str:
        return HOME_HTML

    @app.get("/api/health")
    async def health() -> dict:
        s = state["app"]
        return {
            "device": str(s.device),
            "cards": len(s.catalog),
            "versions": len(s.versions),
            "warm_versions": sorted(s.bundles.keys()),
        }

    @app.get("/api/versions")
    async def versions() -> list[dict]:
        s = state["app"]
        return [
            {
                "id": v["id"],
                "label": v["id"],
                "step": v["step"],
                "has_strength": v["has_strength"],
                "has_matchup": v["has_matchup"],
                "val_mean_r": v["val_mean_r"],
                "val_detail": v["val_detail"],
                "warm": v["id"] in s.bundles,
            }
            for v in s.versions
        ]

    @app.get("/api/cards")
    async def search_cards(q: str = "", limit: int = 20) -> list[dict]:
        s = state["app"]
        query = q.strip().lower()
        if not query:
            return []

        prefix_hits, name_hits, text_hits = [], [], []
        for i, name_l in enumerate(s.names_lower):
            if name_l.startswith(query):
                prefix_hits.append(i)
            elif query in name_l:
                name_hits.append(i)
            elif query in s.texts_lower[i]:
                text_hits.append(i)
            if len(prefix_hits) + len(name_hits) >= limit * 3:
                break

        def make_hit(i: int, match: str) -> dict:
            c = s.catalog[i]
            text = s.oracle_texts[i]
            if match == "text":
                pos = s.texts_lower[i].find(query)
                start = max(0, pos - 30)
                end = min(len(text), pos + len(query) + 30)
                snippet = ("…" if start > 0 else "") + text[start:end] + ("…" if end < len(text) else "")
            else:
                snippet = text[:80] + ("…" if len(text) > 80 else "")
            return {"name": c["name"], "segment": c["segment"], "match": match, "snippet": snippet}

        results = [make_hit(i, "name") for i in prefix_hits[:limit]]
        if len(results) < limit:
            results += [make_hit(i, "name") for i in name_hits[:limit - len(results)]]
        if len(results) < limit:
            results += [make_hit(i, "text") for i in text_hits[:limit - len(results)]]
        return results

    @app.get("/api/card/{name:path}", response_model=CardFeaturesResponse)
    async def get_card(name: str) -> CardFeaturesResponse:
        s = state["app"]
        idx = s.name_index.get(name.lower(), -1)
        if idx < 0:
            raise HTTPException(status_code=404, detail=f"Card '{name}' not in catalog")
        c = s.catalog[idx]
        return CardFeaturesResponse(
            name=c["name"], segment=c["segment"], oracle_text=s.oracle_texts[idx],
            features=s.feature_matrix[idx].tolist(),
        )

    @app.post("/api/derive")
    async def derive(body: DeriveRequest) -> dict:
        feat = parse_segment(body.name or "Custom Card", body.segment)
        vec = feature_vector(feat)
        return {"oracle_text": oracle_text_only(body.segment), "features": vec.tolist()}

    @app.post("/api/evaluate")
    async def evaluate(body: EvaluateRequest) -> dict:
        s = state["app"]
        bundle = get_bundle(s, body.version)

        text = body.oracle_text.strip()
        feat = np.asarray(body.features, dtype=np.float32)
        feat_t = torch.tensor(feat, dtype=torch.float32, device=s.device).unsqueeze(0)

        token_ids = bundle.tokenizer.encode(text, max_len=bundle.max_len)
        emb = _embed_batched(bundle.encoder, bundle.tokenizer, [text], bundle.max_len, s.device)  # (1, dim)

        metrics = []
        with torch.no_grad():
            rate_logit = bundle.rate_head.score(emb, feat_t).item()
            rate_prob = torch.sigmoid(torch.tensor(rate_logit)).item()
        metrics.append({
            "key": "pick_score", "label": "Pick score (rate head, raw logit)", "value": rate_logit,
            "percentile": percentile_of(bundle.rate_scores_sorted, rate_logit),
            "note": "Trained via listwise pick-vs-pass cross-entropy over real packs -- the "
                    "absolute number isn't calibrated, only its rank among other cards matters.",
        })
        metrics.append({
            "key": "pick_prob", "label": "Pick score (sigmoid)", "value": rate_prob,
            "percentile": percentile_of(bundle.rate_scores_sorted, rate_logit),
            "note": None,
        })
        if bundle.strength_head is not None:
            with torch.no_grad():
                preds = bundle.strength_head(emb, feat_t)[0].cpu().numpy()
            labels = {
                "gih": "Strength: games-in-hand win rate",
                "iwd": "Strength: improvement-when-drawn",
                "ata": "Strength: average-taken-at",
            }
            for i, t in enumerate(bundle.strength_targets):
                value = float(preds[i])
                sorted_arr = bundle.strength_scores_sorted.get(t, np.asarray([]))
                metrics.append({
                    "key": t, "label": labels.get(t, t), "value": value,
                    "percentile": percentile_of(sorted_arr, value),
                    "note": "Cross-format strength scale: roughly +2 = bomb, -2 = unplayable.",
                })

        e_norm = F.normalize(emb, dim=-1)[0]  # (dim,)
        f_std = (feat - s.feature_mean) / s.feature_std
        f_norm_np = f_std / max(np.linalg.norm(f_std), 1e-6)
        f_norm = torch.tensor(f_norm_np, dtype=torch.float32, device=s.device)

        text_sims = bundle.catalog_emb_norm @ e_norm
        feat_sims = s.catalog_feat_norm @ f_norm
        w = body.feature_weight
        blended = (1.0 - w) * text_sims + w * feat_sims

        top_k = min(body.top_k, blended.shape[0])
        top_scores, top_idx = torch.topk(blended, top_k)
        neighbors = []
        for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_idx.tolist()), start=1):
            c = s.catalog[idx]
            neighbors.append({
                "rank": rank, "name": c["name"], "segment": c["segment"], "score": score,
                "text_sim": float(text_sims[idx].item()), "feature_sim": float(feat_sims[idx].item()),
            })

        return {
            "version": body.version,
            "oracle_text": text,
            "token_count": len(token_ids),
            "metrics": metrics,
            "neighbors": neighbors,
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.catalog)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
