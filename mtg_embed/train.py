"""Train Magic card text embeddings with contrastive learning."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from mtg_embed.dataset import DeckContrastiveDataset, collate_deck_batch
from mtg_embed.model import CardTextEncoder, deck_labeled_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_decklists = Path(__file__).resolve().parent.parent / "Decklists.txt"
    default_output = Path(__file__).resolve().parent.parent / "checkpoints"

    parser.add_argument("--decklists", type=Path, default=default_decklists)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64, help="Number of decklists per step")
    parser.add_argument("--cards-per-deck", type=int, default=4, help="Cards sampled per decklist")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-decks", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", action="store_false", dest="fp16")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint to resume from")
    return parser.parse_args()


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: CardTextEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "args": vars(args),
        "model_name": model.model_name,
        "embedding_dim": args.embedding_dim,
        "max_length": args.max_length,
    }
    path = output_dir / f"checkpoint-{step}.pt"
    torch.save(checkpoint, path)
    torch.save(checkpoint, output_dir / "checkpoint-latest.pt")
    print(f"Saved checkpoint at step {step}", flush=True)


def load_checkpoint(
    checkpoint_path: Path,
    model: CardTextEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if checkpoint.get("scheduler_state_dict") and scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    step = int(checkpoint["step"])
    print(f"Resumed from {checkpoint_path} at step {step}", flush=True)
    return step


def train() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    model = CardTextEncoder(
        model_name=args.model_name,
        embedding_dim=args.embedding_dim,
        from_scratch=args.from_scratch,
        max_length=args.max_length,
    ).to(device)

    dataset = DeckContrastiveDataset(
        args.decklists,
        seed=args.seed,
        max_decks=args.max_decks,
        cards_per_deck=args.cards_per_deck,
    )

    def collate_fn(batch):
        return collate_deck_batch(batch, model.tokenizer, max_length=args.max_length)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )
    use_fp16 = args.fp16 and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_fp16)

    step = 0
    running_loss = 0.0
    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)

    if args.resume:
        step = load_checkpoint(args.resume, model, optimizer, scheduler)

    progress = tqdm(total=args.max_steps, initial=step, desc="Training")
    data_iter = iter(loader)

    while step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        deck_ids = batch["deck_ids"].to(device, non_blocking=True)

        with autocast("cuda", enabled=use_fp16):
            embeddings = model(input_ids, attention_mask)
            loss = deck_labeled_loss(embeddings, deck_ids, temperature=args.temperature)
            loss = loss / args.grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % args.grad_accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        running_loss += loss.item() * args.grad_accum
        step += 1
        progress.update(1)

        if step % args.log_every == 0:
            avg_loss = running_loss / args.log_every
            elapsed = time.time() - start_time
            steps_per_sec = args.log_every / elapsed
            progress.set_postfix(
                loss=f"{avg_loss:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
                steps_per_sec=f"{steps_per_sec:.2f}",
            )
            print(
                f"step={step} loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"steps_per_sec={steps_per_sec:.2f}",
                flush=True,
            )
            running_loss = 0.0
            start_time = time.time()

        if step % args.save_every == 0:
            save_checkpoint(args.output_dir, step, model, optimizer, scheduler, args)

    progress.close()
    save_checkpoint(args.output_dir, step, model, optimizer, scheduler, args)
    print(f"Training complete. Checkpoints saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    train()
