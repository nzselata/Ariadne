"""Round an EXISTING checkpoint's big layers to bf16 so the Java actor holds them in bf16, keeping a backup.

New checkpoints are rounded when written (train_rnad.save_checkpoint -> round_big_bf16_); this brings one written
before that into line, then re-exports its .bin so Java and the checkpoint the next generation trains from hold the
same values. The original is kept beside it as <stem>.pre_bf16.pt / .pre_bf16.bin. Prints each layer's largest change.

    .venv\\Scripts\\python.exe -m tools.round_checkpoint_bf16 checkpoints\\p5pilot\\gen074.pt
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.train_rnad import BF16_LAYERS    # noqa: E402


def main() -> None:
    for arg in sys.argv[1:]:
        pt = Path(arg)
        bak = pt.with_name(pt.stem + ".pre_bf16.pt")
        if bak.exists():
            raise SystemExit("%s exists: this checkpoint was already rounded once; refusing to overwrite the backup"
                             % bak)
        shutil.copy2(pt, bak)
        b = pt.with_suffix(".bin")
        if b.exists():
            shutil.copy2(b, b.with_name(b.stem + ".pre_bf16.bin"))
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"]
        changes = {}
        with torch.no_grad():
            for k, v in sd.items():
                base = k.split("module.")[-1]
                if v.dtype.is_floating_point and ((base.startswith("trunk.") and base.endswith(".weight"))
                                                  or base in BF16_LAYERS):
                    r = v.to(torch.bfloat16).to(v.dtype)
                    changes[base] = float((r - v).abs().max())
                    sd[k] = r
        torch.save(ck, pt)
        subprocess.run([sys.executable, str(ROOT / "tools" / "export_weights.py"), "--model", str(pt), "--out", str(b)],
                       check=True)
        print(json.dumps({"checkpoint": str(pt), "backup": str(bak), "max_change_by_layer": changes}), flush=True)


if __name__ == "__main__":
    main()
