"""Synthetic cost probe for a duplex model with two text outputs and a routing head.

No speech, tools, API requests or learned checkpoint. See DUPLEX-BUDGET.md.
"""
import argparse
import gc
import json
from pathlib import Path
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

from probe import GIB, REV, load_model, train_probe

ROOT = Path(__file__).resolve().parent
VOCAB = 4096  # includes blank, padding and control tokens
ACTIONS = ("wait", "talk", "yield", "clarify", "local_tool", "delegate", "cancel", "confirm")


class DuplexCostModel(nn.Module):
    """Approximate the cost of dense frame-aligned supervision, not a trained agent."""
    def __init__(self, backbone):
        super().__init__()
        self.base = backbone
        self.cfg = backbone.cfg
        width = self.cfg.dim
        self.text = nn.Embedding(VOCAB, width)
        self.user_words = nn.Linear(width, VOCAB, bias=False)
        self.agent_words = nn.Linear(width, VOCAB, bias=False)
        self.action = nn.Linear(width, len(ACTIONS), bias=False)

    def forward(self, seq):
        # Dense random labels stress all outputs. In a real corpus these
        # streams would be aligned to the audio and sparse labels weighted.
        device = seq.device
        batch, steps = seq.shape[0], seq.shape[1] - 1
        user, agent, result = torch.randint(VOCAB, (3, batch, steps+1), device=device)
        actions = torch.randint(len(ACTIONS), (batch * steps,), device=device)
        x = self.base.embed(seq[:, :-1]) + self.text(agent[:, :-1]) + self.text(result[:, :-1])
        h = self.base.temporal(x).reshape(-1, self.cfg.dim)
        # As in Caramel, targets are delayed by codebook outside the model.
        target = seq[:, 1:, :self.cfg.dep_q].reshape(-1, self.cfg.dep_q)
        z = self.base.depformer(h, target[:, :-1])
        audio_loss = self.base.head_ce(z, target.t()).mean()
        user_loss = F.cross_entropy(self.user_words(h), user[:, 1:].reshape(-1))
        agent_loss = F.cross_entropy(self.agent_words(h), agent[:, 1:].reshape(-1))
        action_loss = F.cross_entropy(self.action(h), actions)
        return audio_loss + user_loss + agent_loss + action_loss, None


def run(small, steps):
    free = int(subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ], text=True).strip())
    cap = min(10.5, free / 1024 - 1.5)
    if cap < (4 if small else 9):
        raise SystemExit("Insufficient free GPU memory with desktop headroom.")
    torch.cuda.set_per_process_memory_fraction(cap * GIB / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(123)
    Caramel, Config, triton = load_model(ROOT / "vendor" / "caramel")
    cfg = Config(dim=640, num_heads=10, num_layers=12, dep_dim=256,
                 dep_heads=4, dep_layers=4) if small else Config()
    model = DuplexCostModel(Caramel(cfg)).cuda()
    parts = {name: sum(p.numel() for p in module.parameters())
             for name, module in model.named_children()}
    stats = train_probe(model, frames=750, steps=steps, accumulate=4)
    return {
        "kind": "synthetic capacity only, random weights and targets, no speech or API",
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "source_revision": REV, "triton": triton, "free_mib": free, "seed": 123,
        "allocator_cap_gib": round(cap, 3), "vocab": VOCAB, "actions": ACTIONS,
        "parameters": parts, "total": sum(parts.values()), "train": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.steps <= 200:
        parser.error("Choose between 1 and 200 optimizer updates.")
    reports = []
    for small in (True, False):
        reports.append(run(small, args.steps))
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(reports, indent=2))
