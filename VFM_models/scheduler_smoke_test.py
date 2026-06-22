import sys
import math
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.training import warmup_cosine_multiplier


def main() -> None:
    backbone = torch.nn.Parameter(torch.zeros(1))
    head = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD(
        [{"params": [backbone], "lr": 3e-5}, {"params": [head], "lr": 3e-4}]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: warmup_cosine_multiplier(epoch, 100, 5, 0.01),
    )
    used_lrs = []
    for _ in range(100):
        used_lrs.append(tuple(group["lr"] for group in optimizer.param_groups))
        optimizer.step()
        scheduler.step()
    assert math.isclose(used_lrs[0][0], 6e-6)
    assert math.isclose(used_lrs[0][1], 6e-5)
    assert math.isclose(used_lrs[4][0], 3e-5)
    assert math.isclose(used_lrs[4][1], 3e-4)
    assert all(abs(head_lr / backbone_lr - 10) < 1e-9 for backbone_lr, head_lr in used_lrs)
    assert abs(used_lrs[-1][0] - 3e-7) < 1e-12
    assert abs(used_lrs[-1][1] - 3e-6) < 1e-12
    for epoch in (1, 2, 3, 4, 5, 6, 30, 50, 80, 99, 100):
        backbone_lr, head_lr = used_lrs[epoch - 1]
        print(epoch, f"{backbone_lr:.10g}", f"{head_lr:.10g}")
    print("SCHEDULER_SMOKE_TEST_OK")


if __name__ == "__main__":
    main()
