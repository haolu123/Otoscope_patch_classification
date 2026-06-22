import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.models import build_model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = torch.randn(1, 3, 224, 224, device=device)
    for model_name, initialization in (
        ("resnet50", "imagenet"),
        ("vit_b_16", "imagenet"),
        ("dinov2_vitb14", "dinov2"),
    ):
        model = build_model(model_name, initialization, 7).to(device).eval()
        with torch.inference_mode():
            output = model(image)
        assert output.shape == (1, 7)
        print(model_name, initialization, "ok", tuple(output.shape), flush=True)
        del model
        torch.cuda.empty_cache()
    print("PRETRAINED_SMOKE_TEST_OK", flush=True)


if __name__ == "__main__":
    main()

