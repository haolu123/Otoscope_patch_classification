import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.models import build_model, configure_dinov2_frozen_blocks, parameter_counts


def main() -> None:
    previous = None
    model = build_model("dinov2_vitb14", "dinov2", 7)
    for frozen_blocks in range(13):
        configure_dinov2_frozen_blocks(model, frozen_blocks)
        counts = parameter_counts(model)
        if previous is not None:
            assert counts["trainable_parameters"] < previous
        if frozen_blocks == 12:
            assert counts["trainable_parameters"] == sum(parameter.numel() for parameter in model.head.parameters())
        previous = counts["trainable_parameters"]
        print(frozen_blocks, counts["trainable_parameters"], counts["trainable_parameter_fraction"])
    print("DINOV2_FREEZE_SMOKE_TEST_OK")


if __name__ == "__main__":
    main()
