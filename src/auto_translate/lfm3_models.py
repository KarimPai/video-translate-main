"""Local model identity for LFM3 direct translation."""
from pathlib import Path

DECODER = "LFM3-Audio-2B-BF16.gguf"
PROJECTOR = "mmproj-LFM3-Audio-2B-BF16.gguf"
_QUANTS = {"BF16", "F16", "Q8_0", "Q4_0", "Q4_K_M"}


def validate_pair(model: Path, projector: Path) -> None:
    decoder_names = {f"LFM3-Audio-2B-{quant}.gguf".casefold() for quant in _QUANTS}
    projector_names = {f"mmproj-{name}" for name in decoder_names}
    for path, names in ((model, decoder_names), (projector, projector_names)):
        if path.name.casefold() not in names or not path.is_file():
            raise ValueError(f"Expected a local official LFM3 Audio 2B GGUF: {path}")
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"Invalid GGUF file: {path}")
