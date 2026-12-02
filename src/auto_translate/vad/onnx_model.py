"""Optional official Silero ONNX streaming model; no torch dependency."""
from pathlib import Path

import numpy as np


class SileroOnnxModel:
    """16 kHz mono, 512 samples per call plus the previous 64 samples."""

    def __init__(self, model_path: str) -> None:
        path = Path(model_path).expanduser()
        if path.is_dir():
            path /= "silero_vad.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"Configured Silero ONNX model not found: {path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Direct Silero ONNX requires CPU onnxruntime; install the existing asr extra."
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if {item.name for item in self._session.get_inputs()} != {"input", "state", "sr"}:
            raise ValueError("Unsupported Silero ONNX input signature")
        if not {"output", "stateN"} <= {item.name for item in self._session.get_outputs()}:
            raise ValueError("Unsupported Silero ONNX output signature")
        self._sample_rate = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def process(self, chunk: np.ndarray) -> float:
        samples = np.asarray(chunk, dtype=np.float32)
        if samples.shape != (512,) or not np.isfinite(samples).all():
            raise ValueError("Silero ONNX requires 512 finite mono samples")
        audio = np.concatenate((self._context, samples.reshape(1, 512)), axis=1)
        probability, state = self._session.run(
            ["output", "stateN"],
            {"input": audio, "state": self._state, "sr": self._sample_rate},
        )
        value = float(np.asarray(probability).item())
        state = np.asarray(state, dtype=np.float32)
        if not 0 <= value <= 1 or state.shape != (2, 1, 128) or not np.isfinite(state).all():
            raise ValueError("Invalid Silero ONNX output")
        self._state = state
        self._context = audio[:, -64:].copy()
        return value
