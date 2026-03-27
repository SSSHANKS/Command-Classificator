import json
import numpy as np
import librosa
import onnxruntime as ort
from pathlib import Path


class CommandClassifier:
    def __init__(self, model_dir: str):
        model_dir = Path(model_dir)

        with open(model_dir / "config.json") as f:
            config = json.load(f)

        self.sample_rate = config["sample_rate"]
        self.n_mfcc = config["n_mfcc"]
        self.max_len = config["max_len"]
        self.trim_top_db = config.get("trim_top_db", 20)
        self.classes = config["classes"]
        self.feat_mean = np.array(config["feat_mean"]).reshape(-1, 1)  # (39, 1)
        self.feat_std = np.array(config["feat_std"]).reshape(-1, 1)    # (39, 1)

        self.session = ort.InferenceSession(str(model_dir / "model.onnx"))

    def preprocess(self, audio_path: str) -> np.ndarray:
        y, _ = librosa.load(audio_path, sr=self.sample_rate)
        y, _ = librosa.effects.trim(y, top_db=self.trim_top_db) # Trimowanie ciszy na brzegach
        
        peak = np.max(np.abs(y))
        if peak > 0:
            y = y / peak
        
        mfcc = librosa.feature.mfcc(y=y, sr=self.sample_rate, n_mfcc=self.n_mfcc)
        if mfcc.shape[1] < 9:
            mfcc = np.pad(mfcc, ((0, 0), (0, 9 - mfcc.shape[1])))
        
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        
        features = np.concatenate([mfcc, delta, delta2], axis=0)  # (39, T)

        if features.shape[1] < self.max_len:
            features = np.pad(features, ((0, 0), (0, self.max_len - features.shape[1])))
        else:
            features = features[:, :self.max_len]

        # Standaryzacja per-feature
        features = (features - self.feat_mean) / self.feat_std

        # (n_features, max_len) -> (1, max_len, n_features)
        return features.T[np.newaxis, :, :].astype(np.float32)

    def predict(self, audio_path: str) -> tuple[str, float]:
        """Klasyfikuje nagranie. Zwraca (label, confidence)."""
        mfcc = self.preprocess(audio_path)
        logits = self.session.run(None, {"mfcc_input": mfcc})[0][0]

        probs = self._softmax(logits)
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])

    def predict_top_k(self, audio_path: str, k: int = 3) -> list[tuple[str, float]]:
        """Zwraca top-k predykcji jako listę (label, confidence)."""
        mfcc = self.preprocess(audio_path)
        logits = self.session.run(None, {"mfcc_input": mfcc})[0][0]

        probs = self._softmax(logits)
        top_idx = np.argsort(probs)[::-1][:k]
        return [(self.classes[i], float(probs[i])) for i in top_idx]

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()


if __name__ == "__main__":
    import random

    data_dir = Path("FinalRawSamples")
    clf = CommandClassifier("command_classifier")

    test_files = list(data_dir.rglob("*.wav"))
    random.seed(42)
    samples = random.sample(test_files, 5)

    for wav in samples:
        true_label = wav.parent.name
        pred_label, conf = clf.predict(str(wav))
        top3 = clf.predict_top_k(str(wav), k=3)
        status = "OK" if pred_label == true_label else "MISS"
        print(f"[{status}] {wav.name:30s}  true={true_label:12s}  pred={pred_label:12s}  conf={conf:.3f}")
        if status == "MISS":
            print(f"       top3: {[(l, f'{c:.3f}') for l, c in top3]}")