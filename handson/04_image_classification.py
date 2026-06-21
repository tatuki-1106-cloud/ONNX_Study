"""
handson 04: 実用モデル(ResNet18)で一連を体験する
=================================================
やること:
  1. torchvision の学習済み ResNet18（画像分類）を読み込む
  2. ONNX (models/resnet18.onnx) にエクスポート
  3. サンプル画像を前処理（指定が無ければランダム画像を生成）
  4. PyTorch と onnxruntime で推論し、Top-5 予測と誤差を比較

ポイント:
  「前処理を両者で完全に揃える」ことの大切さを体感する（docs/04 参照）。

実行:
  python handson/04_image_classification.py
  python handson/04_image_classification.py path/to/image.jpg   # 画像を指定する場合

注意:
  初回は学習済み重みのダウンロードが走ります（ネット接続が必要・数十MB）。
"""

import sys
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort
from torchvision.models import resnet18, ResNet18_Weights


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
ONNX_PATH = MODELS_DIR / "resnet18.onnx"

# ImageNet の正規化パラメータ（前処理で使用）
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model_and_labels():
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.eval()
    categories = weights.meta["categories"]  # 1000 クラスのラベル名
    return model, categories


def export_onnx(model) -> None:
    if ONNX_PATH.exists():
        print(f"既存のモデルを使用: {ONNX_PATH}")
        return
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"エクスポート成功: {ONNX_PATH}")


def preprocess(image_path: str | None) -> np.ndarray:
    """画像 -> 形 (1, 3, 224, 224) の float32 テンソルへ。

    PyTorch と onnxruntime で同じ配列を使うので、前処理は完全に共通になる。
    """
    if image_path:
        from PIL import Image

        img = Image.open(image_path).convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC, 0-1
    else:
        print("画像が指定されていないのでランダム画像で実行します。")
        arr = np.random.rand(224, 224, 3).astype(np.float32)

    arr = (arr - MEAN) / STD          # チャンネルごとに正規化 (HWC)
    arr = arr.transpose(2, 0, 1)      # HWC -> CHW
    arr = arr[np.newaxis, :]          # -> (1, 3, 224, 224)
    return np.ascontiguousarray(arr, dtype=np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def top5(logits: np.ndarray, categories) -> list[tuple[str, float]]:
    probs = softmax(logits)[0]
    idx = probs.argsort()[::-1][:5]
    return [(categories[i], float(probs[i])) for i in idx]


def main() -> None:
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    model, categories = load_model_and_labels()
    export_onnx(model)

    x = preprocess(image_path)

    # --- PyTorch 推論 ---
    with torch.no_grad():
        logits_torch = model(torch.from_numpy(x)).numpy()

    # --- onnxruntime 推論 ---
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    logits_ort = session.run(None, {"input": x})[0]

    # --- 比較 ---
    max_abs_err = np.max(np.abs(logits_torch - logits_ort))

    print("\n=== PyTorch Top-5 ===")
    for name, p in top5(logits_torch, categories):
        print(f"  {p*100:5.2f}%  {name}")

    print("\n=== onnxruntime Top-5 ===")
    for name, p in top5(logits_ort, categories):
        print(f"  {p*100:5.2f}%  {name}")

    print(f"\nlogits の最大絶対誤差 : {max_abs_err:.2e}")
    print(f"Top-1 一致 : {top5(logits_torch, categories)[0][0] == top5(logits_ort, categories)[0][0]}")


if __name__ == "__main__":
    main()
