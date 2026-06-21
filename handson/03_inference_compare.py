"""
handson 03: PyTorch と onnxruntime の結果を比較する
==================================================
やること:
  1. handson 01 と同じ TinyNet を作る（重みを固定して再現性を確保）
  2. PyTorch と onnxruntime の両方で同じ入力を推論
  3. 出力が「ほぼ一致」するか (np.allclose) を確認

これが ONNX 変換で最重要の検証ステップ（docs/04_onnxruntimeで推論.md 参照）。

実行:
  python handson/03_inference_compare.py
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
ONNX_PATH = MODELS_DIR / "compare_model.onnx"


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


def build_and_export() -> nn.Module:
    torch.manual_seed(0)  # 重みを再現可能に
    model = TinyNet()
    model.eval()

    dummy = torch.randn(1, 4)
    torch.onnx.export(
        model,
        dummy,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    return model


def main() -> None:
    model = build_and_export()

    # 共通の入力（float32 を厳守）
    x = np.random.randn(3, 4).astype(np.float32)  # バッチ3で試す

    # --- PyTorch 推論 ---
    with torch.no_grad():
        y_torch = model(torch.from_numpy(x)).numpy()

    # --- onnxruntime 推論 ---
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    y_ort = session.run(None, {input_name: x})[0]

    # --- 比較 ---
    max_abs_err = np.max(np.abs(y_torch - y_ort))
    close = np.allclose(y_torch, y_ort, atol=1e-5)

    np.set_printoptions(precision=4, suppress=True)
    print("入力 x:\n", x)
    print("\nPyTorch 出力:\n", y_torch)
    print("\nORT     出力:\n", y_ort)
    print(f"\n最大絶対誤差 : {max_abs_err:.2e}")
    print(f"一致 (allclose, atol=1e-5): {close}  {'✅' if close else '❌'}")

    if not close:
        print("\n⚠️ 一致しません。eval() 忘れ・dtype・前処理の違いを確認してください。")


if __name__ == "__main__":
    main()
