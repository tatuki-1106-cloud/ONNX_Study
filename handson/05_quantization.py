"""
handson 05: 量子化でモデルを軽くする
===================================
やること:
  1. handson 04 で作った models/resnet18.onnx を「動的量子化」して int8 版を作る
  2. ファイルサイズを比較する（float32 vs int8）
  3. 同じ入力で出力を比較し、精度劣化の度合いを確認する

前提:
  先に handson/04_image_classification.py を実行して models/resnet18.onnx を作っておく。

対応ドキュメント: docs/05_最適化と量子化.md

実行:
  python handson/05_quantization.py
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FP32_PATH = MODELS_DIR / "resnet18.onnx"
INT8_PATH = MODELS_DIR / "resnet18_int8.onnx"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def make_input() -> np.ndarray:
    arr = np.random.rand(224, 224, 3).astype(np.float32)
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)[np.newaxis, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


def run(model_path: Path, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return session.run(None, {name: x})[0]


def main() -> None:
    if not FP32_PATH.exists():
        raise SystemExit(
            f"{FP32_PATH} がありません。先に `python handson/04_image_classification.py` を実行してください。"
        )

    # 1. 動的量子化（重みを int8 に。キャリブレーションデータ不要）
    quantize_dynamic(
        model_input=str(FP32_PATH),
        model_output=str(INT8_PATH),
        weight_type=QuantType.QInt8,
    )
    print(f"量子化モデルを生成: {INT8_PATH}\n")

    # 2. サイズ比較
    fp32_mb, int8_mb = mb(FP32_PATH), mb(INT8_PATH)
    print(f"float32 サイズ : {fp32_mb:6.2f} MB")
    print(f"int8    サイズ : {int8_mb:6.2f} MB  (約 {int8_mb / fp32_mb * 100:.0f}%)")

    # 3. 出力比較
    x = make_input()
    y_fp32 = run(FP32_PATH, x)
    y_int8 = run(INT8_PATH, x)

    max_abs_err = np.max(np.abs(y_fp32 - y_int8))
    top1_fp32 = int(np.argmax(y_fp32))
    top1_int8 = int(np.argmax(y_int8))

    print(f"\n出力の最大絶対誤差 : {max_abs_err:.4f}")
    print(f"Top-1 ラベル一致   : {top1_fp32 == top1_int8} (fp32={top1_fp32}, int8={top1_int8})")
    print("\nヒント: サイズ(得たもの) と 誤差(失ったもの) のトレードオフを観察しましょう。")


if __name__ == "__main__":
    main()
