"""
handson 02: ONNX モデルを詳しく検査する
======================================
やること:
  - models/first_model.onnx を読み込み、より詳しく中身を覗く
  - onnx.checker による妥当性チェック
  - 各 node の属性 (attribute) や、人間に読みやすいグラフ表現を表示

前提:
  先に handson/01_first_onnx.py を実行して models/first_model.onnx を作っておく。

対応ドキュメント: docs/02_ONNXの中身.md, docs/03_PyTorchからエクスポート.md

実行:
  python handson/02_inspect_onnx.py
"""

from pathlib import Path

import onnx
from onnx import numpy_helper


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ONNX_PATH = MODELS_DIR / "first_model.onnx"


def main() -> None:
    if not ONNX_PATH.exists():
        raise SystemExit(
            f"{ONNX_PATH} がありません。先に `python handson/01_first_onnx.py` を実行してください。"
        )

    model = onnx.load(str(ONNX_PATH))

    # 1. 妥当性チェック（壊れていれば例外を投げる）
    onnx.checker.check_model(model)
    print("✅ onnx.checker: モデルは妥当です\n")

    # 2. 人間が読めるグラフ表現（printable graph）
    print("=== printable graph ===")
    print(onnx.helper.printable_graph(model.graph))

    # 3. 各 node の属性を表示
    print("\n=== node の詳細 ===")
    for i, node in enumerate(model.graph.node, start=1):
        print(f"[{i}] op_type={node.op_type}")
        print(f"     input : {list(node.input)}")
        print(f"     output: {list(node.output)}")
        for attr in node.attribute:
            print(f"     attr  : {attr.name}")

    # 4. 重みの実データ（最初の数値だけ）を覗く
    print("\n=== 重みの中身（先頭の値だけ）===")
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        flat = arr.flatten()
        preview = ", ".join(f"{v:.3f}" for v in flat[:5])
        print(f"  {init.name:14s} shape={arr.shape} dtype={arr.dtype} 先頭: [{preview} ...]")


if __name__ == "__main__":
    main()
