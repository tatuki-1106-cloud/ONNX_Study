"""
handson 01: はじめての ONNX
============================
やること:
  1. ごく小さなニューラルネット (Linear -> ReLU -> Linear) を PyTorch で定義
  2. ONNX (models/first_model.onnx) にエクスポート
  3. onnx ライブラリで読み込み、入力・出力・演算子・opset を表示

対応ドキュメント: docs/02_ONNXの中身.md, docs/03_PyTorchからエクスポート.md

実行:
  python handson/01_first_onnx.py
"""

from pathlib import Path

import torch
import torch.nn as nn
import onnx


# 出力先 (リポジトリ直下の models/) を用意
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
ONNX_PATH = MODELS_DIR / "first_model.onnx"


class TinyNet(nn.Module):
    """入力4次元 -> 隠れ8次元 -> 出力2次元 の最小モデル。"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def export_model() -> None:
    model = TinyNet()
    model.eval()  # ★ 推論モード（必須）

    # ダミー入力: 形 (batch=1, features=4)。中身の数値は何でもよい（形と型が重要）
    dummy_input = torch.randn(1, 4)

    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
    )
    print(f"エクスポート成功: {ONNX_PATH}")


def _elem_type_name(tensor_type) -> str:
    """ONNX の数値型 enum を読みやすい名前に変換。"""
    return onnx.TensorProto.DataType.Name(tensor_type.elem_type)


def _shape_list(tensor_type):
    dims = []
    for d in tensor_type.shape.dim:
        # 固定次元なら数値、可変次元なら名前 (例: "batch")
        dims.append(d.dim_param if d.dim_param else d.dim_value)
    return dims


def inspect_model() -> None:
    model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(model)  # 構造が正しいか検査（壊れていれば例外）

    graph = model.graph

    print("\n=== モデル概要 ===")
    print(f"producer      : {model.producer_name}")
    for op in model.opset_import:
        print(f"opset version : {op.version}")

    print("\n--- 入力 ---")
    for inp in graph.input:
        tt = inp.type.tensor_type
        print(f"  {inp.name} : {_elem_type_name(tt)} {_shape_list(tt)}")

    print("\n--- 出力 ---")
    for out in graph.output:
        tt = out.type.tensor_type
        print(f"  {out.name} : {_elem_type_name(tt)} {_shape_list(tt)}")

    print("\n--- 演算子(node)の並び ---")
    for i, node in enumerate(graph.node, start=1):
        print(f"  {i}: {node.op_type:8s} (in: {list(node.input)} -> {list(node.output)})")

    print("\n--- 重み(initializer) ---")
    for init in graph.initializer:
        print(f"  {init.name} : shape {list(init.dims)}")


if __name__ == "__main__":
    export_model()
    inspect_model()
    print("\nヒント: models/first_model.onnx を https://netron.app/ で開くと図で見られます。")
