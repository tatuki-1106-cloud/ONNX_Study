# 03. PyTorch から ONNX へエクスポート

> ゴール：PyTorch モデルを `.onnx` に書き出す手順と、つまずきポイントを理解する。
> 対応する手を動かす教材：[../handson/01_first_onnx.py](../handson/01_first_onnx.py) / [../handson/02_inspect_onnx.py](../handson/02_inspect_onnx.py)

---

## 3-1. PyTorch をほんの少しだけ

フレームワーク未経験とのことなので、最低限だけ説明します。
PyTorch のモデルは「`nn.Module` を継承したクラス」で書きます。

```python
import torch
import torch.nn as nn

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)   # 入力4次元 → 8次元の全結合層
        self.relu = nn.ReLU()        # 活性化関数
        self.fc2 = nn.Linear(8, 2)   # 8次元 → 2次元（2クラス分類など）

    def forward(self, x):            # 入力 x をどう計算するか
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
```

- `__init__` … 使う部品（層）を宣言
- `forward` … 入力をどう流すか（= 計算グラフの定義）

> ここで定義した `forward` の流れが、そのまま ONNX の計算グラフになります。

---

## 3-2. エクスポートの基本形

```python
model = TinyNet()
model.eval()                              # ★推論モードにする（重要）

dummy_input = torch.randn(1, 4)           # ダミー入力（形が正しければ中身は何でもよい）

torch.onnx.export(
    model,                                # 変換するモデル
    dummy_input,                          # 形を教えるためのサンプル入力
    "model.onnx",                         # 出力ファイル名
    input_names=["input"],                # 入力テンソルの名前
    output_names=["output"],              # 出力テンソルの名前
    opset_version=17,                     # opset の版
    dynamic_axes={                        # 可変にしたい次元（任意）
        "input":  {0: "batch"},
        "output": {0: "batch"},
    },
)
```

### なぜ「ダミー入力」が必要？

PyTorch のエクスポートは、基本的に
**「サンプル入力を 1 回流してみて、その計算の通り道を記録する（トレース）」** 方式です。
だから「どんな形のデータが来るか」を教えるためにダミー入力が要ります。

> 中身の数値は結果に影響しません。**形 (shape) と型 (dtype) だけが重要**です。

### `model.eval()` を忘れない

`Dropout` や `BatchNorm` は「学習時」と「推論時」で挙動が変わります。
`eval()` を呼ばないと**学習時の挙動のまま**エクスポートされ、結果がずれます。**必ず呼びましょう。**

---

## 3-3. dynamic_axes（可変長の入力に対応する）

`dummy_input` の形が `[1, 4]`（バッチ 1）でも、実運用では
「一度に 8 枚処理したい（バッチ 8）」ことがあります。

`dynamic_axes` で「この次元は可変」と宣言しておくと、
**固定 `[1,4]` ではなく `[batch,4]`** として書き出せます。

| 指定 | 入力の形 | 意味 |
|---|---|---|
| 指定なし | `[1, 4]` | バッチサイズ 1 に固定 |
| `{0: "batch"}` | `[batch, 4]` | バッチを可変に |

> 画像なら高さ・幅を可変にすることも。ただし**可変にしすぎるとランタイム側で最適化しづらく**なるため、必要な軸だけにします。

---

## 3-4. よくあるつまずき

| 症状 | 原因 | 対処 |
|---|---|---|
| `Unsupported operator` 等のエラー | 標準演算子に変換できない処理を使っている | opset を上げる / 実装を標準的な処理に書き換える |
| 推論結果が PyTorch とずれる | `eval()` 忘れ、ランダム性、前処理の不一致 | `eval()` 必須・前処理を完全に揃える |
| 形が合わないエラー | ダミー入力の形が実データと違う | 実データと同じ shape/dtype にする |
| ランタイムで読めない | opset がランタイム非対応 | ランタイム対応の opset でエクスポート |

> **鉄則：エクスポートしたら必ず「元モデルと出力が一致するか」を数値で確認する**（→ 04 で実践）。

---

## 3-5. 新しいエクスポータ（dynamo）について（補足）

PyTorch 2.x には新方式 `torch.onnx.export(..., dynamo=True)` もあります。
本教材ではまず**枯れていて情報量の多い従来方式（トレースベース）**で進めます。
慣れてきたら新方式も試すとよいでしょう（API は今後変わる可能性があります）。

---

## 3-6. 手を動かす

1. エクスポートして中身を見る：
   ```powershell
   python handson/01_first_onnx.py
   ```
2. もう少し詳しくグラフを検査する：
   ```powershell
   python handson/02_inspect_onnx.py
   ```
   - `onnx.checker` でモデルの妥当性チェック
   - 入出力・初期化子（重み）・各 node の詳細を表示

---

## 理解度チェック

1. エクスポートに「ダミー入力」が必要なのはなぜ？
2. `model.eval()` を呼ばないと何が問題？
3. `dynamic_axes` は何のために使う？

> 準備ができたら [04_onnxruntimeで推論.md](04_onnxruntimeで推論.md) へ。
