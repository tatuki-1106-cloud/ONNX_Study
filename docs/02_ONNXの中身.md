# 02. ONNX の中身（計算グラフ・演算子・opset）

> ゴール：`.onnx` ファイルを開いたとき、中に何が入っているかをイメージできるようになる。
> 対応する手を動かす教材：[../handson/01_first_onnx.py](../handson/01_first_onnx.py)

---

## 2-1. モデル ＝ 計算グラフ

ニューラルネットワークは、結局のところ
**「数値（テンソル）に対する計算の積み重ね」** です。

たとえば「入力 x に重み W を掛けて、b を足して、Relu を通す」という処理は：

```
x ──▶ [MatMul(W)] ──▶ [Add(b)] ──▶ [Relu] ──▶ 出力
```

この **計算の流れ図** を **計算グラフ (computational graph)** と呼びます。
ONNX ファイルの本体は、まさにこの **グラフの設計図 + 重みの数値** です。

```mermaid
flowchart LR
    X([input x]) --> M[MatMul]
    W[(重み W)] --> M
    M --> A[Add]
    B[(バイアス b)] --> A
    A --> R[Relu]
    R --> Y([output])
```

- 丸 `()` … テンソル（データ）。入力・出力・中間結果
- 角 `[]` … **演算子 (operator)**。実際の計算
- 円柱 … **重み (initializer)**。学習で得た定数

---

## 2-2. ONNX ファイルの構造（階層）

`.onnx` は内部的に次のような入れ子構造になっています（Protocol Buffers 形式）。

```
ModelProto                       ← ファイル全体
├─ ir_version                    ← ONNX 仕様のバージョン
├─ opset_import                  ← 使っている演算子の版（opset）
├─ producer_name                 ← 作ったツール名（例: pytorch）
└─ GraphProto (graph)            ← 計算グラフ本体
    ├─ input   [ValueInfo]       ← 入力テンソルの名前・型・形
    ├─ output  [ValueInfo]       ← 出力テンソルの名前・型・形
    ├─ initializer [Tensor]      ← 重み・バイアスの実データ
    └─ node    [NodeProto]       ← 演算子のリスト（グラフの辺）
        ├─ op_type = "MatMul"
        ├─ input  = ["x", "W"]
        ├─ output = ["h1"]
        └─ ...
```

ポイント：

- **node** が演算（Conv, MatMul, Relu …）の 1 ステップ
- 各 node は「入力テンソル名」と「出力テンソル名」で **名前によって繋がっている**
- **initializer** に学習済みの重みが数値として入っている

---

## 2-3. 演算子 (operator) と opset

### 演算子とは

ONNX は「使ってよい計算の種類」を **標準演算子 (standard operators)** として定義しています。
代表例：

| 演算子 | 役割 |
|---|---|
| `Conv` | 畳み込み（画像処理の主役） |
| `MatMul` / `Gemm` | 行列積（全結合層） |
| `Relu`, `Sigmoid`, `Tanh` | 活性化関数 |
| `Add`, `Mul` | 要素ごとの加算・乗算 |
| `MaxPool`, `AveragePool` | プーリング |
| `Softmax` | 確率化（分類の出力） |

> モデルは、これら**標準演算子の組み合わせ**で表現されます。
> 逆に言うと「標準演算子で表せない最新の特殊処理」はエクスポートで詰まることがあります（→ 03 で触れます）。

### opset（オペレーターセット）とは

演算子の仕様は時々更新されます。その**版番号**が **opset version** です。

- opset 11, 13, 17, 20 … と上がっていく
- 新しい opset ほど新しい演算・機能に対応
- **ランタイム側が対応している opset を確認することが重要**
  （例：Unity Sentis が opset 15 まで対応なら、opset 20 のモデルは動かないことがある）

> 実務での合言葉：**「エクスポート時の opset」と「ランタイムの対応 opset」を合わせる**。

---

## 2-4. 自分の目で確かめる（handson 01）

ここまでの話は、実際にファイルを作って覗くと一気に腑に落ちます。

```powershell
python handson/01_first_onnx.py
```

このスクリプトは：

1. ごく小さなモデル（`Linear → Relu → Linear`）を PyTorch で定義
2. `model.onnx` にエクスポート
3. `onnx` ライブラリで読み込んで、**入力・出力・演算子・opset を表示**

出力例（イメージ）：

```
=== モデル概要 ===
producer      : pytorch
opset version : 17
--- 入力 ---
  input : float32 [1, 4]
--- 出力 ---
  output : float32 [1, 2]
--- 演算子(node)の並び ---
  1: Gemm   (in: input, fc1.weight, fc1.bias -> /fc1/Gemm_output_0)
  2: Relu   (in: /fc1/Gemm_output_0 -> /relu/Relu_output_0)
  3: Gemm   (in: /relu/Relu_output_0, fc2.weight, fc2.bias -> output)
```

> 「2-2 の構造」と「実際の出力」を見比べてください。
> **node の並び = 計算の順番**、**input/output = データの入口と出口**、という対応が見えるはずです。

---

## 2-5. （任意）GUI で可視化する：Netron

`.onnx` をグラフとして**ビジュアルに**見たいときは [Netron](https://netron.app/) が便利です。

- ブラウザ版：https://netron.app/ にアクセスして `model.onnx` をドラッグ＆ドロップ
- ノードをクリックすると、その演算子の属性・入出力の形が見られる

> 文章で構造を追うより、Netron で一度見ると「グラフ」の感覚が掴めます。おすすめです。

---

## 理解度チェック

1. ONNX ファイルの「node」と「initializer」はそれぞれ何を表す？
2. opset version を意識しないといけないのはなぜ？
3. モデルが「標準演算子の組み合わせ」だと、どんな利点・制約がある？

> 準備ができたら [03_PyTorchからエクスポート.md](03_PyTorchからエクスポート.md) へ。
