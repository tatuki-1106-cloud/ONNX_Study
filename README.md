# ONNX 学習ガイド

「機械学習の概念は分かるが、PyTorch などのフレームワークはこれから」という人向けに、
**ONNX を概念から理解し、実際に手を動かし、最終的に Unity / C# で動かす**ところまでを
段階的に学べる教材です。

---

## この教材で身につくこと

- ONNX が「何のための技術なのか」を一言で説明できる
- ONNX ファイルの中身（計算グラフ・演算子・opset）をイメージできる
- PyTorch で作ったモデルを ONNX に書き出せる
- `onnxruntime` で ONNX モデルを推論できる
- モデルを軽く・速くする（最適化・量子化）方法の概要が分かる
- Unity (Sentis) / C# で ONNX を動かす流れが分かる

---

## 学習ロードマップ

| ステップ | 内容 | 資料 | 手を動かす |
|---|---|---|---|
| 0 | 環境構築 | この README の下部 | — |
| 1 | ONNX とは何か（なぜ必要か） | [docs/01_ONNXとは.md](docs/01_ONNXとは.md) | — |
| 2 | ONNX の中身（グラフ・演算子・opset） | [docs/02_ONNXの中身.md](docs/02_ONNXの中身.md) | [handson/01_first_onnx.py](handson/01_first_onnx.py) |
| 3 | PyTorch からエクスポート | [docs/03_PyTorchからエクスポート.md](docs/03_PyTorchからエクスポート.md) | [handson/02_inspect_onnx.py](handson/02_inspect_onnx.py) |
| 4 | onnxruntime で推論 | [docs/04_onnxruntimeで推論.md](docs/04_onnxruntimeで推論.md) | [handson/03_inference_compare.py](handson/03_inference_compare.py) |
| 5 | 実用モデル（画像分類）で一連を体験 | docs 04 の続き | [handson/04_image_classification.py](handson/04_image_classification.py) |
| 6 | 最適化・量子化で軽くする | [docs/05_最適化と量子化.md](docs/05_最適化と量子化.md) | [handson/05_quantization.py](handson/05_quantization.py) |
| 7 | Unity / C# で動かす | [docs/06_Unityで動かす.md](docs/06_Unityで動かす.md) | （資料中の手順） |

> 進め方の目安：各ステップで **「docs を読む → handson を動かす → docs に戻って答え合わせ」** のサイクルを回すと理解が定着します。

---

## 環境構築（Python）

Python 3.9〜3.12 を想定しています。仮想環境の利用を推奨します。

### Windows (PowerShell)

```powershell
# 1. このフォルダへ移動
cd c:\Project\ONNX_Study

# 2. 仮想環境を作成して有効化
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. 必要なライブラリをインストール
pip install -r requirements.txt
```

> もし `Activate.ps1` の実行がポリシーで止まる場合は、次を一度だけ実行してください:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

### 動作確認

```powershell
python handson/01_first_onnx.py
```

`first_model.onnx` が生成され、「エクスポート成功」と表示されれば準備完了です。

---

## フォルダ構成

```
ONNX_Study/
├─ README.md            … このファイル（学習の入口）
├─ requirements.txt     … Python 依存ライブラリ
├─ docs/                … 読み物（概念・解説）
│   ├─ 01_ONNXとは.md
│   ├─ 02_ONNXの中身.md
│   ├─ 03_PyTorchからエクスポート.md
│   ├─ 04_onnxruntimeで推論.md
│   ├─ 05_最適化と量子化.md
│   └─ 06_Unityで動かす.md
├─ handson/             … 実際に動かす Python スクリプト
│   ├─ 01_first_onnx.py
│   ├─ 02_inspect_onnx.py
│   ├─ 03_inference_compare.py
│   ├─ 04_image_classification.py
│   └─ 05_quantization.py
└─ models/              … 生成された .onnx を置く場所（自動生成）
```

---

## 用語ミニ辞典（先に眺めておくと楽）

| 用語 | ざっくり意味 |
|---|---|
| **モデル** | 入力から出力を計算する「学習済みの関数」 |
| **推論 (inference)** | 学習済みモデルに入力を与えて結果を得ること |
| **フレームワーク** | PyTorch / TensorFlow など、モデルを作る道具 |
| **ONNX** | フレームワークをまたいでモデルを共有する「共通フォーマット」 |
| **計算グラフ** | 演算（足し算・行列積など）のつながりを表した設計図 |
| **演算子 (operator/op)** | グラフの一つ一つの計算（Conv, MatMul, Relu …） |
| **opset** | ONNX 演算子のバージョン（仕様の版） |
| **ランタイム** | ONNX を実際に計算するエンジン（onnxruntime, Sentis …） |
| **量子化** | 数値を float32 → int8 などに圧縮して軽くする手法 |

準備ができたら [docs/01_ONNXとは.md](docs/01_ONNXとは.md) から始めましょう。
