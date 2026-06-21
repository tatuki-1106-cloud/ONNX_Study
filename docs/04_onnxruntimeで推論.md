# 04. onnxruntime で推論する

> ゴール：`.onnx` を読み込んで推論し、「元の PyTorch と同じ結果になるか」を確認できるようになる。
> 対応する手を動かす教材：[../handson/03_inference_compare.py](../handson/03_inference_compare.py) / [../handson/04_image_classification.py](../handson/04_image_classification.py)

---

## 4-1. onnxruntime とは

**onnxruntime (ORT)** は、Microsoft 製の **ONNX を実行するランタイム**です。

- 入力 `.onnx` を読み込み、**最適化して高速に推論**する
- CPU / GPU / 各種アクセラレータに対応（**Execution Provider** という仕組み）
- Python / C++ / C# / JavaScript など多言語から呼べる

> 「ONNX = 設計図」「onnxruntime = その設計図を実際に動かすエンジン」という関係でしたね（01 参照）。

---

## 4-2. 最小コード

```python
import numpy as np
import onnxruntime as ort

# 1. セッションを作る（モデルを読み込む）
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])

# 2. 入力の名前と形を確認
for i in session.get_inputs():
    print(i.name, i.shape, i.type)

# 3. 入力データを用意（numpy 配列。型と形をモデルに合わせる）
x = np.random.randn(1, 4).astype(np.float32)

# 4. 推論を実行
outputs = session.run(
    None,                 # None = すべての出力を取得
    {"input": x},         # {入力名: データ} の辞書
)
print(outputs[0])         # 出力（リストで返る）
```

ポイント：

- **入力は `numpy` 配列**。`dtype` を `float32` などモデルに合わせる（よくあるミス：`float64` のまま渡す）
- `session.run` の第 2 引数は **`{入力名: データ}`** の辞書
- 戻り値は **出力のリスト**（出力が 1 つでも `outputs[0]` で取り出す）

---

## 4-3. Execution Provider（実行先の切り替え）

onnxruntime は「どのハードで計算するか」を **Execution Provider (EP)** で選べます。

```python
# CPU
ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])

# NVIDIA GPU（onnxruntime-gpu と CUDA 環境が必要）
ort.InferenceSession("model.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

- リストは**優先順位**。使える EP が上から選ばれ、ダメなら次へフォールバック
- 本教材は **CPU** で進めます（追加環境不要）

---

## 4-4. 一番大事な検証：「元モデルと一致するか」

ONNX 変換で最も重要なのは、
**「変換後も PyTorch と同じ結果が出るか」を数値で確かめる**ことです。

考え方：

1. 同じ入力 `x` を用意
2. PyTorch で推論 → `y_torch`
3. onnxruntime で推論 → `y_ort`
4. `np.allclose(y_torch, y_ort, atol=1e-5)` で**ほぼ一致**を確認

> 浮動小数の都合で**完全一致はしません**。`atol`（許容誤差）で「実質同じ」を判定します。
> 大きくずれる場合は、`eval()` 忘れ・前処理の違い・dtype の違いを疑います（03-4 参照）。

これを実際に行うのが [../handson/03_inference_compare.py](../handson/03_inference_compare.py) です。

```powershell
python handson/03_inference_compare.py
```

出力例：

```
PyTorch 出力 : [[ 0.123 -0.456]]
ORT     出力 : [[ 0.123 -0.456]]
最大絶対誤差 : 5.96e-08
一致(allclose, atol=1e-5): True  ✅
```

---

## 4-5. 実用モデルで一連を体験（画像分類）

小さいモデルだけでは実感が湧きにくいので、
**学習済みの ResNet18（画像分類モデル）** で同じ流れを体験します。

[../handson/04_image_classification.py](../handson/04_image_classification.py) がやること：

1. `torchvision` の学習済み ResNet18 を読み込む
2. ONNX にエクスポート（`models/resnet18.onnx`）
3. サンプル画像（自動生成 or 指定）を前処理
4. PyTorch と onnxruntime の両方で推論し、**Top-5 予測と誤差を比較**

```powershell
python handson/04_image_classification.py
```

> ここで「**前処理（リサイズ・正規化）を両者で完全に揃える**」ことの重要性を体感できます。
> 前処理がズレると、モデルが同じでも結果は変わります。ONNX 化で詰まる原因の多くは**モデルでなく前処理**です。

---

## 4-6. 前処理・後処理は ONNX の「外」

覚えておくべき重要な概念：

```
[画像] → (前処理) → [テンソル] → ★ONNXモデル★ → [テンソル] → (後処理) → [ラベル]
          ↑ここは自分のコード               ↑ここは自分のコード
```

- ONNX が担当するのは**真ん中（モデル本体）だけ**
- **前処理（正規化など）・後処理（argmax など）は、動かす環境ごとに自分で書く**
- だから Unity に持っていくときも、**前処理を C# 側で同じように再現**する必要があります（→ 06）

---

## 理解度チェック

1. `session.run` に渡す入力の形式は？ よくある型のミスは？
2. 変換後に必ずやるべき検証は何か？ なぜ完全一致しないのか？
3. ONNX モデルが担当する範囲はどこまで？ 前処理・後処理は誰の責任？

> 準備ができたら [05_最適化と量子化.md](05_最適化と量子化.md) へ。
