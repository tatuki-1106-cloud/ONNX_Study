# 06. Unity / C# で ONNX を動かす

> ゴール：PyTorch → ONNX で作ったモデルを Unity で推論する流れを理解する。
> あなたの「Unity / C# で動かしたい」という目的の到達点です。

---

## 6-1. Unity で ONNX を動かす選択肢

| 方法 | 概要 | 状況 |
|---|---|---|
| **Unity Sentis** | Unity 公式の推論ライブラリ。`.onnx` を直接インポートして使える | **現在の推奨**（旧 Barracuda の後継） |
| Barracuda | Sentis の前身 | 非推奨（古いプロジェクトで見かける） |
| onnxruntime (C#) | `Microsoft.ML.OnnxRuntime` を使う | Unity 外の C# アプリや高度な用途で |

> Unity 内で完結させたいなら **Sentis** が第一候補です。本章は Sentis を前提に説明します。
> （Sentis は時期によって API が変わるため、**実装時は使用バージョンの公式ドキュメントを必ず確認**してください。）

---

## 6-2. 全体の流れ

```mermaid
flowchart LR
    A[PyTorch でモデル] --> B[model.onnx にエクスポート<br/>handson 01/04]
    B --> C[Unity プロジェクトに<br/>.onnx を入れる]
    C --> D[Sentis で読み込み<br/>Model / Worker 作成]
    D --> E[C# で前処理<br/>入力 Tensor 作成]
    E --> F[推論 Schedule/Execute]
    F --> G[出力 Tensor を読む<br/>後処理]
```

**重要**：04-6 で学んだ通り、**前処理・後処理は Unity(C#) 側で自分で再現**する必要があります。
Python で行った「リサイズ・正規化・argmax」を、C# でも同じ計算にするのが成功の鍵です。

---

## 6-3. セットアップ手順（Sentis）

1. **パッケージを入れる**
   - Unity の `Window > Package Manager` → `Add package by name` で `com.unity.sentis` を追加
   - （バージョンにより手順が異なる場合あり。公式の導入手順に従う）
2. **`.onnx` をインポート**
   - 作成した `model.onnx`（例：`handson/04` で作る `models/resnet18.onnx`）を
     Unity プロジェクトの `Assets/` 配下にドラッグ＆ドロップ
   - Sentis が `ModelAsset` として認識する
3. **opset の確認**
   - 使用中の Sentis が対応する opset 範囲に収まっているか確認
   - 詰まる場合は **エクスポート時の `opset_version` を下げて**再出力（03-2 参照）

---

## 6-4. 推論コードの骨格（イメージ）

> ⚠️ 下記は**概念を掴むための擬似的な骨格**です。クラス名・メソッド名は Sentis のバージョンで変わります。
> 実装時は必ず「導入した Sentis バージョンの公式サンプル」をベースにしてください。

```csharp
using UnityEngine;
using Unity.Sentis;

public class OnnxInference : MonoBehaviour
{
    public ModelAsset modelAsset;   // Inspector で .onnx をアサイン
    Model runtimeModel;
    Worker worker;                  // 推論エンジン（旧称 IWorker）

    void Start()
    {
        // 1. モデルを読み込む
        runtimeModel = ModelLoader.Load(modelAsset);

        // 2. 推論用の Worker を作る（実行先: GPUCompute / CPU など）
        worker = new Worker(runtimeModel, BackendType.GPUCompute);
    }

    void RunInference(float[] inputData, int[] shape)
    {
        // 3. 入力テンソルを作る（前処理済みの数値を渡す）
        using var input = new Tensor<float>(new TensorShape(shape), inputData);

        // 4. 推論実行
        worker.Schedule(input);

        // 5. 出力を取り出して CPU 側で読む
        using var output = worker.PeekOutput() as Tensor<float>;
        var result = output.DownloadToArray();

        // 6. 後処理（例：argmax で最大クラスを取る）
        int best = 0;
        for (int i = 1; i < result.Length; i++)
            if (result[i] > result[best]) best = i;

        Debug.Log($"予測クラス: {best}");
    }

    void OnDisable()
    {
        worker?.Dispose();          // 後始末（重要）
    }
}
```

押さえるポイント：

- **`ModelLoader.Load` → `Worker` 作成 → `Schedule`/実行 → 出力取得**、という流れは概ね共通
- **`BackendType`** で CPU / GPU(Compute Shader) を切り替えられる
- **`Dispose`** を忘れない（Tensor / Worker は GPU リソースを持つ）
- 入力の **shape と dtype** は ONNX 側の定義に厳密に合わせる

---

## 6-5. 前処理を「合わせる」具体例（画像分類）

Python（04）でやった前処理：

```python
# 例：224x224 にリサイズ → 0-1 → ImageNet 正規化
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
x = (pixel/255.0 - mean) / std         # チャンネルごと
# 形は [1, 3, 224, 224]（NCHW）
```

Unity(C#) 側でも**まったく同じ計算**を再現します：

- テクスチャを 224x224 にリサイズ
- ピクセルを 0–1 に変換し、同じ mean/std で正規化
- **チャンネル順 (RGB) と次元順 (NCHW)** を ONNX の期待に合わせる

> ここがズレると「モデルは正しいのに結果が変」になります。
> **Python と Unity で同じ画像を入れて、出力が一致するかを照合**するとデバッグが楽です。

---

## 6-6. つまずきやすい点（Unity 特有）

| 症状 | 原因 | 対処 |
|---|---|---|
| モデルがインポートできない / 演算未対応 | opset 不一致・未対応演算子 | opset を下げて再エクスポート / モデル構造を単純化 |
| 結果が Python と違う | 前処理の不一致（正規化・色順・NCHW/NHWC） | 前処理を 1 つずつ突き合わせる |
| 動作が重い・カクつく | 毎フレーム同期実行している | 非同期スケジュール・フレーム分割・入力解像度を下げる |
| メモリリーク | Tensor/Worker を Dispose していない | `using` か明示的 `Dispose` |

---

## 6-7. （参考）Unity を使わない C# 推論

ゲーム外の C# アプリなら **`Microsoft.ML.OnnxRuntime`**（NuGet）も使えます。

```csharp
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

using var session = new InferenceSession("model.onnx");
var input = new DenseTensor<float>(new[] { 1, 4 });   // 形を指定
// input[0,0] = ... のように値を詰める
var inputs = new List<NamedOnnxValue> {
    NamedOnnxValue.CreateFromTensor("input", input)
};
using var results = session.Run(inputs);
var output = results.First().AsEnumerable<float>().ToArray();
```

> Python の `onnxruntime`（04）とほぼ同じ概念（Session を作って Run）です。

---

## 6-8. まとめ：ここまでの到達点

```mermaid
flowchart LR
    subgraph 学習・変換 Python
      P[PyTorch] --> O[(model.onnx)]
      O --> V[onnxruntime で検証]
      O --> Q[量子化で軽量化]
    end
    subgraph 実行 Unity/C#
      O --> S[Sentis で推論]
      Q --> S
    end
```

- **作る・検証する・軽くする** は Python（リッチな環境）で
- **動かす** は Unity / C#（軽い実行環境）で
- 橋渡しが **ONNX**、注意点は **opset と前処理の一致**

---

## 理解度チェック

1. Unity で ONNX を動かす標準的な方法は？
2. Python と Unity で結果がズレる典型原因は？
3. opset がランタイム非対応のとき、どう対処する？

> お疲れさまでした。これで「概念 → 変換 → 推論 → 軽量化 → Unity」の一周が完了です。
> 次は自分の使いたいモデルで同じ流れをなぞってみましょう。
