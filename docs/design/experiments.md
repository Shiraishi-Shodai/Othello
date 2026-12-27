## **1. Experimentsの設計方針**

Experimentsの責務を次のように定義します。  
**実験条件は設定ファイルで管理し、Pythonスクリプトは共通化する**

**Experiments：実験条件を定義し、適切なRunnerを起動するコンポーネント**

具体的には次の処理を担当します。

1. 設定ファイルの読み込み
2. 設定内容に基づくAgent・Modelの生成
3. 使用するRunnerの選択と生成
4. 実験の開始

ただし、学習ループや評価処理そのものはRunnerに任せます。

## **2. ディレクトリ構成案**

```plaintext
project/
├── agents/
├── models/
├── environments/
├── runners/
│   ├── training_runner.py
│   ├── evaluation_runner.py
│   ├── match_runner.py
│   └── data_collection_runner.py
│
├── tracking/
│   ├── experiment_tracker.py
│   └── mlflow_tracker.py
│
├── experiments/
│   ├── run.py
│   └── configs/
│       ├── dqn_mlp.yaml
│       ├── dqn_cnn.yaml
│       └── dqn_transformer.yaml
│
├── datasets/
├── common/
└── tests/
```

例えば、次のコマンドで実験を実行するイメージです。

```bash
python experiments/run.py --config experiments/configs/dqn_mlp.yaml
```

設定ファイルを変更するだけで、異なる実験を実行できます。