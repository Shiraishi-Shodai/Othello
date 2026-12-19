
```mermaid
flowchart TB
    EXP["Experiments"]
    RUN["Training / Evaluation Runner"]
    AGENT["Agents"]
    MODEL["Models"]
    ENV["Environments"]
    DATA["Datasets"]
    COMMON["Common / Utilities"]

    EXP --> RUN
    RUN --> AGENT
    RUN --> ENV
    AGENT --> MODEL
    AGENT --> COMMON
    ENV --> COMMON
    RUN --> DATA
```

#### 各ディレクトリの説明
- Environment：オセロのルールと状態遷移だけを担当する。
- Agent：行動選択と学習アルゴリズムを担当する。
- Model：ニューラルネットワークの構造を担当する。
- Runner：学習ループや対戦ループを担当する。
- Dataset：データの生成・保存・読み込みを担当する。
- Evaluation：モデルの性能評価を担当する。

#### 推奨するリファクタリング順序
1. Agentのインターフェースを統一する
2. 共通処理を適切なモジュールに分割する
3. ModelとAgentの責務を分離する
4. Training Runnerを導入する
5. EvaluationとMatchupの処理を整理する
6. データ管理と設定管理を整理する
7. 回帰テストを整備する