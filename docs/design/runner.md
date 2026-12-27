## **1. Runnerの設計方針**

以下の4種類を定義します。

| Runner                 | 主な責務                   |
| ---------------------- | ---------------------- |
| `TrainingRunner`       | Agentの学習処理を実行する        |
| `EvaluationRunner`     | 学習済みAgentの性能を評価する      |
| `MatchRunner`          | Agent同士、または人間との対局を実行する |
| `DataCollectionRunner` | 学習・評価に使用するデータを収集する     |

### **各Runnerの責務**

**TrainingRunner**

- 学習エピソード数の管理
- Environmentの初期化
- AgentとEnvironmentの連携
- 学習指標の収集
- 学習結果の記録

**EvaluationRunner**

- 評価用データや対戦環境の準備
- Agentの評価実行
- 勝率、平均報酬などの評価指標の算出
- 評価結果の記録

**MatchRunner**

- 対局の進行管理
- 先攻・後攻の管理
- 対局結果の集計
- 人間との対局に必要な入出力制御

**DataCollectionRunner**

- データ収集用Environmentの管理
- Agentによる行動選択
- 状態・行動・報酬などの収集
- データセットの保存

## **2. ディレクトリ構成への反映**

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
├── datasets/
├── experiments/
├── common/
└── tests/
```
