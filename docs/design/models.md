## Model設計方針

Modelは、機械学習アルゴリズムやAgentから独立したコンポーネントとして設計する。

### 設計原則

1. **アルゴリズムからの独立**
   - Modelは特定の学習アルゴリズムに依存しない。
   - 入力に対する計算結果を出力する責務を持つ。

2. **再利用性**
   - 複数のAgentから同じModelを利用できるようにする。
   - MLP、CNN、LSTM、Transformerなど、異なるアーキテクチャを交換可能にする。

3. **実装方式の独立**
   - 当面はPyTorchの`nn.Module`を利用する。
   - 将来的には順伝播、逆伝播、自動微分、Optimizerなどを独自実装する。
   - 特定のフレームワークに依存しないモデル実装を目指す。

4. **学習機構との分離**
   - ニューラルネットワークの構造と学習機構を別々の関心事として扱う。
   - モデルのアーキテクチャと学習方式を独立して比較・検証できる構造を目指す。

````markdown
project/
├── agents/
│   ├── agent.py
│   ├── dqn_agent.py
│   ├── sarsa_agent.py
│   └── monte_carlo_agent.py
│
├── models/
│   ├── base.py
│   ├── mlp/
│   ├── cnn/
│   ├── lstm/
│   └── transformer/
│
├── environments/
├── runners/
├── datasets/
├── experiments/
├── common/
└── tests/
````