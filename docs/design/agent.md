# Agent 設計書

## 1. 概要

Agentは、オセロAIにおける行動選択と学習を担当するコンポーネントである。

DQN、SARSA、Monte Carloなど、異なる機械学習アルゴリズムを共通の実行基盤で扱えるように設計する。

本プロジェクトでは、強いオセロAIの開発だけでなく、さまざまな機械学習アルゴリズムの仕組みを理解し、比較・検証できることを重視する。

そのため、アルゴリズムごとの違いをAgent内部に閉じ込め、Runnerなどの上位コンポーネントからは共通のインターフェースで操作できる構造を目指す。

## 2. 設計方針

### 2.1 Environmentからの独立

AgentはEnvironmentに直接依存しない。

- 状態や合法手はRunnerから受け取る。
- AgentはEnvironmentの状態取得や状態遷移を実行しない。
- 行動選択に必要な情報は、Runnerから引数として受け取る。

これにより、Agentを異なるEnvironmentでも再利用しやすくする。

### 2.2 Modelからの独立

AgentはModelの利用を必須としない。

- DQNなどのニューラルネットワークを使用するAgentはModelを利用する。
- Monte CarloやSARSAなど、Modelを必要としないAgentはModelを持たなくてもよい。
- Modelは特定の学習アルゴリズムに依存しない。
- Modelの構造と学習アルゴリズムを分離する。

### 2.3 アルゴリズムごとの違いをAgent内部に閉じ込める

Runnerから見たAgentの操作方法は共通化する。

一方、経験の管理方法や学習方法など、アルゴリズム固有の処理は各Agentが担当する。

例えば、以下のような違いをAgent内部で吸収する。

| 項目 | DQN | SARSA | Monte Carlo |
|---|---|---|---|
| 経験の管理 | Replay Buffer | 必要に応じて管理 | エピソード単位 |
| 学習方法 | ミニバッチ学習 | TD学習 | リターンによる更新 |
| 学習タイミング | Agent内部で判断 | Agent内部で判断 | エピソード終了後 |
| Model | 使用 | 必須ではない | 必須ではない |

## 3. 責務

Agentは以下の責務を持つ。

1. 状態と合法手に基づく行動選択
2. 経験データの受け取りと管理
3. 学習処理
4. 学習・評価モードの管理
5. 自身が管理する学習状態の保存・読み込み

Modelの構造や計算処理、Environmentの状態遷移、実験の実行制御、実験結果の記録は担当しない。

## 4. インターフェース設計

各Agentは、以下の共通インターフェースを提供する。

| メソッド | 責務 |
|---|---|
| `get_action(state, legal_actions)` | 状態と合法手から行動を選択する |
| `observe(experience)` | 経験データを受け取り、内部で管理する |
| `learn()` | 内部の経験データなどを利用して学習する |
| `end_episode()` | エピソード終了を通知する |
| `train()` | 学習モードに切り替える |
| `eval()` | 評価モードに切り替える |
| `save(path)` | Agent固有の状態を保存する |
| `load(path)` | Agent固有の状態を読み込む |

### 4.1 get_action()

```python
action = agent.get_action(state, legal_actions)
```

- Runnerから状態と合法手を受け取る。
- Agentのアルゴリズムに応じて行動を選択する。
- Environmentにはアクセスしない。

### 4.2 observe()

```python
agent.observe(experience)
```

- 経験データを受け取る。
- 経験データの保存・管理方法はAgent内部に閉じ込める。
- DQNではReplay Bufferへの追加、Monte Carloではエピソード単位の経験蓄積などを行う。

### 4.3 learn()

```python
metrics = agent.learn()
```

- Agent内部の経験データなどを利用して学習する。
- 学習可能かどうかはAgent内部で判断する。
- 学習条件を満たさない場合は、学習を実行せず終了する。
- 学習結果のMetricsを戻り値として返す。

学習タイミングや更新方法はアルゴリズムによって異なるが、Runnerはその違いを意識しない。

### 4.4 end_episode()

```python
agent.end_episode()
```

- エピソードの終了をAgentに通知する。
- Monte Carloなど、エピソード終了時に必要な処理を実行するために使用する。

具体的な処理内容は各Agentに委ねる。

### 4.5 train() / eval()

Agent内部で学習モードと評価モードを管理する。

**train()**

- 学習用の行動選択を行う。
- 経験データの蓄積を許可する。
- 学習処理を許可する。

**eval()**

- 評価用の行動選択を行う。
- 原則として経験データを蓄積しない。
- 原則としてパラメータを更新しない。

なお、AgentのモードとModelのモードは異なる責務として扱う。

AgentがModelを利用する場合、必要に応じてModelのモードも切り替える。

## 5. Experience

各Agentが共通して受け取る経験データとして、Experienceを定義する。

### 5.1 データ構造

```python
@dataclass
class Experience:
    state: State
    action: Action
    reward: float
    next_state: State
    done: bool
    next_action: Action | None = None
```

### 5.2 フィールド

| フィールド | 必須 | 説明 |
|---|---|---|
| `state` | ○ | 行動前の状態 |
| `action` | ○ | 選択した行動 |
| `reward` | ○ | 得られた報酬 |
| `next_state` | ○ | 行動後の状態 |
| `done` | ○ | エピソード終了を示すフラグ |
| `next_action` | × | 次の状態で選択した行動 |

### 5.3 設計方針

- 全Agentで共通する情報を必須フィールドとする。
- 特定のアルゴリズムでのみ必要な情報はOptionalフィールドとする。
- Optionalフィールドを無制限に増やさず、共通化のメリットと複雑さのバランスを考慮する。

`next_action` はSARSAなどで利用する。DQNなどでは不要となる。

## 6. 学習処理

学習処理はAgent内部に閉じ込める。

Runnerは共通の手順で `observe()` と `learn()` を呼び出す。

```python
agent.observe(experience)
metrics = agent.learn()
```

### 6.1 学習タイミング

学習可能かどうかの判断はAgentが担当する。

例えば、DQNではReplay Bufferに十分な経験が蓄積されているかを確認する。

学習条件を満たさない場合、`learn()` は学習を実行せず終了する。

Runner側に `can_learn()` などの判定処理は設けない。

### 6.2 アルゴリズムごとの学習処理

| Agent | 学習処理 |
|---|---|
| DQN | Replay Bufferからミニバッチを取得して学習 |
| SARSA | 経験を利用してTD更新 |
| Monte Carlo | エピソード終了後にリターンを計算して更新 |
| RandomAgent | 学習処理なし |

## 7. Metrics

Agentは学習処理の結果を `learn()` の戻り値として返す。

```python
metrics = agent.learn()
```

例えば、DQNでは以下のMetricsが考えられる。

- Loss
- Average Q Value
- Average Max Q Value
- Epsilon

Metricsの具体的な種類はアルゴリズムごとに異なる。

Runnerは戻り値を受け取り、実験記録を担当するコンポーネントに渡す。

AgentはMLflowなどの実験管理ツールに直接依存しない。

## 8. Config

### 8.1 基本方針

学習率や割引率などのハイパーパラメータは、Agentとは独立したConfigで管理する。

- 実験条件はExperimentsごとのYAMLで定義する。
- YAMLからConfigを生成する。
- Agentの初期化時にConfigを渡す。
- AgentはYAMLの読み込み処理を担当しない。

### 8.2 Configの定義単位

アルゴリズムごとに専用のConfigを定義する。

例：

- `DQNConfig`
- `SARSAConfig`
- `MonteCarloConfig`

不要なOptionalフィールドを増やさず、各アルゴリズムに必要な設定だけを保持する。

### 8.3 ディレクトリ構成

```text
configs/
├── __init__.py
├── dqn_config.py
├── sarsa_config.py
└── monte_carlo_config.py
```

### 8.4 Configと学習状態の区別

Configは実験開始時に与える設定であり、学習中に変化する状態とは区別する。

例えば、DQNの場合は以下のように扱う。

| 情報 | 管理場所 |
|---|---|
| 初期探索率 | DQNConfig |
| 学習率 | DQNConfig |
| 割引率 | DQNConfig |
| バッチサイズ | DQNConfig |
| 現在の探索率 | Agent |
| 学習ステップ数 | Agent |
| Replay Bufferの内容 | Agent |

## 9. 保存・読み込み

ModelとAgentの保存・読み込みは分離する。

### 9.1 Model

Model自身が保存・読み込みを担当する。

保存対象：

- 学習パラメータ
- モデル構造を再現するための設定情報
- 必要に応じてMetadata

### 9.2 Agent

Agent自身が保存・読み込みを担当する。

保存対象はアルゴリズムによって異なる。

例：DQN

- Optimizerの内部状態
- Replay Buffer
- 探索率
- 学習ステップ数
- その他、学習再開に必要な状態

例：SARSA

- Q-tableなどの価値情報
- 探索率
- 学習ステップ数
- その他、学習再開に必要な状態

### 9.3 保存責務のルール

AgentがModelを内部に保持している場合でも、Agentの `save()` / `load()` はModelの保存・読み込みを担当しない。

```python
model.save("checkpoint/model")
agent.save("checkpoint/agent")
```

これにより、Modelの独立性と再利用性を維持する。

## 10. 依存関係

Agentは以下のコンポーネントを必要に応じて利用する。

- Config：学習条件の受け取り
- Model：ニューラルネットワークを使用する場合
- Experience：経験データの受け取り
- Metrics：学習結果の返却

Agentは以下のコンポーネントに直接依存しない。

- Environment
- Runner
- MLflowなどの実験管理ツール
- YAMLの読み込み機構

## 11. 今後の検討事項

以下は現時点で未確定の事項であり、実装時に詳細を決定する。

- `State` と `Action` の型定義
- 終局時の `next_state` の表現
- `next_action` を必要とするAgentの判定方法
- 次の行動を選択するタイミングとRunnerの責務
- Monte Carloにおける `end_episode()` と `learn()` の呼び出し順序
- 学習が実行されなかった場合のMetricsの戻り値
- Metricsの共通データ構造
- Configのバリデーション方法
- 保存形式とチェックポイントの詳細構造

