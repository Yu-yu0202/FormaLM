# FormaLM

FormaLM（Formal + Language Model）は、固定サイズの潜在空間で推論する言語モデルの研究プロジェクトです。Rust・Burn を使い、CPU（Flex）と CUDA で同じモデルを実行します。現在は Phase 2 — Generalizable Reasoning で、合成タスクを使って構造化された入力と推論機構を検証しています。

## 現在のアーキテクチャ

Token Encoder は、フラットなトークン列や、順序付き区間・順不同のペア集合を含むレイアウトを特徴量に変換します。Unified IR の経路では Structural Encoder が Graph Message Passing を行い、可変長グラフをバッチ化します。どちらの経路も Input Encoder のクロスアテンションを通して、固定数の Latent Workspace スロットに入力を取り込みます。

Baseline は最初の一度だけ入力を参照し、Recurrent は各推論反復の前に再参照します。反復数 `K=0` でも最初の入力参照は行います。IR 経路では、初回と再参照の両方でパディングマスクを使います。Output Decoder は単一トークンの logits を返します。Weight Tying を有効にすると、出力射影に Token Encoder 所有の埋め込み重みを使います。

## モジュール構成

| パス | 責務 |
|---|---|
| `src/attention/`, `src/ffn.rs` | Attention と SwiGLU。各コンポーネントで Burn の RMSNorm を使用 |
| `src/encoder/token.rs`, `src/encoder/input.rs` | トークンの特徴化と Workspace から入力を読むクロスアテンション |
| `src/model.rs`, `src/workspace.rs`, `src/reasoning.rs`, `src/decoder.rs` | モデル構築、推論経路、Workspace、Reasoning Core、出力 |
| `src/ir/` | Burn に依存しない Unified IR、型付き ID、グラフ構築と妥当性検証 |
| `src/structural_encoder/` | IR のモデル向けバッチ化、Graph Message Passing、パディング |
| `src/dataset/` | 合成タスク、トークンバッチ、トークン構文から IR への変換 |
| `src/evaluation.rs`, `src/training.rs` | トークンバッチの評価と学習。従来の `training` の評価 API も利用可能 |
| `examples/`, `examples/common/` | 実験コマンドと共通の CLI・Checkpoint 復元処理 |

モデルの寸法は `FormaLMConfig`、パラメータ構成は `ModelOptions`、トークン経路の推論方式は `ForwardMode` で設定します。既存の `FormaLM::new` と `with_*` も利用できます。

```rust
use burn::tensor::Device;
use formalm::model::{FormaLMConfig, ModelOptions, TokenInput};

let device = Device::flex();
let config = FormaLMConfig::default();
let model = config.init(
    ModelOptions {
        token_input: TokenInput::Layout,
        tied_output: true,
        structural_encoder: false,
    },
    &device,
);
```

IR 推論では `structural_encoder: true` で構築し、`IrBuilder::finish` または `dataset::ir_adapter::tokens_to_ir` で得たグラフを `IrBatch::from_graphs` に渡します。`model.forward_ir(&batch, structural_rounds, iterations)` の二つの回数は、それぞれ Graph Message Passing と Reasoning Core の反復回数です。

## 学習・評価

Nix/direnv を使う場合は、リポジトリの開発シェルで実行します。CUDA のテストには NVIDIA GPU と CUDA ライブラリが必要です。CPU だけで動作確認するには `cargo run --release --example smoke_test -- --backend cpu` を使います。

```sh
# 合成タスクの学習: train <backend> <experiment> [steps] [iterations] [init_checkpoint]
TRAIN_SEED=42 cargo run --release --example train -- cpu smoke

# 既存 Checkpoint を使った評価
cargo run --release --example probe -- checkpoints/recall-structured.bpk
cargo run --release --example probe_chase -- checkpoints/chase-4hops.bpk 8
cargo run --release --example probe_composition -- \
    checkpoints/joint-logic-tied-cuda-s18000-k2.bpk --recurrent

# ベースラインと再参照を同じ入力で比較
cargo run --release --example probe_reading -- \
    checkpoints/joint-logic-tied-cuda-s18000-k2.bpk --backend cpu

# 対話推論: interactive [checkpoint] [backend]
cargo run --release --example interactive -- \
    checkpoints/joint-logic-tied-cuda-s18000-k2.bpk cpu --recurrent
```

各コマンドは `--help` に対応します。`train` は従来どおり `TRAIN_SEED` 未指定時にランダムな学習 seed を選び、設定を表示します。再現するには `TRAIN_SEED` または `--train-seed` を指定してください。Probe の seed と評価条件は各実験で固定されています。

既存の `.bpk` はモデルの重みを保持します。Probe は所定のモデル寸法と入力方式で復元し、`--tied` / `--untied` を省略すると重み構成を Burn の厳密なロード検証で判別します。明示指定と重み構成が違えばエラーになります。Baseline / Recurrent や反復回数は重みから判定できないため、元の実験に合わせて選んでください。学習の再開では実験プリセットに対応する構成が必要で、Optimizer は再初期化されます。

```sh
cargo fmt --all
cargo check --all-targets --release
cargo clippy --all-targets --release -- -D warnings
cargo nextest run --release
cargo test --release --example probe_composition
```

## 次の開発段階

合成タスクの生成・マルチタスク学習、Unified IR アダプター、Structural Encoder の順伝播・勾配伝播まで実装済みです。次は IR 経路を Training Loop に統合し、Token 経路との対照実験で効果と汎化を評価します。日本語・英語・ソースコード向けの Encoder/Decoder、Adaptive Reasoning、記憶機構、文章生成は将来の研究課題です。[Phase 1 の結果と限界](docs/phase-01.md)も参照してください。
