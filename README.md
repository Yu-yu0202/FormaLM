# FormaLM

FormaLM は、少ない計算資源で高い推論能力を実現する、実験的な LLM （大規模言語モデル）です。

## アーキテクチャ

FormaLM では、以下の機構を組み合わせた独自のアーキテクチャを開発・研究しています。
- ドメイン固有の Encorder/Decoder
  - 日本語、英語、コードのそれぞれに特化した Encoder/Decoder を用意し、各ドメインの特徴を捉えます。
- 共有の（潜在）推論コア
  - 各ドメインの Encoder からの情報を統合し、推論を行う共有コアを設置します。

```mermaid
flowchart TD
JA[Japanese] --> JE[Japanese Encoder]
EN[English] --> EE[English Encoder]
CODE[Code] --> CE[Code Encoder]

    JE --> CORE
    EE --> CORE
    CE --> CORE

    CORE[Shared Reasoning Core]
    CORE --> CORE
    CORE <--> NM[Neural Memory]
    CORE <--> H[Harness]
    H <--> EM[External Memory]
    H <--> T[Tools & Verifiers]

    CORE --> JD[Japanese Decoder]
    CORE --> ED[English Decoder]
    CORE --> CD[Code Decoder]
```
