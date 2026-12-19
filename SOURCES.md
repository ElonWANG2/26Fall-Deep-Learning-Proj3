# Research sources and acknowledgments

## How the papers informed the experiments

1. Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Section 3.2 and Table 3(A) motivate changing the number of attention heads at fixed model width. This project applies that control to a two-layer bidirectional encoder and measures accuracy and time to a validation threshold. The original translation experiments were outside the scope of this study.
2. Shaw et al. (2018). [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155). The paper models relationships between tokens through relative distances. The experiments here use signed, clipped distances and the scalar bias formulation described below.
3. Raffel et al. (2020). [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683). Section 2.1 describes scalar relative biases added to attention scores. This project uses independent tables across layers, assigns one parameter to each integer offset within the clipping range and compares two scale factors. It uses no T5 weights or code.
4. Xiong et al. (2020). [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html). The analysis of gradients at initialization motivated the pre-LN baseline. The ablation removes all LayerNorm operations, so it cannot establish whether pre-LN or post-LN is preferable.
5. Voita et al. (2019). [Analyzing Multi-Head Self-Attention](https://arxiv.org/abs/1905.09418). The authors' work on head specialization and redundancy motivated the head interventions. This study freezes the models and mutes selected heads. The paper's learned pruning procedure is outside the scope of these tests.
6. Dong, Cordonnier and Loukas (2021). [Attention is Not All You Need](https://arxiv.org/abs/2103.03404). Their analysis of increasingly uniform representations in pure attention networks motivated the measurement of cosine similarity between rows after each block. The models here retain other components. Cosine similarity alone cannot establish matrix rank or verify the paper's theorem.
7. Kazemnejad et al. (2023). [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466). The paper examines length generalization in decoder-only models. A causal mask can provide order information. This study uses an unmasked encoder, so its results without position encodings must be interpreted in that setting.

## Experimental contributions

The design combines three tasks with identical inputs, a conflict subset and switch-flip test, a comparison of relative bias scales, separate ablations of the two residual paths and a head intervention guided by validation-set alignment. Relative position bias and multi-head attention are established techniques.

## Software and AI assistance

**AI assistance disclosure.** OpenAI ChatGPT / Codex was used extensively to design the synthetic tasks and experiments, write the implementation and tests, execute training and evaluation, analyze results, and produce the figures, notebook and documentation. It also translated the project materials into English. The models were trained from scratch on procedurally generated examples. The project uses PyTorch, NumPy, pandas, Matplotlib and Jupyter/IPython. No pretrained weights, external datasets or third-party research repositories were used.

The implementation and numerical results underwent automated checks. The person submitting the project is responsible for understanding the code, verifying the results and retaining a disclosure that accurately describes the assistance used.
