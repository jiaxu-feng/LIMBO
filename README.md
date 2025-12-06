# LIMBO

[Paper] Physics-Guided Dual Neural ODEs with Bidirectional Information Exchange for Air Quality Prediction

[Conference] Oral Presentation at NeurIPS 2025 Workshop on UrbanAI: Harnessing Artificial Intelligence for Smart Cities

<details>
<summary>[Abstract]</summary>
Air pollution, a critical issue tied to urban life, is governed by complex physical processes that make accurate air quality prediction highly challenging. Recent physics-guided neural networks attempt to address this by modeling physical and data-driven branches independently and fusing their features at the end. However, these approaches often suffer from error accumulation within each branch and difficulties in effective feature integration. To address these problems, we propose <b>LIMBO</b> (<b>L</b>inkage <b>I</b>nter<b>M</b>ediaries <b>B</b>etween neural <b>O</b>rdinary differential equations), a physics-guided neural network augmented with an information exchange mechanism. LIMBO introduces bidirectional information exchange between the physical and data-driven branches and employs a dedicated LIMBO loss function to mitigate error accumulation and enhance collaboration. We further examine the effect of different exchange intervals on model performance and validate the contribution of the loss function through ablation studies. Experimental results show that LIMBO outperforms the state-of-the-art Air-DualODE model in PM2.5 forecasting, underscoring its practical value for real-world urban air quality prediction.
</details>

<br>

![architecture](./fig/limbo_new.png)

## Training & Evaluation

```python
python Run/train.py --config_filename Model_Config/LIMBO_config.yaml --des 1
python Run/eval.py --config_filename Model_Config/LIMBO_config.yaml --des 1
```

## Acknowledgement
This project builds upon the foundational framework of [Air-DualODE](https://github.com/decisionintelligence/Air-DualODE).