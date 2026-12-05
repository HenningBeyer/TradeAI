# TradeAI

[![Smoke Tests](https://github.com/HenningBeyer/TradeAI/actions/workflows/smoke.yml/badge.svg)](https://github.com/HenningBeyer/TradeAI/actions/workflows/smoke.yml)
![Status: Prototype](https://img.shields.io/badge/status-prototype-64748B?style=flat)
[![License: MIT](https://img.shields.io/github/license/HenningBeyer/TradeAI?style=flat)](LICENSE)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat&logo=python&logoColor=white)

A project created both as a high-school assignment and as an early startup prototype for AI-assisted algorithmic trading. For the full German project documentation, refer to the [Pflichtenheft (PDF)](Documentation/Pflichtenheft.pdf), [Lastenheft (PDF)](Documentation/Lastenheft.pdf), and [Presentation (PDF)](Documentation/Presentation.pdf).

Below is the English documentation originally embedded inside the application, kept here as an overview of the architecture and models.

## Repository Structure

```text
TradeAI/
├── Documentation/
│   ├── Pflichtenheft.pdf              # Functional specification (DE)
│   ├── Lastenheft.pdf                 # Requirements specification (DE)
│   ├── Presentation.pdf / .pptx       # Project presentation slides
│   ├── Gant_Projekt_Feinplanung.xlsx  # Project Gantt schedule
│   ├── help.md                        # In-app English help copy
│   └── Images/                        # UI screenshots & architecture diagrams
├── fetching/                          # Cryptocurrency scalping & HFT data-fetching notebooks (Binance/ccxt)
└── published_code/                    # Published Dash frontend, dataset config & requirements
```

> **Dependency & licensing note:**
> - [`published_code/requirements.txt`](published_code/requirements.txt) lists the original pinned Python environment. The local packages `./experatai_backend` and `./experatai_frontend_utils` referenced at the bottom of `requirements.txt` are private internal modules not included in this public snapshot.
> - The third-party Alpha101 script previously mirrored as `published_code/worldquants_101alphas.py` was removed for copyright compliance because the upstream repository [`yli188/WorldQuant_alpha101_code`](https://github.com/yli188/WorldQuant_alpha101_code) does not publish an open-source license; obtain `101Alpha_code_1.py` directly from upstream if needed.

## Program Description

This browser application provides a flexible environment for experimenting with AI methods in algorithmic trading (AT) using market data from 13 cryptocurrencies.

Currently, the application features experiments in two sub-areas of AT:
- **Long-Term Series Forecasting (LTSF):** produce multiple forecasts at once with [NLinear](https://arxiv.org/abs/2205.13504v3) and NDLinear (our own variation).
- **Reinforcement Learning (RL, WIP):** train a [PPO](https://arxiv.org/abs/1707.06347) agent to make profitable buying and selling decisions automatically.

## Program Structure

To start an experiment, one follows the workflow below: first define the dataset settings and optionally fetch or update datasets; then configure model and benchmark parameters, whose evaluation results are visualized at the end of the run:

![image](https://github.com/user-attachments/assets/e3ee1fc4-ac8d-4e9d-9f6e-442486f4d666)

Note that in this depiction all RL systems are marked as WIP, and a second project with a real-world Binance backtesting environment was planned to evaluate the RL system under more realistic conditions (including slippage and order delay).

### Datasets

Depending on the selected dataset type, experiments run in slightly different environments that primarily adjust the feature preparation process.

In the main menu, one chooses between:
- A **scalping / day-trading dataset** with frequencies ranging from 1 *min* to 2 *h*, where bid-ask features are omitted for simplicity.
- A **high-frequency trading (HFT) dataset** fetched in real time with frequencies ranging from 10 *ms* (WIP: currently 250 *ms*) to 1 *min*, where bid-ask features are included. For this dataset, the calculation of technical indicators is reduced to a compact set of reliable indicators.

Additionally, the application allows downloading prepared datasets for external use.

### Feature Engineering

Feature engineering adapts to both the dataset and model choice. For every setting, there is a baseline set of ~100 custom features plus 101 formulaic alpha factors adapted from [WorldQuant Alpha101](https://github.com/yli188/WorldQuant_alpha101_code/blob/master/101Alpha_code_1.py). RL models also receive technical indicators, whereas LTSF models do not because most technical indicators add little signal for direct linear forecasting.

It is strongly recommended to enable at most 40–50 additional features alongside the base set to limit overfitting. Features are selected in groups of ~5 or more related features for simplicity and can be deselected afterward.

Keep in mind for financial time series that patterns shift over time and historical relationships do not necessarily persist out-of-sample.

### NLinear and NDLinear

Both models are lightweight yet strong baselines for LTSF: their computation consists of only one to two linear projections over a long look-back window, as depicted below.

On a GPU, these models can complement an AT or RL pipeline with fast forecasts—a single forward pass takes roughly 0.4 *ms* for up to 768 simultaneous forecasts.

A depiction of the [Linear](https://arxiv.org/abs/2205.13504v3) model:

![Linear](https://github.com/user-attachments/assets/954bb53d-2472-4ed9-b3dc-5e6624f3b474)

#### NLinear

- NLinear extends Linear with time-series normalization by subtracting the last value of the look-back window from the series.
- Standardizing a series by mean and variance works well for stationary data, but when the mean drifts over time, distribution shift exposes the model to unseen scales. Subtracting the last value shifts the window back in place.

#### NDLinear

- DLinear decomposes the time series into trend and remainder components by subtracting a moving average.
- Two separate linear networks predict each component independently, reducing pattern complexity before summing both predictions.
- NLinear and DLinear perform similarly, with NLinear remaining simpler.

Depiction of the proposed NDLinear (figure adapted from [DLinear](https://arxiv.org/abs/2205.13504v2)):

![NDLinear](https://github.com/user-attachments/assets/9a5c2352-661f-4fae-a43b-a2bb1df3c7ef)

- However, decomposing the time series can still benefit NLinear.
- When normalizing the raw time series by subtracting its last value (as in NLinear), noise in the last step shifts the reference bias at every step, creating noisier bias patterns for the model to learn.

NDLinear avoids this bias oscillation by normalizing the **trend** component rather than the raw series, preventing noise in the remainder component from perturbing the normalization anchor.

#### PPO

[Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) is one of several RL algorithms applicable to algorithmic trading, chosen here for its simplicity and stable training. As a policy-gradient method, it requires more experience than off-policy value-based methods, but handles richer continuous/high-dimensional state spaces well—making it practical to combine with feature engineering.

Under the hood, PPO uses a neural network policy/value backbone driven by a reward function. Following [this IJCAI 2020 paper](https://www.ijcai.org/Proceedings/2020/627), the MLP backbone can be replaced by LSTMs to better model temporal dependencies; extending PPO with LSTM and DLinear backbones was planned as the next iteration.

## License & Disclaimer

- Original code and documentation in this repository are licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
- Architecture figures adapted from [Zeng et al. (arXiv:2205.13504)](https://arxiv.org/abs/2205.13504) remain the property of their respective authors.
- **Disclaimer:** This repository is an educational and research prototype only; nothing here constitutes financial or investment advice.
