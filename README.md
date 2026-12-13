# hybrid-networks-emg2qwerty

This repository accompanies the experiments and models presented in our paper: [Efficient sEMG decoding with hybrid, multi-timescale neural networks](https://www.sciencedirect.com/science/article/pii/S1746809426017696),
published in *Biomedical Signal Processing and Control* (2026).

This work investigates how computationally efficient neural architectures can enable real-time decoding of surface electromyography (sEMG) signals, enabling the inference of fine-grained, naturalistic motor behaviors. We introduce two state-space–model–based approaches:
- a homogeneous SSM based on the S4D core model;
- a hybrid two-stage architecture that couples high-frequency feature extractors with a low-frequency S4D backbone.

We evaluate these architectures across a wide range of computational budgets on the challenging [emg2qwerty](https://github.com/facebookresearch/emg2qwerty) dataset and demonstrate that they achieve state-of-the-art performance with up to four orders of magnitude fewer operations than prior approaches. Finally, we validate their practical viability by deploying the models on low-power STM32 microcontrollers, confirming real-time performance on embedded hardware.

<p align="center"> <img src="imgs/FIG2_combined.png" alt="Trade-off between accuracy (Character Error Rate) and computational efficiency (Multiply and Accumulate operations per second) of personalized, fine-tuned models, including our solutions (star markers) and prior works (dot markers), on the \texttt{emg2qwerty} dataset. Orange data-points denote performance enhanced with a 6-gram character-level language model (see Section \ref{mat_decoders}) \textcolor{red}{keep references updated}. (\textbf{B}) Visual representation of the surface electromyographic recording (input) and ground truth (output) of the \texttt{emg2qwerty} task. Vertical lines indicate keystroke onsets. (\textbf{C}) Schematic representation of the two-stage neural network architecture and its considered configurations. Coloured arrows indicate bandwidth in terms of data dimensionality and operational frequency of the input (black), intermediate (grey) and output (red) representations of the model." width="900"/> </p>



## Overview

This repository includes tools to:

- Evaluate the proposed neural network models on the **emg2qwerty** dataset (both **user-specific** and **zero-shot** conditions), reproducing the key results of the paper;
- Retrain the proposed models discussed in the paper.

The experiments rely on the publicly available emg2qwerty dataset, which provides surface EMG recordings paired with text-entry labels. 
More information about the dataset structure and acquisition protocol can be found in the official repository: https://github.com/facebookresearch/emg2qwerty

---

## Key Results

Our hybrid, multi-timescale architectures improve the accuracy–efficiency
trade-off in continuous wrist sEMG decoding, enabling real-time inference
on resource-constrained wearable devices.

| Metric | Result |
|:---|:---|
| Decoding accuracy | **Outperforms transformer SoTA** |
| Computational cost | Up to **5,000× fewer MACs** |
| Model size | **>90% fewer parameters** |
| Inference latency | **35 ms** (48 ms real-time budget) |
| Power consumption | **~140 mW** during inference |
| Hardware deployment | STM32-H7 and STM32-N6 |
| Generalization | Zero-shot and user-specific decoding |

Computational cost and model size are compared against transformer
baselines. Latency and power measurements refer to the STM32-H7
deployment.

See the [paper](https://www.sciencedirect.com/science/article/pii/S1746809426017696)
for detailed benchmarks, architectural ablations and hardware measurements.

---


## Setup

Clone the repository:

```bash
git clone https://github.com/Neuro-Robotic-Touch-Laboratory/hybrid-networks-emg2qwerty.git
```

Download, extract, and symlink the **emg2qwerty** dataset:

```bash
cd ~
wget https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz
tar -xvzf emg2qwerty-data-2021-08.tar.gz
ln -s ~/emg2qwerty-data-2021-08 ~/emg2qwerty/data
```

> For more instructions on dataset usage and train/validation/test split generation, see the original repo:  
> https://github.com/facebookresearch/emg2qwerty

Install required Python packages:

```bash
# Recommended: create and activate a virtual environment first; we recommend using python3.10

virtualenv <env_name> --python=<path-to-python3.10>
source <env_name>/bin/activate

pip install -r requirements.txt

# When finished
deactivate
```

To properly set up the **EvNN: Event-based Neural Networks** package, please refer to:  
https://github.com/Efficient-Scalable-Machine-Learning/EvNN

---

## Usage

All experiments are managed via the provided python script:

```
run_model.py
```

### Inference

To run inference on a specific test user or in zero-shot conditions:

```bash
python3 run_model.py --user <user_id> --model <model_id> --root_dataset <path_to_dataset>
```

- `<user_id>`: one of the 8 test users (e.g., `user0`) or `generic` for **zero-shot** evaluation
- `<model_id>` options:
  - `S4_large`
  - `TC_S4_medium`
  - `TC_S4_small`  

Please refere to Table 1 in the manuscript for major details on these models.

Pretrained model checkpoints are provided in the `trained_checkpoints` directory.

### Training

To retrain a model, please run the script with the extra argument **--train**:

```bash
python3 run_model.py --user <user_id> --model <model_id> --root_dataset <path_to_dataset> --train
```

Please make sure to set up **Weights & Biases (wandb)** before running training, as it is used for experiment logging and metric visualization. You can enable it by creating a free account at https://wandb.ai, then logging in from the command line:

```bash
wandb login
```

---


### Cite
If you find the code in this repository useful, please cite:

```bibtex
@article{ortone2026efficient,
  title={Efficient sEMG decoding with hybrid, multi-timescale neural networks},
  author={Ortone, Andrea and Fabre, Maxime and Massa, Riccardo and Mazzoni, Alberto and Desoli, Giuseppe and Oddo, Calogero Maria and Neftci, Emre},
  journal={Biomedical Signal Processing and Control},
  volume={128},
  pages={111215},
  year={2026},
  publisher={Elsevier}
}
