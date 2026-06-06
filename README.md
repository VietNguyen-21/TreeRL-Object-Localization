# Tree-RL Object Localization Demo

This project implements a Tree-Structured Reinforcement Learning demo for sequential object localization.

## Main files

- app.py: Gradio web demo
- tree_rl_v13.ipynb: training/evaluation notebook
- requirements.txt: dependencies

## Hugging Face

Model:

https://huggingface.co/vietnguyen21/treerl-object-localization

Results:

https://huggingface.co/datasets/vietnguyen21/treerl-results

Space demo:

https://huggingface.co/spaces/vietnguyen21/treerl-demo

## Run locally

Install dependencies:

pip install -r requirements.txt

Run app:

python app.py --model "path/to/best_model.pth"

## Notes

Large files such as datasets, checkpoints, feature caches, and exported model weights are not stored in this GitHub repository.

The best model is hosted on Hugging Face Model Hub.
