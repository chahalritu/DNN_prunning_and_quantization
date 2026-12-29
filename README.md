# DNN_prunning_and_quantization

This project compares ways to prune VGG16 on ImageNet. The experiments measure top-1 accuracy, model size, and inference time. They cover global and layer-wise weight pruning, channel removal, iterative retraining, and compressed sparse row (CSR) storage. Quantization appears in the background literature only.

## Results

The [saved measurements](src/assets/model_info) show how the choice of pruning method affects accuracy. At a 45% pruning rate, global pruning retained nearly all of the baseline accuracy. Removing channels reduced the model size substantially, but accuracy fell to 0.108%.

| VGG16 variant | Top-1 accuracy | Parameters |
| --- | ---: | ---: |
| [Original](src/assets/model_info/vgg16_original_info.json) | 71.496% | 138,357,544 |
| [Global weight pruning, 45%](src/assets/model_info/vgg16_global_pruned_45_info.json) | 71.482% | 138,357,544 |
| [Layer-wise weight pruning, 45%](src/assets/model_info/vgg16_layer_pruned_45_info.json) | 67.214% | 138,357,544 |
| [Channel removal, 45%](src/assets/model_info/vgg16_hardened_45.json) | 0.108% | 42,934,202 |

Weight pruning sets selected values to zero while keeping the original tensor dimensions. Channel removal creates smaller layers. See the [plots](src/assets/results) for results across pruning rates.

## Run the notebooks

Use Python 3.12 and run the following commands from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

Run each notebook from its own directory so its relative paths resolve correctly.

- [Plot saved results](src/code/NOTEBOOKS/experiments/experiment_generate_plots_from_modelinfos.ipynb) reads the included JSON metrics.
- [Main experiments](src/code/NOTEBOOKS/proj-code.ipynb) use pretrained VGG16 and ImageNet validation data. Review the download cell before running it. A GPU is recommended. The later sparse inference cells expect separate model checkpoints under `/kaggle/input/global-iterpruned-statedict/`.
- [Iterative pruning](src/code/NOTEBOOKS/experiments/experiment_iterative_pruning.ipynb) uses the validation data and a separate ZIP containing `iterprune_*.pth` checkpoints. Place a trusted archive at `src/code/NOTEBOOKS/experiments/data/archive.zip` or set `PRUNING_DATA_URL` to its direct download URL before starting Jupyter.
- [Demo notebooks](src/code/NOTEBOOKS/DEMO_CODE) introduce PyTorch pruning and provide a starter experiment.

## References

- Han et al., [Deep Compression](https://arxiv.org/abs/1510.00149)
- Wen et al., [Learning Structured Sparsity in Deep Neural Networks](https://arxiv.org/abs/1608.03665)

## License and modifications

This edition adapts an earlier project under the [Educational Community License 2.0](LICENSE). The documentation and package name have changed. The notebooks omit identifying details and saved outputs, and the iterative benchmark accepts a configurable data source. The original experiment metrics and plots are unchanged.
