# DATASCI 347 Final Project

Yuhan Wu, Sam Wang, Renee Ngai, Alaina Cai

## Project

**A Neural Network Model Comparison: Choroidal Neovascularization (CNV) and Age-related Macular Degeneration (AMD) Detection via CNN and GNN**

This project explores classification of OCT-MNIST retinal scans into CNV, diabetic macular edema (DME), Drusen, and Normal classes. It compares image-based convolutional neural networks (CNNs) with a graph convolutional network (GCN), and includes exploratory data analysis (EDA) and PCA.

## Repository structure

```text
.
├── README.md
├── .gitignore
├── notebooks/
│   ├── OCTMNIST_EDA_final.ipynb       # EDA and PCA
│   ├── datasci-347-cnn-test.ipynb     # CNN experiments
│   ├── datasci347-cnn-128 (1).ipynb   # Additional CNN notebook
│   └── DATASCI_347_Project (1).ipynb  # Project/model experiments, including GNN work
├── code/
│   └── OCTMNIST_EDA.html              # Exported EDA report
├── data/
│   └── OCTMNIST_EDA.html              # EDA report copy; dataset is downloaded separately
└── figures/
    └── *.png                          # Project figures
```

The repository also contains a root-level CNN notebook (`datasci-347-cnn-final (1).ipynb`), an additional copy of the EDA HTML report, and some placeholder files. The OCT-MNIST image dataset is obtained through `medmnist` by the notebooks and is not stored in this repository.

## Setup

The notebooks are designed for Jupyter or Google Colab. Colab is recommended for model training; enable a GPU runtime for the CNN and GNN where available. Training can also run on CPU but will be slower.

1. Clone the repository and enter its directory:

   ```bash
   git clone https://github.com/reneengai126/DATASCI347FinalProject.git
   cd DATASCI347FinalProject
   ```

2. Create and activate a Python environment (Python 3.10 or newer is recommended), then install the common notebook dependencies:

   ```bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell: .venv\\Scripts\\Activate.ps1

   python -m pip install --upgrade pip
   python -m pip install jupyterlab numpy pandas matplotlib seaborn scikit-learn medmnist
   ```

3. Install PyTorch for your operating system and CPU/GPU configuration using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). For the graph notebook, install the matching [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) dependencies as well. Using Colab avoids most local CUDA/PyG setup issues.

4. Start Jupyter:

   ```bash
   jupyter lab
   ```

   Open the desired notebook from the `notebooks/` directory. In Colab, open the notebook from GitHub and select **Runtime → Change runtime type** to choose a GPU if available.

The OCT-MNIST dataset is loaded and downloaded by the notebooks with `medmnist` (`OCTMNIST`). The first run therefore needs internet access and enough local or Colab storage for the dataset. Run notebook cells from top to bottom so imports, data loading, preprocessing, and model definitions are initialized in order.

## How to run the analyses

### EDA and PCA

Open [`notebooks/OCTMNIST_EDA_final.ipynb`](notebooks/OCTMNIST_EDA_final.ipynb) and run all cells in order. The notebook loads OCT-MNIST, explores the class distributions and image examples, and produces summary visualizations and PCA-related analysis. An exported view of the analysis is available at [`code/OCTMNIST_EDA.html`](code/OCTMNIST_EDA.html).

### CNN

Open [`notebooks/datasci-347-cnn-test.ipynb`](notebooks/datasci-347-cnn-test.ipynb) and run all cells in order. The notebook downloads the dataset, preprocesses grayscale scans, trains and evaluates the CNN, and reports performance metrics. Additional CNN experiments are in `notebooks/datasci347-cnn-128 (1).ipynb` and the root-level `datasci-347-cnn-final (1).ipynb`. Use a GPU for practical training times. To reproduce a particular reported result, use the notebook and configuration corresponding to that experiment; runtimes, package versions, and random seeds can affect results.

### GNN / GCN

Open [`notebooks/DATASCI_347_Project (1).ipynb`](notebooks/DATASCI_347_Project%20(1).ipynb) and run the graph-model sections after the imports and dataset setup. The described graph representation partitions each OCT scan into 64 regions (16-by-16 patches), uses region features and spatial adjacency, and trains a GCN with PyTorch Geometric. This notebook is the project notebook containing the GNN experiment; it may also contain earlier data/model work. Install the PyTorch/PyG versions compatible with your runtime before running those cells. The graph experiments can require substantial memory and runtime, so use a GPU runtime where possible.

## Dataset and experiment summary

OCT-MNIST contains 28 × 28 grayscale images in the standard `medmnist` dataset implementation (the project setup discussion also refers to 128 × 128 scans used in some model experiments). Its official splits contain 97,477 training, 10,832 validation, and 1,000 test examples across CNV, DME, Drusen, and Normal. The CNN learns spatial image features directly; the GNN represents image regions as graph nodes and aggregates neighborhood information. See the notebooks for the exact preprocessing, model configurations, and metrics used in each experiment.

## Results summary

- The project reports a class-weighted/modified GCN test accuracy of 74.3% (743/1,000), compared with 47.8% for the plain GNN. DME recall increased from 4.0% to 85.2%; Drusen recall improved from 0% to 44.0% but remained the most challenging class.
- The reported mean test AUC for the GNN was 0.93. Drusen had the lowest class AUC (0.894) and average precision (0.718).
- The comparison found the CNN performed better for CNV, Drusen, and Normal, while the GNN performed better for DME.
- Graph diagnostics found spatial edges had 54.9% lower intensity contrast than degree-preserving random edges. These diagnostics describe representation properties, not classification performance.

Results can vary with notebook version, preprocessing, hyperparameters, dependencies, and hardware. Consult the notebooks for experiment-specific outputs.

## Limitations and future work

Average pooling in the baseline graph reduces spatial detail; the fixed grid does not explicitly encode retinal anatomy; and class imbalance remains a challenge, especially for Drusen. Future directions include finer-grained graph representations, anisotropic message passing or superpixels, and alternative losses or class-balanced sampling.

## References

- Baba, S., Pammi, K., & Priyank, S. (2024). Retinal Disease Classification Using Custom CNN Model From OCT Images. *Procedia Computer Science, 235*, 3142–3152. https://doi.org/10.1016/j.procs.2024.04.297
- Wong, W. L., et al. (2014). Global prevalence of age-related macular degeneration and disease burden projection for 2020 and 2040: a systematic review and meta-analysis. *The Lancet Global Health, 2*(2), e106–e116. https://doi.org/10.1016/S2214-109X(13)70145-1
- Roy, A. G., et al. (2017). ReLayNet: retinal layer and fluid segmentation of macular optical coherence tomography using fully convolutional networks. *Biomedical Optics Express, 8*(8), 3627–3642. https://doi.org/10.1364/BOE.8.003627
- Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell, 172*(5), 1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
- Luo, W., Li, Y., Urtasun, R., & Zemel, R. (2017). Understanding the effective receptive field in deep convolutional neural networks. https://doi.org/10.48550/arXiv.1701.04128
- Qian, J., et al. (2025). Classifying retinal diseases via pyramid vision graph convolutional network for optical coherence tomography images. *Biomedical Optics Express, 16*(6), 2312–2326. https://doi.org/10.1364/BOE.558731
