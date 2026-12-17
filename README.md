# Retinal Disease Classification from OCT Images: A Convolutional and Graph Neural Network Comparison
Yuhan Wu, Sam Wang, Renee Ngai, Alaina Cai

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── notebooks/
│   ├── OCTMNIST_EDA_final.ipynb 
│   ├── OCTMNIST_128_Graph_Construction.ipynb
│   ├── octmnist_graphs.py
│   ├── datasci-347-cnn-test.ipynb
│   ├── datasci347-exploratory-cnn-with-hyperparameter-tuning.ipynb
│   ├── datasci-347-gnn-4class.ipynb
│   └── DATASCI_347_GNN_final_128.ipynb
├── data/
│   ├── OCTMNIST_EDA.html
│   ├── diagnostic_summary.csv
│   ├── diagnostics_by_class.csv
│   ├── graph_structure.csv
│   └── graph_configs.json
└── figures/
    ├── graph_overlays.png
    ├── patch_reconstruction.png
    ├── pooling_loss.png
    ├── edge_contrast.png
    ├── patch_geometry_comparison.png
    └── ...                         # Additional project figures
```

## How to Run Each Analysis
### EDA and PCA

Open [`notebooks/OCTMNIST_EDA_final.ipynb`](notebooks/OCTMNIST_EDA_final.ipynb) and run all cells in order. The notebook loads OCT-MNIST, explores the class distributions and image examples, and produces summary visualizations and PCA-related analysis. An exported view of the analysis is available at [OCTMNIST_EDA.html](data/OCTMNIST_EDA.html).

### CNN

The CNN implementation and experiments are available in the following notebooks:

- [CNN Training and Evaluation](notebooks/datasci-347-cnn-test.ipynb)
- [Exploratory CNN and Hyperparameter Tuning](notebooks/datasci347-exploratory-cnn-with-hyperparameter-tuning.ipynb)

These notebooks preprocess retinal OCT images, train and evaluate CNN models, and investigate hyperparameter and class-weighting configurations. A GPU runtime is recommended for accelerated training.

### Graph Construction and Representation Diagnostics

Open [OCTMNIST_128_Graph_Construction.ipynb](notebooks/OCTMNIST_128_Graph_Construction.ipynb) and run all cells in order after downloading the official [OCTMNIST-128 dataset](https://medmnist.com/) and configuring the dataset path. The notebook constructs ten alternative graph representations, performs structural validation, and evaluates information preservation, spatial connectivity, and region geometry on a class-balanced subset of 128 training images. The reusable graph construction implementation is available in [octmnist_graphs.py](notebooks/octmnist_graphs.py). The notebook requires NumPy, pandas, Matplotlib, NetworkX, PyTorch, and PyTorch Geometric. A GPU is not required for these representation diagnostics. Quantitative results are available in the [data directory](data/), and corresponding visualizations are available in the [figures directory](figures/). These diagnostics evaluate graph representation properties independently of classifier training. Complete quantitative diagnostic results are available in [diagnostic_summary.csv](data/diagnostic_summary.csv).

### GNN / GCN

The graph-based classification experiments are available in the following notebooks:

- [Four-Class GNN Experiments](notebooks/datasci-347-gnn-4class.ipynb)
- [Final GNN Experiments at 128 × 128 Resolution](notebooks/DATASCI_347_GNN_final_128.ipynb)

The experiments investigate graph convolutional networks for retinal disease classification, including class weighting and residual architectural modifications. Install compatible versions of PyTorch and PyTorch Geometric before executing the notebooks. A GPU runtime is recommended for model training.


## Abstract

This project investigates whether explicitly modeling spatial relationships between retinal image regions improves four-class retinal disease classification compared with conventional convolutional learning. Using OCTMNIST-128, we compare a PCA-based linear classifier, a convolutional neural network (CNN), and graph convolutional networks (GCNs). We also investigate alternative graph representations to evaluate information preservation and spatial connectivity.

The CNN achieved the highest test accuracy at 80.5%, compared with 74.3% for the modified GCN and 47.8% for the plain GCN. Class weighting and architectural modifications substantially improved minority-class recognition in the GCN, which achieved higher recall for diabetic macular edema (DME) than the CNN. Both architectures struggled to classify Drusen but exhibited different misclassification patterns, with the GCN more frequently classifying Drusen as Normal. Graph representation diagnostics demonstrated that spatial adjacency captures local intensity relationships and that horizontally oriented patches improve information preservation at a fixed graph size. These findings highlight the importance of data representation, class-sensitive learning objectives, and the potential clinical consequences of classification errors when evaluating medical image classification models.

## Introduction
*What is the problem? For example, what are you trying to solve? Describe the motivation.*

Retinal diseases can lead to significant vision impairment if not detected and managed appropriately. Optical coherence tomography (OCT) enables noninvasive visualization of retinal layers and structural abnormalities, making it an important tool for identifying retinal conditions. However, distinguishing between diseases can be challenging because diagnostically relevant abnormalities may be subtle, localized, or morphologically similar.

In this project, we investigate the classification of retinal OCT images into four categories: choroidal neovascularization (CNV), diabetic macular edema (DME), Drusen, and Normal. We aim to understand whether different image representations and neural network architectures can improve the recognition of disease-specific structural patterns.


*Why is this problem interesting? Is this problem helping us solve a bigger task in some way? Where would we find use cases for this problem?*

Automated retinal image classification has potential applications in clinician-assisted screening, diagnostic decision support, and the prioritization of scans for specialist review. These applications may be particularly valuable in healthcare settings with limited access to ophthalmologists or retinal imaging specialists.

Beyond improving classification accuracy, medical image analysis requires consideration of the types of errors a model makes. For example, misclassifying an abnormal scan as Normal may have different clinical consequences from incorrectly distinguishing between two retinal abnormalities.

Understanding how different learning architectures perform across disease classes can therefore inform model selection, screening workflows, and the development of evaluation metrics that better reflect clinical priorities.


*What is the approach you propose to tackle the problem? What approaches make sense for this problem? Would they work well or not? Feel free to speculate here based on what we taught in class.*

We investigate three complementary approaches to retinal OCT classification using OCTMNIST-128. We first conduct exploratory data analysis and principal component analysis (PCA) to examine global image characteristics, information preservation, and the performance of a linear classification baseline.

We then compare a convolutional neural network (CNN), which learns spatial features directly from the original pixel grid, with a graph convolutional network (GCN), which aggregates information across explicitly defined relationships between image regions.

Given the layered organization of retinal tissue, we initially hypothesized that explicitly representing relationships between regions could improve classification performance. To better understand the graph-based approach, we additionally investigate how region granularity, geometry, and connectivity affect information preservation and spatial representation.

Our central research question is: **Does explicitly modeling spatial relationships between image regions improve retinal disease classification compared with conventional CNNs?**


*Why is the approach a good approach compared with other competing methods? For example, did you find any reference for solving this problem previously? If there are, how does your approach differ from theirs?*

CNNs are well established in medical image classification, including retinal OCT analysis (Kermany et al., 2018). Their learnable spatial filters are well suited to detecting local patterns such as tissue boundaries, textures, and structural abnormalities. Doerrich et al. (2025) report a mean ResNet-18 test accuracy of 84.03% on OCTMNIST at a resolution of 128 × 128, providing an external reference for our experiments.

Graph neural networks offer an alternative approach by representing images as interconnected regions and learning through neighborhood aggregation. This representation provides flexibility in defining spatial relationships, region geometry, and node features. Previous research has also investigated graph convolutional architectures for retinal OCT classification (Qian et al., 2025).

Rather than developing a substantially more complex architecture, our project compares relatively simple CNN and GCN implementations on the same benchmark dataset. We examine overall classification performance, disease-specific recall, and the effects of class-sensitive learning objectives. We also conduct graph representation diagnostics to better understand the methodological choices underlying graph-based classification.

This comparison allows us to investigate whether the potential representational advantages of graph-based learning translate into improved predictive performance.


*What are the key components of my approach and results? Also, include any specific limitations.*

The main components of our approach include exploratory data analysis, PCA-based linear classification, CNN development and hyperparameter tuning, graph construction and representation diagnostics, and GCN classification with architectural and class-weighting experiments.

The CNN achieved the highest overall test accuracy at 80.5%, compared with 74.3% for the modified GCN, 47.8% for the plain GCN, and 35.0% for the PCA-based linear classifier. Although the CNN performed better overall, the modified GCN achieved higher recall for DME. Both models struggled with Drusen but exhibited different misclassification patterns, highlighting the importance of disease-specific evaluation.

Graph representation diagnostics additionally demonstrated that region granularity, geometry, and connectivity influence pixel information preservation and spatial intensity relationships.

Several limitations remain. The baseline graph representation introduces information compression through average pooling, while its fixed-grid connectivity does not explicitly encode retinal anatomy. Class imbalance remains challenging for both architectures, and differences in representation, architecture, and training procedures prevent us from isolating their individual effects on classification performance. Future work should investigate controlled ablation experiments, alternative representations, class-sensitive learning objectives, and external clinical validation.


## Setup
*Describe the dataset, including its basic statistics. Describe the problem setup (e.g., for neural networks, describe the network that you are going to use in the experiments). Describe the experimental setup, including what models you are going to run, what parameters you plan to use, and what computing environment you will execute on.*

### Dataset

We use OCTMNIST-128 from the MedMNIST+ dataset collection, consisting of 109,309 grayscale retinal OCT images at a resolution of 128 × 128 pixels.

| Class | Training Images | Proportion |
|---|---:|---:|
| CNV | 33,484 | 34.4% |
| DME | 10,213 | 10.5% |
| Drusen | 7,754 | 8.0% |
| Normal | 46,026 | 47.2% |

The official dataset splits consist of 97,477 training images, 10,832 validation images, and 1,000 test images. While the training set is imbalanced, the test set is balanced at 250 images per class. Pixel intensities are normalized to [0, 1] for modeling.

### Exploratory Data Analysis and PCA

We examined class distributions, pixel intensity distributions, mean images, pixel-wise variance, and image-level brightness and contrast. Substantial overlap in global intensity statistics motivated the investigation of models that learn localized spatial features.

PCA and logistic regression were fitted using a balanced subset of 5,000 training images, with 1,250 images per class. The PCA analysis examined dimensionality reduction, information preservation, and the predictive performance of a linear classification baseline.

### Convolutional Neural Network

The CNN was implemented in PyTorch and trained using an NVIDIA T4 GPU in Google Colab. The model operates directly on the original 128 × 128 pixel representation, learning convolutional filters for spatial feature extraction.

We investigated hyperparameters and class-weighting configurations to evaluate their effects on classification performance. Model performance was assessed using accuracy, macro F1, class-specific recall, confusion matrices, and training and validation curves.

### Graph Construction

Each 128 × 128 OCT image was transformed into an undirected attributed graph.

| Component | Baseline Specification |
|---|---|
| Patch size | 16 × 16 pixels |
| Nodes | 64 |
| Features per node | 66 |
| Connectivity | Four-neighbor spatial adjacency |
| Undirected edges | 112 |

Each patch was average-pooled to an 8 × 8 array, flattened into 64 intensity features, and supplemented with two normalized centroid coordinates.

Ten graph configurations were investigated to evaluate the effects of region granularity, geometry, connectivity, and node feature specifications.

The complete implementation is available in the [Graph Construction Notebook](notebooks/OCTMNIST_128_Graph_Construction.ipynb) and [Reusable Python Module](notebooks/octmnist_graphs.py).

![Graph representation configurations](figures/graph_overlays.png)

### Graph Convolutional Network

Two GCN architectures were implemented using PyTorch Geometric.

| Component | Plain GCN | Modified GCN |
|---|---|---|
| Graph nodes | 64 | 64 |
| GCN layers | 3 | 4 |
| Hidden dimension | 64 | 128 |
| Residual connections | No | Yes |
| Loss function | Cross-entropy | Class-weighted cross-entropy |
| Optimizer | AdamW | AdamW |
| Maximum epochs | 25 | 25 |

The modified GCN was designed to improve minority-class recognition and investigate the effects of increased model capacity and residual learning.

## Results

### Main Results

#### Overall Classification Performance

| Model | Test Accuracy |
|---|---:|
| PCA + Logistic Regression | 35.0% |
| Plain GCN | 47.8% |
| Modified GCN | 74.3% |
| CNN | **80.5%** |

#### CNN versus Modified GCN

| Test Metric | CNN | Modified GCN |
|---|---:|---:|
| CNV Recall | **100.0%** | 92.0% |
| DME Recall | 79.6% | **85.2%** |
| Drusen Recall | **46.0%** | 44.0% |
| Normal Recall | **96.4%** | 76.0% |
| Overall Accuracy | **80.5%** | 74.3% |
| Macro F1 | **80.2%** | 73.0% |

The CNN achieved higher overall test accuracy and macro F1, although the modified GCN achieved higher DME recall. Drusen remained the most challenging class for both architectures.

The combined class-weighting and architectural modifications increased GCN test accuracy by 26.5 percentage points, primarily through improved minority-class recognition.

#### PCA Results

Approximately 90% of image variance was explained by 66 principal components. The leading principal components primarily captured global image characteristics, including brightness and retinal position, while the disease classes exhibited substantial overlap in the projected feature space.

![PCA projections and leading principal components](figures/Screenshot%202026-12-10%20234922.png)

*Figure: Projection of retinal OCT images onto the first two principal components and visualization of the first four principal components.*

Logistic regression using 66 principal components achieved 35.0% test accuracy, compared with a chance-level accuracy of 25% on the balanced test set.

Increasing the number of principal components substantially improved training accuracy but did not produce corresponding improvements in test accuracy.

![PCA classification performance and component sensitivity](figures/Screenshot%202026-12-10%20234935.png)

*Figure: Normalized test confusion matrix using 66 principal components and classification accuracy across different numbers of components.*

These results suggest that preserving global image variance does not necessarily preserve sufficient discriminative information for accurate linear classification. The PCA-based classifier was fitted using a balanced subset of 5,000 training images. Consequently, differences in performance relative to the neural networks may reflect differences in both training sample size and model architecture.

#### CNN Results

The CNN achieved 80.5% test accuracy and a macro F1 score of 80.2%. Class-specific recall was highest for CNV (100.0%) and Normal (96.4%), followed by DME (79.6%) and Drusen (46.0%).

![CNN test confusion matrix and validation–test performance comparison](figures/Screenshot%202026-12-10%20234823.png)

*Figure: Normalized CNN test confusion matrix and comparison of validation and test performance.*

At the selected checkpoint, validation accuracy reached 96.4%, compared with 80.5% on the test set. This performance gap indicates weaker generalization to the test set, although its underlying causes have not been isolated. Differences in class distributions between the validation and test sets may also contribute to the observed gap.

Training and validation performance improved over 25 epochs, with the final checkpoint selected at epoch 23. Additional class-weighting experiments are presented in Supplementary Results.

#### GCN Results

The plain GCN achieved 47.8% test accuracy and predominantly predicted CNV and Normal, the two most prevalent classes in the training dataset. It correctly classified only 10 of 250 DME scans and none of the 250 Drusen scans.

The modified GCN incorporated class weighting, residual connections, additional graph convolution layers, and increased hidden dimensionality. These combined modifications increased test accuracy to 74.3%, an improvement of 26.5 percentage points.

| Class | Plain GCN Recall | Modified GCN Recall | Change (pp) |
|---|---:|---:|---:|
| CNV | 96.0% | 92.0% | −4.0 |
| DME | 4.0% | 85.2% | +81.2 |
| Drusen | 0.0% | 44.0% | +44.0 |
| Normal | 91.2% | 76.0% | −15.2 |
| Overall Accuracy | 47.8% | 74.3% | +26.5 |

The modifications substantially improved minority-class recognition, although CNV and Normal recall decreased. This highlights the importance of evaluating class-specific performance alongside aggregate accuracy.

![Modified GCN normalized test confusion matrix](figures/Screenshot%202026-12-10%20234853.png)

*Figure: Normalized test confusion matrix for the modified GCN, which achieved 74.3% overall test accuracy.*

Despite substantial improvements over the plain GCN, Drusen remained difficult to distinguish from CNV and Normal.

The modified GCN achieved a macro one-versus-rest test AUROC of approximately 0.932. Drusen exhibited the weakest discrimination (AUROC = 0.894, average precision = 0.718) and the lowest class-specific recall (44.0%).

![GCN one-vs-rest ROC and precision-recall curves](figures/Screenshot%202026-12-01%20143406.png)

*Figure: One-versus-rest receiver operating characteristic (ROC) and precision-recall curves for the GCN.*

The relatively high AUROC alongside lower class-specific recall illustrates the distinction between a model's ability to rank observations by class probability and its performance when assigning final class labels.

#### Graph Representation Diagnostics

Ten graph configurations were evaluated on a balanced subset of 128 training images, with 32 images from each class. These experiments investigated how graph construction affects information preservation and spatial relationships independently of classifier training.

Two quantitative metrics were used to characterize graph representations:

- **Mean absolute reconstruction error (MAE):** The mean absolute difference between original and reconstructed pixel intensities, measured on the normalized intensity scale [0, 1].
- **Mean edge intensity contrast:** The mean absolute difference in regional average pixel intensities across connected nodes.

##### Region Granularity

Finer patches reduced mean absolute pixel reconstruction error. The 8 × 8 patch configuration retained all original pixel intensities, although it increased the graph from 64 to 256 nodes relative to the baseline representation.

| Patch Size | Nodes | Reconstruction MAE |
|---|---:|---:|
| 32 × 32 | 16 | 0.02772 |
| 16 × 16 | 64 | 0.01669 |
| 8 × 8 | 256 | 0.00000 |

![Pooling loss across patch sizes](figures/pooling_loss.png)

*Figure: Mean absolute pixel reconstruction error across different region granularities.*

These results illustrate a trade-off between information preservation and graph complexity. Finer representations preserve more pixel-level detail but require more nodes and edges for graph-based learning.

##### Spatial Connectivity

Spatial edges exhibited 54.9% lower mean intensity contrast overall than degree-preserving randomized edges, with similar reductions observed across all four classes.

![Spatial versus randomized connectivity](figures/edge_contrast.png)

*Figure: Mean edge intensity contrast for spatial and degree-preserving randomized adjacency across the four classes.*

This finding demonstrates that spatial adjacency captures measurable local intensity relationships within OCT images. Neighboring regions tend to exhibit greater intensity similarity than arbitrarily connected regions, providing empirical motivation for spatially structured graph construction.

##### Directional Region Geometry

Horizontal 8 × 32 patches reduced reconstruction error by 23.1% relative to square 16 × 16 patches while maintaining the same number of nodes and node features.

| Patch Geometry | Nodes | Reconstruction MAE |
|---|---:|---:|
| Horizontal (8 × 32) | 64 | 0.01284 |
| Square (16 × 16) | 64 | 0.01669 |
| Vertical (32 × 8) | 64 | 0.02507 |

![Patch geometry comparison](figures/patch_geometry_comparison.png)

*Figure: Mean absolute reconstruction error across horizontal, square, and vertical region geometries at a fixed node count and feature dimensionality.*

This finding is consistent with the predominantly horizontal organization of retinal layers. Preserving vertical image detail while compressing information horizontally may improve pixel information retention without increasing the feature-storage budget.

These diagnostics evaluate representation properties rather than classification performance. Further controlled experiments are necessary to determine whether alternative graph representations improve predictive performance.

Complete quantitative results are available in the [Diagnostic Summary](data/diagnostic_summary.csv) and [Class-Specific Diagnostics](data/diagnostics_by_class.csv). Additional structural validation results and configuration specifications are available in [graph_structure.csv](data/graph_structure.csv) and [graph_configs.json](data/graph_configs.json).

### Supplementary Results

#### CNN Hyperparameter Tuning

We investigated class-weighting configurations using alpha values of 0, 0.25, 0.5, 0.75, and 1.0 to examine the sensitivity of validation accuracy to different weighting strengths.

| Class-Weighting Configuration | Validation Accuracy |
|---|---:|
| Unweighted (α = 0) | 94.10% |
| Weighted (α = 0.25) | 94.37% |
| Soft-weighted (α = 0.50) | 94.35% |
| Weighted (α = 0.75) | **94.41%** |
| Weighted (α = 1.00) | 93.65% |

![CNN hyperparameter tuning results](figures/Screenshot%202026-12-11%20000624.png)

*Figure: Validation accuracy across CNN class-weighting configurations.*

Validation accuracy varied by only 0.76 percentage points across the evaluated configurations. The highest reported validation accuracy occurred at alpha = 0.75, although its advantage over the alternatives was marginal.

These results suggest that aggregate validation accuracy was relatively insensitive to the evaluated weighting strengths. Further examination of class-specific recall would help determine whether similar overall accuracies conceal differences in minority-class recognition.

A maximum training budget of 25 epochs was selected after shorter training runs exhibited lower performance. This provided a practical balance between computational cost and model performance. The final checkpoint was selected at epoch 23.

#### GCN Class Weighting and Residual Learning

To address training class imbalance, the modified GCN used inverse-frequency class weights defined by:

$$
w_c = \frac{N}{4n_c},
$$

where $N$ is the total number of training images and $n_c$ is the number of training images in class $c$.

| Class | Training Proportion | Class Weight |
|---|---:|---:|
| CNV | 34.4% | 0.73 |
| DME | 10.5% | 2.39 |
| Drusen | 8.0% | 3.14 |
| Normal | 47.2% | 0.53 |

This weighting scheme increases the contribution of underrepresented classes to the training loss, encouraging the model to improve recognition of minority classes rather than predominantly predicting the most prevalent classes.

Residual connections were introduced alongside an increase in network depth from three to four GCN layers and hidden dimensionality from 64 to 128. These modifications were intended to improve optimization, model capacity, and the preservation of node-level features during neighborhood aggregation.

Both GCN configurations used AdamW, a maximum of 25 epochs, and early stopping based on validation loss.

The combined modifications improved test accuracy and minority-class recall, although their individual contributions have not been isolated through controlled ablation experiments.


## Discussion

Contrary to our initial hypothesis, explicitly modeling relationships between image regions through the implemented GCN did not improve overall classification performance relative to the CNN. The CNN achieved 80.5% test accuracy, exceeding the modified GCN by 6.2 percentage points. For comparison, Doerrich et al. (2025) reported a mean ResNet-18 test accuracy of 84.03% on OCTMNIST at the same 128 × 128 resolution.

However, relative model performance varied across disease classes. The modified GCN achieved higher DME recall, while the CNN performed better for CNV, Drusen, and Normal. These results demonstrate that higher aggregate accuracy does not necessarily imply superior performance for every disease.

Class imbalance was an important consideration in the GCN experiments. The plain GCN predominantly predicted the two majority classes, whereas the combined class-weighting and architectural modifications substantially improved minority-class recognition. These improvements were accompanied by reductions in majority-class recall, highlighting the importance of evaluating class-specific performance alongside overall accuracy.

One possible explanation for the overall performance gap is the information compression introduced during graph construction. Average pooling reduces the baseline graph's effective pixel resolution from 128 × 128 to 64 × 64, potentially attenuating subtle retinal abnormalities. Additionally, uniform graph connectivity encodes spatial proximity without explicitly representing retinal anatomy. Our graph representation diagnostics suggest that alternative region geometries could improve information preservation without increasing the feature budget.

Nevertheless, both models struggled to classify Drusen, suggesting that factors beyond graph-specific information compression may contribute to this difficulty. Disease morphology, training class frequencies, model architecture, and optimization may also influence classification performance. Further controlled experiments are necessary to isolate these effects.

The PCA analysis provides additional context: retaining approximately 90% of image variance yielded only 35.0% test accuracy when using a linear classifier. Together, these findings illustrate that information preservation, discriminative feature learning, and class-sensitive optimization are distinct considerations in medical image classification.

### Healthcare Implications

Although the CNN and modified GCN achieved similar Drusen recall (46.0% and 44.0%, respectively), their misclassification patterns differed substantially. The CNN classified 50.8% of Drusen scans as CNV and 3.2% as Normal, whereas the modified GCN classified 25.6% as CNV and 24.4% as Normal.

In a hypothetical clinician-assisted screening workflow, misidentifying the type of retinal abnormality may still prompt further examination, whereas incorrectly classifying an abnormal scan as Normal could result in a missed referral. Across all three abnormal classes, the CNN classified 9 of 750 abnormal scans as Normal, compared with 67 for the modified GCN.

These findings emphasize the importance of evaluating disease-specific recognition and the potential clinical consequences of classification errors when selecting models for healthcare applications. However, these retrospective benchmark results do not establish clinical readiness or real-world screening performance.


## Conclusion

This project investigated whether explicitly modeling spatial relationships between image regions improves retinal disease classification compared with conventional convolutional learning using OCTMNIST-128.

The CNN achieved the strongest overall classification performance, with 80.5% test accuracy compared with 74.3% for the modified GCN. However, the GCN achieved higher recall for DME, and the two architectures exhibited distinct misclassification patterns despite similar Drusen recall.

Additional graph representation diagnostics demonstrated that region granularity, geometry, and connectivity influence pixel information preservation and spatial intensity relationships, motivating further investigation of anatomically informed graph representations.

Ultimately, our findings emphasize that evaluating medical image classification models requires more than comparing overall accuracy. Image representation, disease-specific recognition, and the potential clinical consequences of classification errors should inform model development and selection.


## Limitations and Future Work

| Limitation | Future Direction |
|---|---|
| Information compression through patch pooling may attenuate subtle retinal abnormalities. | Evaluate finer-grained graph representations that retain all original pixel intensities. |
| Uniform graph connectivity does not explicitly encode retinal anatomy. | Investigate anisotropic patches, superpixels, retinal layer-based graphs, and anatomically informed message passing. |
| Class imbalance remains challenging, particularly for Drusen. | Evaluate alternative loss functions and class-balanced sampling strategies. |
| The CNN exhibited a substantial validation–test performance gap. | Investigate split characteristics, regularization, and model selection strategies. |
| Representation, architecture, and training procedures differ simultaneously. | Conduct controlled ablation experiments to isolate their individual effects. |
| Performance variability across independent training runs has not been quantified. | Repeat experiments across multiple random seeds and report uncertainty. |
| The balanced benchmark test set does not necessarily reflect clinical populations. | Conduct external validation and evaluate calibration and clinically relevant error metrics. |

## Relevance to DATASCI 347

This project applies several machine learning concepts introduced in DATASCI 347, including:

- **Exploratory data analysis:** Examination of class distributions, image statistics, and variability.
- **Dimensionality reduction:** PCA for investigating information preservation and constructing a linear classification baseline.
- **Supervised learning:** Logistic regression and neural networks for multiclass classification.
- **Convolutional neural networks:** Learning localized spatial features from retinal OCT images.
- **Model optimization and selection:** Loss functions, hyperparameter tuning, class weighting, and early stopping.
- **Model evaluation and generalization:** Training, validation, and test performance, confusion matrices, macro F1, class-specific recall, and ROC-AUC.

The project extends these concepts beyond conventional pixel-based image classification by investigating graph neural networks, neighborhood aggregation, and alternative graph representations. It also examines how model evaluation can be adapted to reflect disease-specific performance and the potential clinical consequences of classification errors.
## Novelty of the Project

This project extends the course material on dimensionality reduction and convolutional neural networks by investigating graph-based learning for retinal OCT classification.

We compare convolutional and graph-based approaches on a common benchmark, examining overall performance, disease-specific recall, class imbalance, and misclassification patterns.

The project additionally investigates how graph granularity, directional region geometry, and spatial connectivity influence information preservation. Together, these analyses provide insight into both predictive performance and the methodological considerations underlying graph-based medical image classification.


## References

- Baba, S., Pammi, K., & Priyank, S. (2024). Retinal Disease Classification Using Custom CNN Model From OCT Images. *Procedia Computer Science, 235*, 3142–3152. https://doi.org/10.1016/j.procs.2024.04.297
- C. Ellis Wisely, Alexander Richardson, Ricardo Henao, Cason B. Robbins, Justin P. Ma, Dong Wang, Kim G. Johnson, Andy J. Liu, Dilraj S. Grewal, Sharon Fekrat (2024).. A Convolutional Neural Network Using Multimodal Retinal Imaging for Differentiation of Mild Cognitive Impairment from Normal Cognition. Ophthalmology Science, Volume 4, Issue 1, 2024, 100355, ISSN 2666-9145, https://doi.org/10.1016/j.xops.2023.100355.
- Daniel S. Kermany, Michael Goldbaum, Wenjia Cai, Carolina C.S. Valentim, Huiying Liang, Sally L. Baxter, Alex McKeown, Ge Yang, Xiaokang Wu, Fangbing Yan, Justin Dong, Made K. Prasadha, Jacqueline Pei, Magdalene Y.L. Ting, Jie Zhu, Christina Li, Sierra Hewett, Jason Dong, Ian Ziyar, Alexander Shi, Runze Zhang, Lianghong Zheng, Rui Hou, William Shi, Xin Fu, Yaou Duan, Viet A.N. Huu, Cindy Wen, Edward D. Zhang, Charlotte L. Zhang, Oulan Li, Xiaobo Wang, Michael A. Singer, Xiaodong Sun, Jie Xu, Ali Tafreshi, M. Anthony Lewis, Huimin Xia, Kang Zhang. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell, Volume 172, Issue 5, 2018, Pages 1122-1131.e9, ISSN 0092-8674. https://doi.org/10.1016/j.cell.2018.02.010.
- Doerrich, S., Di Salvo, F., Brockmann, J., & Ledig, C. (2025). Rethinking model prototyping through the MedMNIST+ dataset collection. Scientific reports, 15(1), 7669. https://doi.org/10.1038/s41598-025-92156-9
- Roy, A. G., et al. (2017). ReLayNet: retinal layer and fluid segmentation of macular optical coherence tomography using fully convolutional networks. *Biomedical Optics Express, 8*(8), 3627–3642. https://doi.org/10.1364/BOE.8.003627
- Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell, 172*(5), 1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
- Luo, W., Li, Y., Urtasun, R., & Zemel, R. (2017). Understanding the effective receptive field in deep convolutional neural networks. https://doi.org/10.48550/arXiv.1701.04128
- Qian, J., et al. (2025). Classifying retinal diseases via pyramid vision graph convolutional network for optical coherence tomography images. *Biomedical Optics Express, 16*(6), 2312–2326. https://doi.org/10.1364/BOE.558731
- - Wong, W. L., et al. (2014). Global prevalence of age-related macular degeneration and disease burden projection for 2020 and 2040: a systematic review and meta-analysis. *The Lancet Global Health, 2*(2), e106–e116. https://doi.org/10.1016/S2214-109X(13)70145-1
