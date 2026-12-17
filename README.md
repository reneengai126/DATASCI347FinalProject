# A Neural Network Model Comparison: Choroidal Neovascularization (CNV) and Age-related Macular Degeneration (AMD) Detection via CNN and GNN 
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

### How to Run each Analysis
### EDA and PCA

Evaluate finer grained graphs that retain all original pixel intensities
Test anisotropic message passing, superpixels.
Look into alternative loss functions and class-balanced sampling.
Open [`notebooks/OCTMNIST_EDA_final.ipynb`](notebooks/OCTMNIST_EDA_final.ipynb) and run all cells in order. The notebook loads OCT-MNIST, explores the class distributions and image examples, and produces summary visualizations and PCA-related analysis. An exported view of the analysis is available at [`code/OCTMNIST_EDA.html`](code/OCTMNIST_EDA.html).

### CNN

Open [`notebooks/datasci-347-cnn-test.ipynb`](notebooks/datasci-347-cnn-test.ipynb) and run all cells in order. The notebook downloads the dataset, preprocesses grayscale scans, trains and evaluates the CNN, and reports performance metrics. Additional CNN experiments are in `notebooks/datasci347-cnn-128 (1).ipynb` and the root-level `datasci-347-cnn-final (1).ipynb`. Use a GPU for practical training times. To reproduce a particular reported result, use the notebook and configuration corresponding to that experiment. Runtimes, package versions, and random seeds can affect results.

### Graph Construction and Representation Diagnostics

Open [OCTMNIST_128_Graph_Construction.ipynb](notebooks/OCTMNIST_128_Graph_Construction.ipynb) and run all cells in order after downloading the official [OCTMNIST-128 dataset](https://medmnist.com/) and configuring the dataset path. The notebook constructs ten alternative graph representations, performs structural validation, and evaluates information preservation, spatial connectivity, and region geometry on a class-balanced subset of 128 training images. The reusable graph construction implementation is available in [octmnist_graphs.py](notebooks/octmnist_graphs.py). The notebook requires NumPy, pandas, Matplotlib, NetworkX, PyTorch, and PyTorch Geometric. A GPU is not required for these representation diagnostics. Quantitative results are available in the [data directory](data/), and corresponding visualizations are available in the [figures directory](figures/). These diagnostics evaluate graph representation properties independently of classifier training.

### GNN / GCN

Open [`notebooks/datasci-347-gnnproject-four-class.ipynb`](notebooks/datasci-347-gnn-4class.ipynb) and run the graph-model sections after the imports and dataset setup. The described graph representation partitions each OCT scan into 64 regions (16-by-16 patches), uses region features and spatial adjacency, and trains a GCN with PyTorch Geometric. This notebook is the project notebook containing the GNN experiment; it may also contain earlier data/model work. Install the PyTorch/PyG versions compatible with your runtime before running those cells. The graph experiments can require substantial memory and runtime, so use a GPU runtime where possible.


## Title: A Neural Network Model Comparison: Choroidal Neovascularization (CNV) and Age-related Macular Degeneration (AMD) Detection via CNN and GNN 

## Abstract:

This project investigates whether explicitly modeling spatial relationships between retinal image regions improves four-class retinal disease classification compared with conventional convolutional learning. Using OCTMNIST-128, we compare a PCA-based linear classifier, a convolutional neural network (CNN), and graph convolutional networks (GCNs). We also investigate alternative graph representations to evaluate information preservation and spatial connectivity.

The CNN achieved the highest test accuracy at 80.5%, compared with 74.3% for the modified GCN and 47.8% for the plain GCN. Class weighting and architectural modifications substantially improved minority-class recognition in the GCN, which achieved higher recall for diabetic macular edema (DME) than the CNN. Both architectures struggled to classify Drusen but exhibited different misclassification patterns, with the GCN more frequently classifying Drusen as Normal. Graph representation diagnostics demonstrated that spatial adjacency captures local intensity relationships and that horizontally oriented patches improve information preservation at a fixed graph size. These findings highlight the importance of data representation, class-sensitive learning objectives, and the potential clinical consequences of classification errors when evaluating medical image classification models.

## Introduction: 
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


## Setup: Set up the stage for your experimental results.
*Describe the dataset, including its basic statistics. Describe the problem setup (e.g., for neural networks, describe the network that you are going to use in the experiments). Describe the experimental setup, including what models you are going to run, what parameters you plan to use, and what computing environment you will execute on.*

For the dataset, we first downloaded the OCT-MNIST Dataset, which included 128×128 grayscale images with 16,384 pixels per scan. OCT-MNIST dataset is a retinal scans dataset from Med-MNIST. The dataset includes 109,309 total scans and and the dataset was split into train test and test set. The official split of the dataset was 97477 train set, 10832 validation set, and 1000 test set. The dataset was imbalanced with 47% normal and also 8% normal, so there is class imbalance in the dataset that we should address during the model training for Drusen and DME. The train dataset is imbalanced (47% normal, 8% drusen), but the test set is balanced at 250 samples per class.

We started the problem setup by doing exploratory Data Analysis and principal component analysis (PCA). In exploratory data analysis, we modeled the mean training image for the OCT images and the pixel wise variance, where Substantial overlap in intensity statistics suggest the local structural features may be important for classification.

We are planning to run a convolutional neural network (CNN), a principal component analysis (PCA) and a graph neural network (GNN) with a computing environment in Google Colab with an NVDIA T4 GPU for accelerated runtime. We plan to use the parameters max epochs = 25 with early stopping patience = 5 and a factor = 0.5 with the seed = 42 and varying the alpha from 0.5-1 to look at how it impacts the test accuracy. 

We then build a Convolutional Neural Network (CNN) model trained with Google Colab T4 GPU. For the CNN, we kept the original 128 x 128 pixel representation and learned convolutional filters for spatial feature extraction. The CNN model, which was implemented in Pytorch, was then learned convolutional filters for spatial feature extraction: learning rate, batch size, and dropout. Confusion matrices was then built for the CNN model, and hyperparameter tuning and class-weighting experiments was done to improve the accuracy and F1 macro score for the convolutional neural networks. The training brightness and training contrast was also visualized through box plots.

The last step was to build the GNN model. We started building the GNN model with regon-based graph representation and implemented graph convolution with neighborhood aggregation. We also implemented the GCN architecture using PyTorch Geometric. To build the GNN, we partitioned each 128x128 image into non-overlapping regions, with each region as a node. In our baseline construction, used 16-by-16 patches, yielding 64 nodes per image. We also average-pooled each patch to 8x8 array, flattened into 64 features. For the GNN problem setup, we also included the two normalized spatial coordinates of each patch centroid, allowing the model to retain information about where a region occurs within the imag and connected horizontally and vertically adjacent regions, producing an undirected graph with 112 edges. 

## Results:

Throughout this project, we have tested and compared the results of GNN vs. CNN training for DME, Drusen, Normal, and CNV Classification under various parameters. We have established that CNN has a slightly  higher test accuracy for three classes DME, CNV, and normal while Drusen has a higher accuracy for the GNN. Overall, the CNN showed some overfitting as the training set accuracy was a little higher than the test set accuracy, so it shows that the model is less generalizable to outside data. GNN reported a 74.3% test accuracy (743/1000), up from 47.8% for the plain GNN. DME recall increased from 4.0% to 85.2%. Drusen increased from 0% to 44.0%, but remains the lowest among the four classes, often mistaken for CNV or Normal.

## Main results: Describe the main experimental results you have; this is where you highlight the most interesting findings.

![CNN](figures/Screenshot%202026-12-10%20234823.png)

**CNN Results:**
For the CNN classification, the CNV and normal on the test set has a high accuracy at 100% for CNV, 96.4% for normal, and 79.6% for DME. The test accuracy is lowest at 46.0% for drusen. For the validation vs. test set comparison, the validation set has a higher accuracy and Macro F1 score for than the test set. The accuracy for the validation set for the best epoch is 96.4%, while the test accuracy is 80%. Overall, the validation set has a higher accuracy and Macro F1 score compared to the test set, showing that there is some overfitting in the CNN model, causing it to be less generalizable to test data due to the model overfitting and requires hyperparameter tuning to prevent overfitting. The CNN Loss, Accuracy, and Macro F1 score was also evaluated, and the training and validation performance improved over 25 epochs. The final checkpoint was selected at epoch 23. Hyperparameter tuning was done to evaluate validation accuracy across weighted, soft weighted, and unweighted CNN from alpha = 0.25 to alpha = 1. Validation accuracy varies by only 0.76 percentage points across all configurations.  The highest reported validation accuracy occurs at 𝛼 = 0.75, but only marginally exceeds the alternatives.

**GNN Diagnostics:** 

For GNN, nodes were constructed through partitioning each 128 × 128 image into 64 nonoverlapping 16 × 16 pixel regions. Node features were constructed through average-pooling each patch to an 8 × 8 array and flattening the array and append two normalized centroid coordinates. 
66 features per node. Edges connect horizontally and vertically adjacent regions. 

GNN was evaluated on 128 training images, with 32 images randomly sampled from each class. Finer patch representations reduce reconstruction error; 8 × 8 patches retain all original pixel intensities.
Spatial edges exhibit 54.9% lower intensity contrast than degree-preserving random edges. 
Horizontal patches reduce reconstruction error by 23.1% relative to square patches at the same node count; consistent with predominantly horizontal organization of retinal tissue
Diagnostics evaluate representation properties, not classification performance.

![CNN](figures/Screenshot%202026-12-11%20000644.png)

** Plain GNN:** 
For the plain GNN composed of 8x8 grid of 16x16-pixel patches, three GCN layers with a hidden dimension of 64, plain cross-entropy, the model predicts almost every image as CNV or Normal, the two largest classes and getsets 0 of 250 Drusen and 10 of 250 DME right; they are 8% and 10% of the training images
74.3% test accuracy (743/1000), up from 47.8% for the plain GNN. DME recall increased from 4.0% to 85.2%. Drusen increased from 0% to 44.0%, but remains the lowest among the four classes, often mistaken for CNV or Normal. 47.8% test accuracy; unweighted GNN exhibits poor minority-class recall, particularly for Drusen and DME.

## Supplementary results: Describe the parameter choices you have made while running the experiments. Justify those choices.

![CNN](figures/Screenshot%202026-12-11%20000624.png)

Changing the alpha values from 0 to 0.25, 0.5, 0.75, and 1.0 made me experiment with how alpha values change the weights within the CNN and impact the validation accuracy, but I found that  the validation accuracy is similar across different alpha values with the optimal validation accuracy at a weighted CNN alpha value of 0.75. Another parameter choice that I have made under this experiment is to have 25 epochs, because I found out that during  model training tool few number of epochs (at 10) results in early stopping and a lower accuracy and higher loss. However, an epoch of 25 is the optimal point where the model is not running for too long but still achieves a good accuracy and Macro F1 score. 

![GNN](figures/Screenshot%202026-12-10%20234853.png)

For the improved weighted GNN, we weight each class in the loss by N / (4 x class count), so a mistake on a rare class costs more. Drusen (8% of training images) gets weight 3.14 and DME 2.39; Normal gets 0.53 and CNV 0.73. For Residual connections, each GNN layer adds its output back to its input: 
x + GNN(x). This lets a deeper, wider model (4 layers of 128 instead of 3 of 64) train well and keeps each patch's own features after averaging with its neighbors. Same graph and training schedule as the plain GNN (AdamW), up to 25 epochs, early stopping on validation loss). The combined modifications increased test accuracy from 47.8% to 74.3%. The weighted GNN had 74.3% test accuracy (743/1000), up 26.5 percentage points from 47.8% for the plain GNN. DME recall increased from 4.0% to 85.2%. Drusen increased from 0% to 44.0%, but remains the lowest among the four classes, often mistaken for CNV or Normal.

## Discussion: Discuss the results obtained above. If your results are very good, compare them with existing approaches you can find online. If your results are not as good as you had hoped for, make a good-faith diagnosis about what the problem is.


The CNN achieved the highest overall classification performance among our implemented models.
Spatial graph representations captured measurable local intensity relationships but did not yield superior overall classification.
Graph construction, information preservation, and learning architecture remain important considerations for graph-based retinal image classification.
The effectiveness of graph-based learning depends not only on the model architecture, but also on how the underlying image structure is represented.

Overall, the plain GNN had 47.8% test accuracy; unweighted GCN exhibits poor minority-class recall, particularly for Drusen and DME. For the CNN, the mean test AUC 0.93. Drusen exhibits the weakest discrimination (AUC = 0.894, AP = 0.718), and the lowest class specific recall (44.0%). CNN have a higher test accuracy for CNV, Drusen, and Normal compared with GNN, with GNN having a higher accuracy for DME
CNN have higher bias and lower variance, while GNN is more flexible have higher variance and lower bias. Our recorded CNN accuracy and F1 score was overall similar to the Baba et. al. paper with an accuracy of around 88%, but since GNNs are not as widely studied for retina OCT images classification, the results are comparable to previous studies such as the Wisely et. al. 2024 paper on deep learning and OCT image classification, but more research on GNN is warranted for more replicable results. 

Class weighting and architectural modifications improve GCN test accuracy from 47.8% to 74.3%, primarily through improved recognition of underrepresented classes.
Average pooling reduces the effective pixel resolution of the baseline graph from 128 × 128 to 64 × 64, potentially obscuring subtle retinal abnormalities.
Spatial edges capture greater local intensity similarity than randomized edges, but this does not necessarily translate into superior classification performance.
Graph granularity, region geometry, information compression, and class imbalance are important considerations in graph-based retinal image classification.


## Conclusion: In several sentences, summarize what you have done in this project.
  

Throughout this project, we have tested and compared the results of GNN vs. CNN training for DME, Drusen, Normal, and CNV Classification under various parameters. We have established that CNN has a slightly  higher test accuracy for three classes DME, CNV, and normal while Drusen has a higher accuracy for the GNN. Overall, the CNN showed some overfitting as the training set accuracy was a little higher than the test set accuracy, so it shows that the model is less generalizable to outside data. GNN reported a 74.3% test accuracy (743/1000), up from 47.8% for the plain GNN. DME recall increased from 4.0% to 85.2%. Drusen increased from 0% to 44.0%, but remains the lowest among the four classes, often mistaken for CNV or Normal.

For limitations, this includes Information compression, where patch pooling reduces the spatial detail available to the baseline GCN. Another limitation is fixed-graph topology: uniform grids do not explicitly represent retinal anatomy. Class imbalance is also a limitation, where minority class recognition remains challenging. Future directions include investigating anisotropic patches, superpixels, and retinal layer-based graphs and evaluating finer grained graphs that retain all original pixel intensities.


## Results summary

- The project reports a class-weighted/modified GCN test accuracy of 74.3% (743/1,000), compared with 47.8% for the plain GNN. DME recall increased from 4.0% to 85.2%; Drusen recall improved from 0% to 44.0% but remained the most challenging class.
- The reported mean test AUC for the GNN was 0.93. Drusen had the lowest class AUC (0.894) and average precision (0.718).
- The comparison found the CNN performed better for CNV, Drusen, and Normal, while the GNN performed better for DME.
- Graph diagnostics found spatial edges had 54.9% lower intensity contrast than degree-preserving random edges. These diagnostics describe representation properties, not classification performance.

## Limitations and future work

A major limitation is that average pooling in the baseline graph reduces spatial detail, because the fixed grid does not explicitly encode retinal anatomy. Another limitation that can be addressed in the future is that class imbalance remains a challenge, especially for Drusen class because it is the least prevalent across all four classes. In addition, unequal influence across image regions may complicate the integration of spatially separated retinal abnormalities (Luo et al., 2016). Also, CNNs may struggle to identify miniscule anatomical differences despite achieving high overall accuracy (Teegavarapu et al., 2025). Future directions include finer-grained graph representations, anisotropic message passing or super pixels, and alternative losses or class-balanced sampling that will possibly increase the accuracy of the GNN model as compared to the CNN model.

## Relevance to DATASCI 347 

The project uses CNN and PCA, which is widely studied during the lecture and builds on the ideas of bias variance tradeoff, PCA dimensionality reduction, and how neural networks work, and extends on the neural network lecture to build GNN models. The project also emphasizes the use of neural networks on image classification tasks to expand upon the image classification examples illustrated in the neural network lecture.


## Novelty of the project

The project addresses the problem that no other study have tried using graph neural networks to classify AMD hallmarks like Drusen, DME, and CNV. It goes above and beyond the lecture of CNN to apply GNN, another neural network into the classification. Someone in the ML community and also in the ophthalmology field would be interested in the project materials because AMD is a highly prevalent disease and can cause blindness so early detection is key.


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
