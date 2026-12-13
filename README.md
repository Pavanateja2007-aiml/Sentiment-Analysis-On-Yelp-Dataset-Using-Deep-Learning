# Yelp Review Sentiment Analysis Using Deep Learning

A comparative deep-learning research study on binary sentiment classification of Yelp user reviews. The project investigates how convolutional, recurrent, hybrid, attention-based, and transformer architectures learn sentiment from review text.

**Models evaluated:** CNN, Bidirectional LSTM (BiLSTM), Bidirectional GRU, CNN + BiLSTM, CNN + BiLSTM + Attention, and DistilBERT.

> **Research status:** Experimental implementation and comparative analysis. The reported values below are taken from the saved notebook outputs and classification reports in this repository. The six experiments use different sampled dataset sizes and test sets; therefore, the table is a descriptive comparison of the current runs, not a fully controlled architecture benchmark.

---

## Table of Contents

- [Research Overview](#research-overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Sentiment Label Construction](#sentiment-label-construction)
- [Data Preparation and Experimental Protocol](#data-preparation-and-experimental-protocol)
- [Deep-Learning Architectures](#deep-learning-architectures)
- [Experimental Configuration](#experimental-configuration)
- [Training, Validation, and Testing Analysis](#training-validation-and-testing-analysis)
- [Results and Model Comparison](#results-and-model-comparison)
- [Class-wise Evaluation](#class-wise-evaluation)
- [Training Observations](#training-observations)
- [Prediction Examples](#prediction-examples)
- [Visualizations and Saved Artifacts](#visualizations-and-saved-artifacts)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Running the Experiments](#running-the-experiments)
- [Research Limitations and Future Work](#research-limitations-and-future-work)
- [References and Dataset Attribution](#references-and-dataset-attribution)

---

## Research Overview

Online reviews contain opinions about products, services, restaurants, customer experiences, and business quality. Manually reading large collections of reviews is time-consuming. Sentiment analysis uses Natural Language Processing (NLP) and machine learning to identify the opinion expressed in text.

This study formulates Yelp review sentiment analysis as a **binary text-classification problem**:

- **Negative (0):** reviews associated with 1- or 2-star ratings.
- **Positive (1):** reviews associated with 4- or 5-star ratings.
- **Neutral (3-star):** excluded from the binary experiments.

The research compares different ways of learning textual features:

1. **CNN:** extracts local word-pattern features using one-dimensional convolution.
2. **BiLSTM:** models sequential context in both forward and backward directions.
3. **Bidirectional GRU:** learns contextual dependencies using gated recurrent units.
4. **CNN + BiLSTM:** combines local feature extraction with bidirectional sequence modelling.
5. **CNN + BiLSTM + Attention:** adds an attention operation to the hybrid architecture.
6. **DistilBERT:** fine-tunes a pretrained transformer language model for the two sentiment classes.

The central research question is:

**How do different deep-learning architectures perform on binary sentiment classification of Yelp reviews when evaluated using accuracy, precision, recall, F1-score, and ROC-AUC?**

## Research Objectives

- Build an end-to-end review sentiment classification pipeline.
- Process the large Yelp JSON review file in chunks instead of loading the entire source file into memory at once.
- Construct balanced positive and negative review collections for the experiments.
- Remove unusable records and duplicate review texts.
- Convert raw review text into numerical representations suitable for neural networks.
- Train and evaluate six different deep-learning architectures.
- Examine class-wise precision, recall, F1-score, and support.
- Compare the models using multiple evaluation metrics rather than accuracy alone.
- Save model checkpoints, evaluation reports, training histories, predictions, and visualizations.

---

## Dataset

**Dataset:** Yelp Academic Dataset — Review data  
**Source file:** `yelp_academic_dataset_review.json`  
**Notebook input path:** `/kaggle/input/datasets/yelp-dataset/yelp-dataset/yelp_academic_dataset_review.json`  
**Reported source-file size:** approximately **4.98 GB** in the CNN and BiLSTM notebook logs.

The review records contain fields including:

| Field | Description |
|---|---|
| `text` | Written review submitted by a Yelp user |
| `stars` | Star rating associated with the review |

The experiments use the review text as the model input and derive the binary sentiment label from the star rating.

### Important dataset-size clarification

The original Yelp review JSON is much larger than the subsets used in these experiments. The notebooks apply per-class sampling limits and remove duplicate review texts. Consequently, **the model experiments do not all use the same number of reviews**, and the reported experiment totals must not be described as the full size of the Yelp dataset.

### Dataset counts recorded by each experiment

| Experiment | Negative reviews | Positive reviews | Total after preparation |
|---|---:|---:|---:|
| CNN | 149,729 | 149,860 | 299,589 |
| BiLSTM | 99,829 | 99,941 | 199,770 |
| Bidirectional GRU | 99,826 | 99,936 | 199,762 |
| CNN + BiLSTM | 99,826 | 99,936 | 199,762 |
| CNN + BiLSTM + Attention | 99,913 | 99,949 | 199,862 |
| DistilBERT | 99,926 | 99,946 | 199,872 |

The counts above are the values printed by the respective notebook runs after data preparation. Small differences between experiments arise from their sampling and duplicate-removal pipelines.

---

## Sentiment Label Construction

The notebooks implement the following rating-to-sentiment mapping:

| Yelp star rating | Sentiment | Encoded label |
|---|---|---:|
| 1 star | Negative | 0 |
| 2 stars | Negative | 0 |
| 3 stars | Excluded | — |
| 4 stars | Positive | 1 |
| 5 stars | Positive | 1 |

This approach removes neutral reviews so that the models learn to distinguish clearly negative and clearly positive opinions.

### Data preparation steps

1. Read the Yelp JSON review file in chunks.
2. Select the review text and star-rating columns.
3. Remove records with missing required values.
4. Convert star ratings to numeric values where required.
5. Assign negative labels to 1- and 2-star reviews.
6. Assign positive labels to 4- and 5-star reviews.
7. Exclude 3-star reviews.
8. Collect reviews up to the experiment's per-class limit.
9. Remove duplicate review texts.
10. Shuffle the prepared records.
11. Split the data into training, validation, and testing subsets using stratification.
12. Prepare text inputs using the vectorizer or pretrained tokenizer required by the architecture.

The TensorFlow notebooks use a lowercasing and punctuation-stripping standardization step in their text vectorization pipeline. The DistilBERT notebook uses the pretrained DistilBERT tokenizer with truncation and fixed-length padding.

---

## Data Preparation and Experimental Protocol

### Train, validation, and test split

The TensorFlow and PyTorch notebooks use a two-stage split:

- 80% training data.
- 10% validation data.
- 10% test data.

The split is stratified by the binary label in the notebook code. The validation set is used during model development, while the test set is used for final evaluation.

### Actual split counts

| Model | Training samples | Validation samples | Test samples | Total |
|---|---:|---:|---:|---:|
| CNN | 239,671 | 29,959 | 29,959 | 299,589 |
| BiLSTM | 159,816 | 19,977 | 19,977 | 199,770 |
| Bidirectional GRU | 159,809 | 19,976 | 19,977 | 199,762 |
| CNN + BiLSTM | 159,809 | 19,976 | 19,977 | 199,762 |
| CNN + BiLSTM + Attention | 159,889 | 19,986 | 19,987 | 199,862 |
| DistilBERT | 159,897 | 19,987 | 19,988 | 199,872 |

### Text representation

**TensorFlow models**

- `TextVectorization` converts review text into integer token sequences.
- The vocabulary limit is 30,000 tokens.
- An embedding layer maps tokens to dense 128-dimensional vectors.
- Sequence lengths differ by experiment and are listed in the configuration table.

**DistilBERT**

- Uses `distilbert-base-uncased`.
- Uses the pretrained Hugging Face tokenizer.
- Token sequences are truncated or padded to 160 tokens.
- The pretrained model is adapted for two-class sequence classification.

---

## Deep-Learning Architectures

### 1. Convolutional Neural Network (CNN)

**Notebook:** [1_CNN.ipynb](Code%20Notebooks/1_CNN.ipynb)

The CNN uses one-dimensional convolution to identify local patterns in token embeddings. These patterns can represent sentiment-bearing phrases and combinations of nearby words.

**Recorded architecture:**

1. Review-text input.
2. TextVectorization — sequence length 200.
3. Embedding — vocabulary limit 30,000, embedding dimension 128.
4. Conv1D — 128 filters, kernel size 5, ReLU activation, same padding.
5. GlobalMaxPooling1D.
6. Dense — 128 units.
7. Dropout.
8. Dense output — 1 unit with sigmoid activation.

**Model parameters:** 3,938,689 trainable parameters; 0 non-trainable parameters.

### 2. Bidirectional Long Short-Term Memory (BiLSTM)

**Notebook:** [2_BiLSTM.ipynb](Code%20Notebooks/2_BiLSTM.ipynb)

LSTM networks use gated memory to learn dependencies across a sequence. A bidirectional LSTM processes the review in forward and backward directions, allowing the representation to incorporate context from both sides.

**Recorded architecture:**

1. Review-text input.
2. TextVectorization — sequence length 150.
3. Embedding — vocabulary limit 30,000, embedding dimension 128.
4. Bidirectional LSTM.
5. Dense — 128 units.
6. Dropout.
7. Dense output — 1 unit with sigmoid activation.

The recurrent layer is configured with 64 LSTM units per direction and dropout of 0.2 in the notebook source.

**Model parameters:** 3,955,457 trainable parameters; 0 non-trainable parameters.

### 3. Bidirectional Gated Recurrent Unit (GRU)

**Notebook:** [3_GRU.ipynb](Code%20Notebooks/3_GRU.ipynb)

GRU networks use update and reset gates to model sequential information. The bidirectional configuration processes each review in both directions.

**Recorded architecture:**

1. Review-text input.
2. TextVectorization — sequence length 150.
3. Embedding — vocabulary limit 30,000, embedding dimension 128.
4. SpatialDropout1D.
5. Bidirectional GRU — 64 units per direction.
6. Dense — 128 units.
7. Dropout.
8. Dense output — 1 unit with sigmoid activation.

**Model parameters:** 3,931,137 trainable parameters; 0 non-trainable parameters.

### 4. CNN + Bidirectional LSTM

**Notebook:** [4_CNN+BiLSTM.ipynb](Code%20Notebooks/4_CNN%2BBiLSTM.ipynb)

This hybrid architecture combines two types of feature learning:

- CNN extracts local patterns from the embedding sequence.
- BiLSTM learns contextual and sequential dependencies from the extracted features.

**Recorded architecture components:**

1. Review-text input and TextVectorization.
2. Embedding — 128 dimensions.
3. SpatialDropout1D.
4. Conv1D — 128 filters, kernel size 5.
5. Bidirectional LSTM — 64 units per direction.
6. Dense and dropout layers.
7. Sigmoid sentiment output.

**Model parameters:** 4,037,505 trainable parameters; 0 non-trainable parameters.

### 5. CNN + BiLSTM + Attention

**Notebook:** [5_CNN+BiLSTM+ATTENTION.ipynb](Code%20Notebooks/5_CNN%2BBiLSTM%2BATTENTION.ipynb)

This model extends the CNN + BiLSTM design with an attention operation. Attention combines contextual sequence information with an attention-derived representation before classification.

**Recorded architecture components:**

1. Review-text input and TextVectorization.
2. Embedding — 128 dimensions.
3. SpatialDropout1D — 0.25.
4. Conv1D — 128 filters, kernel size 5.
5. Bidirectional LSTM.
6. Attention layer.
7. Concatenation of the recurrent and attention representations.
8. GlobalMaxPooling1D.
9. Dense — 128 units.
10. Dropout — 0.5.
11. Sigmoid sentiment output.

**Model parameters:** 4,053,890 trainable parameters; 0 non-trainable parameters.

### 6. DistilBERT

**Notebook:** [6_DistilBERT.ipynb](Code%20Notebooks/6_DistilBERT.ipynb)

DistilBERT is a compact transformer model pretrained on large text corpora. Instead of learning all language representations from scratch, this experiment fine-tunes pretrained contextual representations for Yelp sentiment classification.

**Recorded configuration:**

- Pretrained checkpoint: `distilbert-base-uncased`.
- Task: two-class sequence classification.
- Tokenizer: Hugging Face AutoTokenizer.
- Maximum sequence length: 160.
- Padding: fixed-length.
- Truncation: enabled.
- Output labels: Negative (0), Positive (1).
- Optimizer: AdamW.
- Learning rate: 0.00002.
- Weight decay: 0.01.
- Scheduler: linear learning-rate schedule with warmup.
- Training epochs: 3.
- Batch size: 16.

The notebook log records a Tesla T4 GPU with 14.56 GB GPU memory.

---

## Experimental Configuration

| Configuration | CNN | BiLSTM | GRU | CNN + BiLSTM | CNN + BiLSTM + Attention | DistilBERT |
|---|---:|---:|---:|---:|---:|---:|
| Maximum reviews per class | 150,000 | 100,000 | 100,000 | 100,000 | 100,000 | 100,000 |
| Vocabulary limit | 30,000 | 30,000 | 30,000 | 30,000 | 30,000 | Pretrained tokenizer |
| Sequence length | 200 | 150 | 150 | 150 | 150 | 160 |
| Embedding dimension | 128 | 128 | 128 | 128 | 128 | Pretrained |
| Batch size | 128 | 64 | 64 | 64 | 128 | 16 |
| Maximum epochs | 10 | 10 | 10 | 10 | 15 | 3 |
| Optimizer | Adam | Adam | Adam | Adam | Adam | AdamW |
| Learning rate | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00002 |
| Weight decay | Not specified | Not specified | Not specified | Not specified | Not specified | 0.01 |

The maximum epoch count is not necessarily the number of epochs completed. The TensorFlow runs use early stopping and learning-rate reduction callbacks; several runs stop before reaching their configured maximum.

### Training environment recorded in notebooks

- TensorFlow version: 2.21.0 for the TensorFlow experiments.
- GPU devices: two TensorFlow GPU devices were detected in the CNN, BiLSTM, GRU, and attention notebook logs.
- DistilBERT device: CUDA.
- DistilBERT GPU: NVIDIA Tesla T4, 14.56 GB reported memory.
- Dataset environment: Kaggle notebook input mounted at the path listed in the Dataset section.

---

## Training, Validation, and Testing Analysis

A research-based evaluation should report training, validation, and testing accuracy and loss separately. These metrics represent different stages of model development and provide a clearer understanding of model performance and generalization.

- **Training Accuracy and Loss:** Measure the model's performance on training data used for updating model weights.
- **Validation Accuracy and Loss:** Measure performance on unseen validation data and help select the best model checkpoint.
- **Testing Accuracy and Loss:** Measure final model performance on independent test data that is not used for training or model selection.

### Training, Validation, and Testing Accuracy

The following values are taken from the selected training checkpoints and final test evaluations.

| Model | Training Accuracy | Validation Accuracy | Testing Accuracy |
|---|---:|---:|---:|
| CNN | 94.25% | 96.22% | 96.29% |
| BiLSTM | 92.83% | 95.30% | 95.21% |
| Bidirectional GRU | 96.19% | 95.67% | 95.44% |
| CNN + BiLSTM | 96.60% | 95.66% | 95.64% |
| CNN + BiLSTM + Attention | 93.31% | 95.76% | 95.42% |
| DistilBERT | 97.99% | 97.30% | **97.62%** |

### Training, Validation, and Testing Loss

Loss measures the prediction error of a model. Lower loss generally indicates better predictive performance under the selected loss function.

| Model | Training Loss | Validation Loss | Testing Loss |
|---|---:|---:|---:|
| CNN | 0.1467 | 0.1005 | 0.1010 |
| BiLSTM | 0.1846 | 0.1265 | 0.1316 |
| Bidirectional GRU | 0.1068 | 0.1156 | Not reported |
| CNN + BiLSTM | 0.0946 | 0.1180 | Not reported |
| CNN + BiLSTM + Attention | 0.1656 | 0.1121 | 0.1202 |
| DistilBERT | 0.0725 | 0.1030 | **0.088920** |

**Note:** These are selected-checkpoint values, not averages across all epochs. Test loss is marked as "Not reported" where the final notebook evaluation summary does not provide the value. Missing values have not been estimated.

### Generalization Gap Analysis

Generalization gaps help compare performance across training, validation, and testing datasets.

- **Training − Testing Gap:** Training accuracy minus testing accuracy.
- **Validation − Testing Gap:** Validation accuracy minus testing accuracy.

| Model | Training − Testing Gap | Validation − Testing Gap |
|---|---:|---:|
| CNN | -2.04 percentage points | -0.07 percentage points |
| BiLSTM | -2.39 percentage points | +0.09 percentage points |
| Bidirectional GRU | +0.75 percentage points | +0.23 percentage points |
| CNN + BiLSTM | +0.96 percentage points | +0.02 percentage points |
| CNN + BiLSTM + Attention | -2.11 percentage points | +0.34 percentage points |
| DistilBERT | +0.37 percentage points | -0.32 percentage points |

A positive training-testing gap indicates that training accuracy is higher than testing accuracy. A negative gap indicates that testing accuracy is higher than the recorded training accuracy.

Training accuracy can be lower than validation or testing accuracy because training metrics are accumulated while model weights are changing, and training-time regularization techniques such as dropout may behave differently during evaluation.

### Training Loss and Validation Loss Analysis

| Model | Training Loss | Validation Loss | Observed Behaviour |
|---|---:|---:|---|
| CNN | 0.1467 | 0.1005 | Best validation loss recorded in epoch 1; later validation loss increased. |
| BiLSTM | 0.1846 | 0.1265 | Best checkpoint recorded in epoch 1; later validation performance did not improve. |
| Bidirectional GRU | 0.1068 | 0.1156 | Validation loss increased to 0.1851 by epoch 5. |
| CNN + BiLSTM | 0.0946 | 0.1180 | Training loss decreased while validation loss increased to 0.1922 by epoch 5. |
| CNN + BiLSTM + Attention | 0.1656 | 0.1121 | Best checkpoint selected using validation AUC of 0.99204; validation loss later increased to 0.1737. |
| DistilBERT | 0.0725 | 0.1030 | Training loss continued decreasing, while validation loss increased after epoch 2. |

### Overfitting Analysis

Overfitting occurs when a model learns the training data very well but its ability to generalize to unseen data stops improving or deteriorates.

**CNN:**
- The best validation loss was 0.1005 in epoch 1.
- Validation loss increased in subsequent epochs.
- Early stopping restored the best checkpoint.

**BiLSTM:**
- The best validation loss was 0.1265 in epoch 1.
- Later validation performance did not improve.
- Early stopping restored epoch 1.

**Bidirectional GRU:**
- Training loss was 0.1068 at the selected checkpoint.
- Validation loss later increased to 0.1851 by epoch 5.
- This indicates overfitting during later training.

**CNN + BiLSTM:**
- Training loss decreased to 0.0946.
- Validation loss increased to 0.1180 at the selected checkpoint and later reached 0.1922.
- The difference between training and validation behaviour indicates overfitting.
- Early stopping restored epoch 2.

**CNN + BiLSTM + Attention:**
- The selected checkpoint achieved validation AUC of 0.99204.
- Validation loss later increased to 0.1737.
- The best-AUC checkpoint was restored.

**DistilBERT:**
- Training loss across epochs: 0.1462, 0.0725, and 0.0372.
- Validation loss across epochs: 0.0938, 0.1030, and 0.1293.
- Validation accuracy across epochs: 96.93%, 97.30%, and 97.26%.
- Epoch 2 achieved the highest validation accuracy and was selected.
- The increasing validation loss in epoch 3, despite decreasing training loss, indicates overfitting.

### Detailed Evaluation and Comparative Analysis

**1. CNN**

CNN achieved 96.29% testing accuracy and 0.962978 F1-score. Its convolutional layers effectively identify local textual patterns and sentiment-bearing phrases. The testing accuracy was slightly higher than validation accuracy, indicating consistent performance across the two evaluation subsets.

**2. BiLSTM**

BiLSTM achieved 95.21% testing accuracy and 0.952338 F1-score. Its bidirectional recurrent structure captures contextual dependencies from both directions. However, its testing performance was lower than CNN and DistilBERT in the current experiments.

**3. Bidirectional GRU**

GRU achieved 95.44% testing accuracy and 0.9543 F1-score. Its gated recurrent structure learns sequential dependencies while using a different recurrent mechanism from LSTM. The increase in validation loss during later epochs suggests that additional training did not improve generalization.

**4. CNN + BiLSTM**

The hybrid CNN + BiLSTM model achieved 95.64% testing accuracy, 0.9679 precision, and 0.9559 F1-score. It combines local feature extraction with bidirectional contextual learning. However, the increasing validation loss indicates that the model began overfitting during later epochs.

**5. CNN + BiLSTM + Attention**

The attention-based model achieved 95.42% testing accuracy, 0.968384 recall, and 0.954866 F1-score. Its attention mechanism provides an additional way to combine contextual information. It achieved the highest reported recall among the six experiments, indicating strong identification of positive examples under the reported classification setup.

**6. DistilBERT**

DistilBERT achieved the strongest overall reported testing performance, with 97.62% accuracy, 0.979162 precision, 0.973187 recall, 0.976165 F1-score, and 0.996670 ROC-AUC. Its pretrained transformer representations provide contextual information learned from large-scale text pretraining. Epoch 2 was selected because it achieved the highest validation accuracy.

### Overall Research Findings

1. **Highest Testing Accuracy:** DistilBERT achieved 97.62%, the highest reported testing accuracy among the six experiments.
2. **Highest F1-Score:** DistilBERT achieved 0.976165, demonstrating the strongest reported balance between precision and recall.
3. **Highest ROC-AUC:** DistilBERT achieved 0.996670, indicating strong separation between negative and positive sentiment classes.
4. **Highest Precision Among Non-Transformer Models:** CNN + BiLSTM achieved 0.9679 precision.
5. **Highest Recall:** CNN + BiLSTM + Attention achieved 0.968384 recall.
6. **Overfitting Observation:** GRU and CNN + BiLSTM showed increasing training performance while validation loss increased during later epochs.
7. **Checkpoint Selection:** Early stopping and best-checkpoint restoration helped retain models from epochs with better validation performance.
8. **Generalization:** DistilBERT showed a relatively small training-testing accuracy gap of 0.37 percentage points and a validation-testing gap of -0.32 percentage points.

### Research Conclusion

The experiments demonstrate that different deep-learning architectures can effectively classify positive and negative Yelp reviews. CNN provides strong local feature extraction, recurrent models capture sequential dependencies, hybrid models combine convolutional and recurrent learning, and attention adds a mechanism for combining contextual information.

Among the six reported experiments, **DistilBERT achieved the strongest overall testing performance**, with 97.62% accuracy, 97.62% F1-score, and 0.996670 ROC-AUC.

However, the experiments use different prepared dataset sizes and independently generated data splits. Therefore, these results should be interpreted as a comparison of the current experimental runs rather than a fully controlled architecture benchmark. A scientifically stronger comparison requires all models to use the same dataset, identical train-validation-test partitions, fixed random seeds, and repeated runs.

The observed differences between training and validation loss also highlight the importance of early stopping, checkpoint selection, and generalization analysis in deep-learning research.

---

## Results and Model Comparison

The following values are the final test metrics printed by each notebook. Values are shown at the precision available in the experiment output.

| Model | Test samples | Accuracy | Precision | Recall | F1-score | ROC-AUC | Test loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | 29,959 | 0.962916 | 0.961792 | 0.964167 | 0.962978 | 0.993618 | 0.1010 |
| BiLSTM | 19,977 | 0.952095 | 0.948042 | 0.956674 | 0.952338 | 0.989192 | 0.1316 |
| Bidirectional GRU | 19,977 | 0.9544 | 0.9573 | 0.9513 | 0.9543 | 0.9907 | Not reported in final summary |
| CNN + BiLSTM | 19,977 | 0.9564 | 0.9679 | 0.9442 | 0.9559 | 0.9919 | Not reported in final summary |
| CNN + BiLSTM + Attention | 19,987 | 0.954220 | 0.941720 | 0.968384 | 0.954866 | 0.991205 | 0.1202 |
| DistilBERT | 19,988 | **0.976236** | **0.979162** | 0.973187 | **0.976165** | **0.996670** | **0.088920** |

### Main observations from the recorded runs

- **DistilBERT achieved the highest recorded test accuracy (97.6236%)**, F1-score (97.6165%), and ROC-AUC (0.996670) among these six experiment outputs.
- CNN achieved 96.2916% test accuracy on its larger 29,959-example test set.
- CNN + BiLSTM achieved 96.79% precision, the highest precision among the five non-transformer experiments in the reported summaries.
- CNN + BiLSTM + Attention achieved 96.8384% recall, the highest recall among the six reported runs.
- The GRU and CNN + BiLSTM experiments both used 199,762 prepared reviews and 19,977 test examples.
- The attention experiment used 19,987 test examples, while DistilBERT used 19,988.

**Interpretation:** The current DistilBERT run provides the strongest overall recorded result. However, the CNN run used a larger sample and a different test set, and the remaining experiments also have slightly different prepared datasets. A definitive scientific ranking requires retraining and evaluating all architectures on one identical, fixed, stratified dataset split.

---

## Class-wise Evaluation

The classification reports below preserve the precision, recall, F1-score, and support values saved in the repository.

### CNN

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.9640 | 0.9617 | 0.9629 | 14,973 |
| Positive | 0.9618 | 0.9642 | 0.9630 | 14,986 |
| Accuracy | — | — | 0.9629 | 29,959 |
| Macro average | 0.9629 | 0.9629 | 0.9629 | 29,959 |
| Weighted average | 0.9629 | 0.9629 | 0.9629 | 29,959 |

### BiLSTM

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.9562 | 0.9475 | 0.9518 | 9,983 |
| Positive | 0.9480 | 0.9567 | 0.9523 | 9,994 |
| Accuracy | — | — | 0.9521 | 19,977 |
| Macro average | 0.9521 | 0.9521 | 0.9521 | 19,977 |
| Weighted average | 0.9521 | 0.9521 | 0.9521 | 19,977 |

### Bidirectional GRU

The saved classification report records the following values rounded to two decimal places.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.95 | 0.96 | 0.95 | 9,983 |
| Positive | 0.96 | 0.95 | 0.95 | 9,994 |
| Accuracy | — | — | 0.95 | 19,977 |
| Macro average | 0.95 | 0.95 | 0.95 | 19,977 |
| Weighted average | 0.95 | 0.95 | 0.95 | 19,977 |

### CNN + BiLSTM

The saved classification report records the following values rounded to two decimal places.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.95 | 0.97 | 0.96 | 9,983 |
| Positive | 0.97 | 0.94 | 0.96 | 9,994 |
| Accuracy | — | — | 0.96 | 19,977 |
| Macro average | 0.96 | 0.96 | 0.96 | 19,977 |
| Weighted average | 0.96 | 0.96 | 0.96 | 19,977 |

### CNN + BiLSTM + Attention

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.9675 | 0.9401 | 0.9536 | 9,992 |
| Positive | 0.9417 | 0.9684 | 0.9549 | 9,995 |
| Accuracy | — | — | 0.9542 | 19,987 |
| Macro average | 0.9546 | 0.9542 | 0.9542 | 19,987 |
| Weighted average | 0.9546 | 0.9542 | 0.9542 | 19,987 |

### DistilBERT

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.9733 | 0.9793 | 0.9763 | 9,993 |
| Positive | 0.9792 | 0.9732 | 0.9762 | 9,995 |
| Accuracy | — | — | 0.9762 | 19,988 |
| Macro average | 0.9763 | 0.9762 | 0.9763 | 19,988 |
| Weighted average | 0.9763 | 0.9762 | 0.9763 | 19,988 |

---

## Training Observations

The notebook logs show the following training behaviour:

- **CNN:** the best validation loss was 0.10052 in epoch 1. Validation loss increased in subsequent epochs, and early stopping restored the best epoch's weights.
- **BiLSTM:** the best validation loss was 0.12648 in epoch 1. The run reduced the learning rate and stopped early, restoring the best weights.
- **GRU:** validation accuracy reached 0.9573 in the recorded epoch 4 output; validation loss subsequently increased, and the run stopped early.
- **CNN + BiLSTM:** validation accuracy reached 0.9566 in epochs 2 and 3. Training continued to epoch 5 before early stopping.
- **CNN + BiLSTM + Attention:** validation AUC was highest at 0.99204 in epoch 1. Later validation AUC values did not improve, and early stopping restored the best checkpoint.
- **DistilBERT:** validation accuracy was 0.9693, 0.9730, and 0.9726 across epochs 1, 2, and 3. The best checkpoint was saved during epoch 2.

These observations illustrate why training accuracy alone is not sufficient: validation performance is needed to monitor generalization and detect overfitting.

---

## Prediction Examples

The notebooks demonstrate predictions on example reviews such as:

| Example review | Expected / demonstrated sentiment |
|---|---|
| “The food was delicious and the service was excellent.” | Positive |
| “The staff was rude and the food was terrible.” | Negative |
| “The experience was wonderful. I would definitely visit again.” | Positive |
| “The restaurant was dirty and the food was cold.” | Negative |
| “Amazing customer service and great quality food.” | Positive |

The notebook outputs also display predicted positive probabilities. For example:

- CNN: the first positive example received a positive probability of 0.9994; the rude-staff negative example received a negative probability of 0.9999.
- BiLSTM: the first positive example received 0.9953 positive probability; the negative example received 0.9974 negative probability.
- CNN + BiLSTM + Attention: the first positive example received 0.995291 positive probability; the negative example received 0.000097 positive probability.
- DistilBERT: the first positive example received 0.999856 positive probability; the negative example received 0.000541 positive probability.

These are illustrative examples from the notebooks, not a substitute for evaluation over the complete test sets.

---

## Visualizations and Saved Artifacts

The notebooks generate visual diagnostics and evaluation outputs. The figure outputs are embedded in the notebook execution results; open the corresponding notebook to inspect the plots.

| Model | Notebook | Reported visualizations / artifacts |
|---|---|---|
| CNN | [Open CNN notebook](Code%20Notebooks/1_CNN.ipynb) | Sentiment distribution, training/validation graphs, confusion matrix, ROC curve |
| BiLSTM | [Open BiLSTM notebook](Code%20Notebooks/2_BiLSTM.ipynb) | Sentiment distribution, training/validation graphs, confusion matrix, ROC curve |
| GRU | [Open GRU notebook](Code%20Notebooks/3_GRU.ipynb) | Training/validation curves, confusion matrix, ROC curve |
| CNN + BiLSTM | [Open CNN + BiLSTM notebook](Code%20Notebooks/4_CNN%2BBiLSTM.ipynb) | Training/validation curves, confusion matrix, ROC curve |
| CNN + BiLSTM + Attention | [Open attention notebook](Code%20Notebooks/5_CNN%2BBiLSTM%2BATTENTION.ipynb) | Training/validation curves, confusion matrix, ROC curve |
| DistilBERT | [Open DistilBERT notebook](Code%20Notebooks/6_DistilBERT.ipynb) | Training curves, confusion matrix, ROC curve |

### Output files recorded by the experiments

Depending on the model, the output directories contain:

- `classification_report.txt`
- `evaluation_metrics.csv`
- `training_history.csv`
- `sample_predictions.csv`
- `test_predictions.csv`
- `confusion_matrix.png`
- `roc_curve.png`
- `training_validation_curves.png` or model-specific training graph names
- Saved Keras model files or the fine-tuned DistilBERT model and tokenizer files

The CNN and BiLSTM notebooks also report a sentiment-distribution plot. The CNN notebook log lists a 45.57 MB saved Keras model, while the BiLSTM notebook log lists a 45.77 MB saved Keras model.

The repository uses Git LFS for selected large files. If a file opens as a small pointer rather than its full content, install and configure Git LFS before cloning or downloading the actual artifact.

---

## Repository Structure

The repository is organized into experiment notebooks and model-specific results.

```text
Sentiment-Analysis-On-Yelp-Dataset-Using-Deep-Learning/
│
├── Code Notebooks/
│   ├── 1_CNN.ipynb
│   ├── 2_BiLSTM.ipynb
│   ├── 3_GRU.ipynb
│   ├── 4_CNN+BiLSTM.ipynb
│   ├── 5_CNN+BiLSTM+ATTENTION.ipynb
│   └── 6_DistilBERT.ipynb
│
├── Results/
│   ├── 1_CNN/
│   │   ├── classification_report.txt
│   │   ├── training_history.csv
│   │   ├── yelp_cnn_results.csv
│   │   └── saved CNN models
│   │
│   ├── 2_BiLSTM/
│   │   ├── bilstm_classification_report.txt
│   │   ├── bilstm_training_history.csv
│   │   ├── yelp_bilstm_results.csv
│   │   └── saved BiLSTM models
│   │
│   ├── 3_GRU/
│   │   └── GRU_Results/
│   │       ├── classification_report.txt
│   │       ├── evaluation_metrics.csv
│   │       ├── training_history.csv
│   │       ├── sample_predictions.csv
│   │       ├── test_predictions.csv
│   │       └── saved GRU models
│   │
│   ├── 4_CNN+BiLSTM/
│   │   └── CNN_BiLSTM_Results/
│   │       ├── classification_report.txt
│   │       ├── evaluation_metrics.csv
│   │       ├── training_history.csv
│   │       ├── sample_predictions.csv
│   │       ├── test_predictions.csv
│   │       └── saved hybrid models
│   │
│   ├── 5_CNN+BiLSTM+ATTENTION/
│   │   └── CNN_BiLSTM_Attention_Results/
│   │       ├── classification_report.txt
│   │       ├── evaluation_metrics.csv
│   │       ├── training_history.csv
│   │       ├── sample_predictions.csv
│   │       ├── test_predictions.csv
│   │       └── saved attention models
│   │
│   └── 6_DistilBERT/
│       └── DistilBERT_Yelp_Results/
│           ├── classification_report.txt
│           ├── evaluation_metrics.csv
│           ├── training_history.csv
│           ├── sample_predictions.csv
│           ├── test_predictions.csv
│           ├── best_distilbert_model/
│           └── Yelp_DistilBERT_Final_Model/
│
├── .gitattributes
└── README.md
```

This is a documentation-level view of the tracked project organization; generated notebook working-directory files may not all be committed to the repository.

---

## Technology Stack

| Area | Tools and libraries |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| NLP preprocessing | TensorFlow TextVectorization, Hugging Face Tokenizers |
| Deep learning | TensorFlow, Keras, PyTorch |
| Architectures | CNN, BiLSTM, GRU, Attention, DistilBERT |
| Pretrained model | Hugging Face Transformers — DistilBERT |
| Model evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Training environment | Kaggle Notebooks with GPU acceleration |
| Version control | Git, GitHub, Git LFS |

---

## Running the Experiments

The notebooks were developed for a Kaggle GPU environment with the Yelp dataset attached as an input.

1. Open the repository.
2. Enter the **Code Notebooks** directory.
3. Open the notebook for the model you want to reproduce.
4. Attach the Yelp dataset to the Kaggle notebook.
5. Confirm that the dataset path in the notebook matches the mounted input path.
6. Select a GPU accelerator.
7. Run the notebook cells in order.
8. Review the training logs, classification report, evaluation metrics, predictions, and plots.
9. Save or download the generated model and result artifacts.

### Core dependencies

The experiments use the following Python packages:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn tensorflow torch transformers
```

The TensorFlow notebooks record TensorFlow 2.21.0. For reproducibility, use compatible library versions and the same accelerator/runtime configuration as the original notebook runs.

### Git LFS

The repository tracks selected model and result artifacts with Git LFS. Install Git LFS before cloning if you need the actual large files:

```bash
git lfs install
git clone https://github.com/Pavanateja2007-aiml/Sentiment-Analysis-On-Yelp-Dataset-Using-Deep-Learning.git
```

---

## Research Limitations and Future Work

The current results provide a useful initial comparison, but several experimental controls should be strengthened before drawing definitive research conclusions.

### Current limitations

1. **Different sample sizes:** CNN uses 299,589 prepared reviews, while the other experiments use approximately 199,762–199,872.
2. **Different test sets:** the reported test supports and dataset compositions differ between experiments.
3. **Sampling differences:** the notebooks use different collection and balancing procedures, including per-class caps and duplicate removal.
4. **Different sequence lengths and batch sizes:** model configurations are not identical.
5. **Single reported runs:** the current results do not establish performance stability across multiple random seeds.
6. **Binary sentiment only:** 3-star neutral reviews are excluded, so the current models do not solve three-class sentiment classification.
7. **Domain and rating dependence:** star ratings are used as proxy labels; a rating does not always perfectly represent the sentiment expressed in the written review.
8. **No statistical significance analysis:** repeated runs, confidence intervals, and paired statistical tests are not yet reported.

### Recommended next research steps

- Create one fixed, deduplicated, balanced dataset and one shared stratified train/validation/test split.
- Train all six architectures on exactly the same partitions.
- Record and fix random seeds for Python, NumPy, TensorFlow, and PyTorch.
- Run each experiment multiple times and report mean and standard deviation.
- Compare confusion matrices and class-wise errors using the same test examples.
- Add precision-recall curves and calibration analysis.
- Investigate false positives, false negatives, negation, sarcasm, mixed opinions, and domain-specific language.
- Extend the task to three-class sentiment classification by including neutral reviews.
- Evaluate generalization on a separate dataset or time-based split.
- Measure training time, inference latency, memory use, and model size alongside predictive performance.

These steps would make the comparison more rigorous and suitable for a stronger research evaluation.

---

## References and Dataset Attribution

- **Yelp Open Dataset:** [https://www.yelp.com/dataset](https://www.yelp.com/dataset)
- **Yelp Dataset Challenge / Dataset information:** [https://www.yelp.com/dataset/documentation/main](https://www.yelp.com/dataset/documentation/main)
- **DistilBERT paper:** Sanh et al., *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter* (2019). [https://arxiv.org/abs/1910.01108](https://arxiv.org/abs/1910.01108)
- **Hugging Face DistilBERT checkpoint:** [https://huggingface.co/distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased)

Dataset ownership and original review content remain with their respective providers and contributors. This repository is an independent research and educational implementation.

---

## Author and Project Repository

**Author:** Vemuri Venkata Satya Markandeya Pavanateja

**GitHub:** [Pavanateja2007-aiml](https://github.com/Pavanateja2007-aiml)

**Repository:** [Sentiment Analysis on Yelp Dataset Using Deep Learning](https://github.com/Pavanateja2007-aiml/Sentiment-Analysis-On-Yelp-Dataset-Using-Deep-Learning)

---

*This repository documents an experimental deep-learning study. Reported metrics describe the saved runs and should be interpreted in light of the dataset and evaluation differences explained above.*
