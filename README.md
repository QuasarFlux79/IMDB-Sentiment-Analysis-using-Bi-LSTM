# Bidirectional LSTM Text Classification System

An end-to-end Natural Language Processing (NLP) pipeline built to automate sentiment analysis and sequence classification on massive textual datasets.

## 🚀 Key Features
* **Advanced Bi-LSTM Topology:** Engineered a stacked Bidirectional Recurrent Neural Network (RNN) using Keras meta-layer wrappers to capture token context from both past and future time steps simultaneously.
* **Transfer Learning Integration:** Integrated pre-trained Stanford GloVe word embeddings ($30,000 \times 100$ dimensional matrix) to jumpstart training convergence and capture deep semantic word relationships.
* **Overfitting Control:** Optimized the training pipeline across 20 epochs using the Adam optimizer, binary cross-entropy loss, and aggressive Dropout (0.4) regularization to eliminate vanishing gradients.
* **Comprehensive Metrics evaluation:** Leveraged Scikit-Learn to evaluate model metrics, achieving an **88.84% validation accuracy** alongside detailed confusion matrices and classification reports.

## 🛠️ Tech Stack & Libraries
* **Deep Learning Framework:** TensorFlow, Keras
* **Embeddings & NLP:** Stanford GloVe, NLTK
* **Data Processing & Analytics:** NumPy, Pandas, Scikit-Learn
* **Visualization:** Matplotlib, Seaborn

## 📊 Performance Benchmark
*Epoch logs and model weights are serialized for production deployment.*
