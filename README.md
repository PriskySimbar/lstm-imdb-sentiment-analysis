# Movie Review Sentiment Analysis using LSTM

**Author:** Prisky Jofan Simbar  
**Student ID (NIM):** 2802443041

## 1. Introduction

Movie review platforms receive large numbers of reviews, making it difficult to read and classify them manually. Sentiment analysis helps automate this process by identifying whether a review expresses a positive or negative opinion.

This project implements a Long Short-Term Memory (LSTM) network using TensorFlow and Keras. LSTM is a type of recurrent neural network that processes sequential information. It is suitable for text classification because the meaning of a sentence often depends on word order and context.

## 2. Case Description

The task is binary sentiment classification. The model receives an English movie review represented as a sequence of word indices and predicts whether its sentiment is positive or negative. For example, a review expressing satisfaction with a movie should be classified as positive, while a review expressing disappointment should be classified as negative.

The model returns a value between 0 and 1 using a sigmoid activation function. A value of at least 0.5 is classified as positive; otherwise, the review is classified as negative.

This approach could be used to summarize customer feedback and help review platforms identify general audience sentiment without reading every review individually.

## 3. Data Description

The project uses the IMDb Large Movie Review Dataset, available through Keras. The labeled dataset contains 50,000 English reviews: 25,000 in the original training split and 25,000 in the original test split. The experiment uses a smaller subset to reduce computation time.

| Item | Description |
| --- | --- |
| Original labeled dataset | 50,000 reviews |
| Selected training and validation samples | 12,000 |
| Actual training samples | 9,600 |
| Validation samples | 2,400 |
| Test samples | 5,000 |
| Vocabulary size | 10,000 word indices |
| Sequence length | 120 indices |
| Negative label | 0 |
| Positive label | 1 |

Keras provides the reviews as integer sequences. Reviews shorter than 120 indices are padded with zeros at the end, while longer reviews are truncated from the beginning. This keeps the last 120 indices of long reviews. The embedding layer masks padded zeros so they do not contribute as ordinary words.

Sources: [Stanford IMDb dataset](https://ai.stanford.edu/~amaas/data/sentiment/) and [Keras IMDb example](https://keras.io/examples/nlp/bidirectional_lstm_imdb/).

## 4. Performance Analysis

The model was trained for three epochs using the Adam optimizer, binary cross-entropy loss, and a batch size of 128. The following values are taken from the saved execution outputs of the project notebook.

| Epoch | Training accuracy | Validation accuracy | Training loss | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 65.18% | 78.54% | 0.6301 | 0.4849 |
| 2 | 85.23% | 83.21% | 0.3578 | 0.4203 |
| 3 | 91.55% | 84.29% | 0.2318 | 0.3833 |

![Training and validation accuracy](accuracy.png)

The training and validation accuracy increased over the three epochs, while both losses decreased. At epoch 3, the training accuracy was higher than the validation accuracy by 7.26 percentage points. This suggests a generalization gap, although validation performance was still improving, so the results alone do not establish that the model had begun to overfit.

### Test results

| Metric | Result |
| --- | ---: |
| Test accuracy | 83.48% |
| Test loss | 0.3996 |
| Majority-class baseline accuracy | 51.42% |
| Improvement over baseline | 32.06 percentage points |
| Correct test predictions | 4,174 of 5,000 |

The test result shows that the LSTM learned useful sentiment patterns rather than simply predicting the most frequent class. The test accuracy is close to the final validation accuracy, indicating that the model performs reasonably well on unseen reviews from this dataset.

### Sample predictions

| Review | Predicted | Actual | Positive probability |
| --- | --- | --- | ---: |
| 1 | Negative | Negative | 0.10 |
| 2 | Positive | Positive | 0.98 |
| 3 | Positive | Positive | 0.96 |
| 4 | Positive | Negative | 0.56 |
| 5 | Positive | Positive | 0.99 |

The model correctly classified four of the first five test reviews. Review 4 was misclassified with a positive probability of 0.56, which was close to the decision threshold. This small example illustrates that sentiment is not always easy to determine. The 5,000-review test result is a more useful measure of overall performance.

The experiment has limitations: it uses only part of the available dataset, shortens longer reviews, and trains for only three epochs. It also reports accuracy and loss rather than precision, recall, or F1-score. Future improvements could include more training data, longer sequences, early stopping, and a more detailed evaluation of classification errors.

## 5. Coding

### Tools

Python, TensorFlow/Keras, NumPy, Matplotlib, and Google Colab.

### Model architecture

```text
Review sequence (120 indices)
           |
Embedding (32 dimensions)
           |
       LSTM (32 units)
           |
       Dense (sigmoid)
           |
    Positive / Negative
```

The model has 328,353 trainable parameters. The embedding layer converts word indices into vectors, the LSTM learns sequential relationships, and the dense layer produces the sentiment prediction.

### Core implementation

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense

tf.keras.utils.set_random_seed(42)

vocab_size = 10000
max_length = 120

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=vocab_size)
x_train, y_train = x_train[:12000], y_train[:12000]
x_test, y_test = x_test[:5000], y_test[:5000]

print('Training and validation samples:', len(x_train))
print('Test samples:', len(x_test))

x_train = pad_sequences(x_train, maxlen=max_length, padding='post', truncating='pre')
x_test = pad_sequences(x_test, maxlen=max_length, padding='post', truncating='pre')

print('Training shape:', x_train.shape)
print('Testing shape:', x_test.shape)

model = Sequential([
    Input(shape=(max_length,), dtype='int32'),
    Embedding(vocab_size, 32, mask_zero=True),
    LSTM(32),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])
model.summary()

history = model.fit(x_train, y_train,
                    epochs=3,
                    batch_size=128,
                    validation_split=0.2)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f'Test loss: {loss:.4f}')
print(f'Test accuracy: {accuracy * 100:.2f}%')

baseline = max(np.mean(y_test == 0), np.mean(y_test == 1))
print(f'Majority-class baseline: {baseline * 100:.2f}%')
```

### Project files

| File | Purpose |
| --- | --- |
| [LSTM_IMDB.ipynb](LSTM_IMDB.ipynb) | Full Google Colab notebook, including saved training outputs and predictions |
| [main.py](main.py) | Complete Python implementation extracted from the notebook |
| [accuracy.png](accuracy.png) | Original accuracy plot from the notebook |
| [requirements.txt](requirements.txt) | Python dependencies for local execution |

### How to run

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `LSTM_IMDB.ipynb` using File > Upload notebook.
3. Select a GPU runtime if available.
4. Select Runtime > Run all. The IMDb dataset is downloaded automatically.

Alternatively, run locally with Python:

```bash
pip install -r requirements.txt
python main.py
```

The saved notebook contains the original experiment results. New runs may produce slightly different results depending on the TensorFlow version and runtime environment.
