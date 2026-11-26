# 3. Import libraries and load the dataset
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

# 4. Data preprocessing
x_train = pad_sequences(x_train, maxlen=max_length, padding='post', truncating='pre')
x_test = pad_sequences(x_test, maxlen=max_length, padding='post', truncating='pre')

print('Training shape:', x_train.shape)
print('Testing shape:', x_test.shape)

# 5. Build the LSTM model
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

# 6. Train the model
history = model.fit(x_train, y_train,
                    epochs=3,
                    batch_size=128,
                    validation_split=0.2)

# 7. Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f'Test loss: {loss:.4f}')
print(f'Test accuracy: {accuracy * 100:.2f}%')

baseline = max(np.mean(y_test == 0), np.mean(y_test == 1))
print(f'Majority-class baseline: {baseline * 100:.2f}%')

# 8. Training accuracy graph
epochs = range(1, len(history.history['accuracy']) + 1)
plt.figure(figsize=(7, 4))
plt.plot(epochs, history.history['accuracy'], marker='o', label='Training')
plt.plot(epochs, history.history['val_accuracy'], marker='o', label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.xticks(list(epochs))
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# 9. Predict sentiment for actual test reviews
word_index = imdb.get_word_index()
reverse_index = {index + 3: word for word, index in word_index.items()}
reverse_index.update({0: '', 1: '', 2: '?'})

probabilities = model.predict(x_test[:5], verbose=0).ravel()
for i, probability in enumerate(probabilities):
    review = ' '.join(reverse_index.get(int(w), '?') for w in x_test[i] if w > 1)
    predicted = 'Positive' if probability >= 0.5 else 'Negative'
    actual = 'Positive' if y_test[i] == 1 else 'Negative'
    print(f'Review {i + 1}: {review[:250]}...')
    print(f'Predicted: {predicted} | Actual: {actual}')
    print(f'Positive probability: {probability:.2f}\n')

# 10. Conclusion
print(f'The LSTM achieved {accuracy * 100:.2f}% accuracy on {len(y_test)} unseen test reviews.')
if accuracy > baseline:
    print('The model performed better than the majority-class baseline.')
else:
    print('The model did not outperform the majority-class baseline.')
