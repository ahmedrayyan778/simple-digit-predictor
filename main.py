

# mnist_classifier.py

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize the data
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build the neural network model
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(x_train, y_train, epochs=5)

# Evaluate the model on test data
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\n✅ Test accuracy: {test_acc:.4f}\n")

# Make predictions on the test set
predictions = model.predict(x_test)

# Show first 10 test images with actual and predicted labels
for i in range(10):
    plt.imshow(x_test[i], cmap=plt.cm.binary)
    plt.title(f"Actual: {y_test[i]} | Predicted: {predictions[i].argmax()}")
    plt.axis('off')
    plt.show()