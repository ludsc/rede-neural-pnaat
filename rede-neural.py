#pip install tensorflow
#pip install numpy
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Carregar o dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalizar os valores (0-255 → 0-1)
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

# Achatar as imagens (28x28 → 784)
x_train = x_train.reshape((x_train.shape[0], 28 * 28))
x_test = x_test.reshape((x_test.shape[0], 28 * 28))

# Definindo o modelo MLP
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),  # Camada oculta
    layers.Dense(10, activation='softmax')  # Camada de saída
])

# Compilar o modelo
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Treinar o modelo
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

# Avaliar o modelo
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Acurácia no teste: {test_acc:.2%}")

# Fazer previsões
predictions = model.predict(x_test[:5])

print("Classes previstas:", np.argmax(predictions, axis=1))
print("Classes reais:", y_test[:5])
