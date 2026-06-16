import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf

X = np.random.randn(100, 10)
Y = np.random.randint(0, 2, size=(100,))

model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(2, activation='softmax')
])

try:
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=[tf.keras.metrics.AUC(curve='PR', name='pr_auc')]
    )
    model.fit(X, Y, epochs=1, verbose=0)
    print("SUCCESS: AUC works with sparse_categorical_crossentropy")
except Exception as e:
    print("ERROR:", e)
