import tensorflow as tf
from tensorflow import keras
import numpy as np
# 데이터
X = np.array([1, 2, 3, 4, 5, 6])
y = np.array([8, 11, 14, 17, 20, 23])
# 모델 만들기
model = keras.Sequential([
    keras.layers.Dense(1, input_shape=[1]),
])
# 모델 컴파일
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.1), loss='mse')
# 학습
model.fit(X, y, epochs=500)
# 예측
print(model.predict(np.array([7])))
