
import matplotlib.pyplot as plt
import keras
from keras import layers
import numpy as np
from tensorflow.python.keras.callbacks import ModelCheckpoint
import tensorflow as tf





X_train = np.load('X_train.npy')
X_train = X_train[0:9000]
X_test = np.load('X_test.npy')
X_test = X_test[0:9000]

X_train = np.reshape(X_train, (len(X_train), 20, 20, 1))
X_test = np.reshape(X_test, (len(X_test), 20, 20, 1))

input_img = keras.Input(shape=(20, 20, 1))

x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(input_img)
x = layers.MaxPooling2D((2, 2), padding='same')(x)
x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = layers.MaxPooling2D((2, 2), padding='same')(x)
x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
encoded = layers.MaxPooling2D((2, 2), padding='same')(x)

# at this point the representation is (4, 4, 8) i.e. 128-dimensional

x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(encoded)
x = layers.UpSampling2D((2, 2))(x)
x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = layers.UpSampling2D((2, 2))(x)
x = layers.Conv2D(128, (3, 3), activation='relu')(x)
x = layers.UpSampling2D((2, 2))(x)
decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)

autoencoder = keras.Model(input_img, decoded)
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# set a valid path for your system to record model checkpoints
checkpointer = ModelCheckpoint(filepath='/Users/tommasocolafiglio/Desktop/Automi_Cellulari/checkpoint_note'
                                        '/checkpoint.h5',
                               verbose=1,
                               save_best_only=True)

callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                            patience=20,
                                            mode='auto',
                                            verbose=1)

from keras.callbacks import TensorBoard

autoencoder.fit(X_train, X_train,
                epochs=100000,
                batch_size=128,
                shuffle=True,
                validation_data=(X_test, X_test),
                callbacks=[checkpointer, callback])

# load optimal weights
autoencoder.load_weights('/Users/tommasocolafiglio/Desktop/Automi_Cellulari/checkpoint_note'
                         '/checkpoint.h5')
autoencoder.save('/Users/tommasocolafiglio/Desktop/Automi_Cellulari/model.h5')

decoded_imgs = autoencoder.predict(X_test)

n = 20
plt.figure(figsize=(20, 4))
for i in range(1, n + 1):
    # Display original
    ax = plt.subplot(2, n, i)
    plt.imshow(X_test[i].reshape(20, 20))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Display reconstruction
    ax = plt.subplot(2, n, i + n)
    plt.imshow(decoded_imgs[i].reshape(20, 20))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()

#### get features
encoder = keras.Model(input_img, encoded)
encoded_feat_train = encoder.predict(X_train)
encoded_feat_test = encoder.predict(X_test)