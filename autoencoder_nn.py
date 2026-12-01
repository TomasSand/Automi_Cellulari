
import keras
from keras import layers
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np
from pythonosc import udp_client
import tensorflow as tf

def autoencode(cellular_automaton_, n_epochs):
    # Autoencoder
    input_shape = 1000
    encoding_dim = 16  # 32 floats -> compression of factor 24.5, assuming the input is 784 floats

    # This is our input image
    input_img = keras.Input(shape=(input_shape,))
    # "encoded" is the encoded representation of the input
    encoded = layers.Dense(512, activation='relu')(input_img)
    encoded = layers.Dense(256, activation='relu')(encoded)
    encoded = layers.Dense(128, activation='relu')(encoded)
    encoded = layers.Dense(64, activation='relu')(encoded)
    encoded = layers.Dense(32, activation='relu')(encoded)
    encoded = layers.Dense(encoding_dim, activation='relu')(encoded)
    # "decoded" is the lossy reconstruction of the input
    decoded = layers.Dense(input_shape, activation='sigmoid')(encoded)
    # This model maps an input to its reconstruction
    autoencoder = keras.Model(input_img, decoded)
    # This model maps an input to its encoded representation
    encoder = keras.Model(input_img, encoded)
    # This is our encoded (32-dimensional) input
    encoded_input = keras.Input(shape=(encoding_dim,))
    # Retrieve the last layer of the autoencoder model
    decoder_layer = autoencoder.layers[-1]
    # Create the decoder model
    decoder = keras.Model(encoded_input, decoder_layer(encoded_input))

    autoencoder.compile(optimizer='adam', loss='binary_crossentropy')
    img_file = './model_arch.png'
    tf.keras.utils.plot_model(autoencoder, to_file=img_file, show_shapes=True, show_layer_names=True)

    for k in range(n_epochs):
        autoencoder.fit(cellular_automaton_, cellular_automaton_,
                        epochs=1,
                        batch_size=256,
                        shuffle=True,
                        validation_data=(cellular_automaton_, cellular_automaton_))

        encoded_imgs = encoder.predict(cellular_automaton_)
        decoded_imgs = decoder.predict(encoded_imgs)
        decoded_imgs = decoded_imgs.reshape(50, 20)

        scaler = MinMaxScaler(feature_range=(0, 255))
        scaler = scaler.fit(decoded_imgs)
        decoded_imgs = scaler.transform(decoded_imgs)
        decoded_imgs = np.int_(decoded_imgs)

        ip = '127.0.0.1'
        port = 12346
        client = udp_client.SimpleUDPClient(ip, port)
        for y in range(decoded_imgs.shape[0]):
            for x in range(decoded_imgs.shape[1]):
                val = np.round(decoded_imgs[y, x])
                # print(val)
                x_coord = x * 10
                y_coord = y * 10
                client.send_message('/val', int(val))
                client.send_message("/y", int(y_coord))
                client.send_message("/x", int(x_coord))
                # time.sleep(0.0005)

    return encoded_imgs, decoded_imgs
