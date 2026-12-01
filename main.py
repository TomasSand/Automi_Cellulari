import os
import cellpylib as cpl
from pythonosc import udp_client
import time
import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
import processing
import autoencoder_nn
from importlib import reload
reload(autoencoder_nn)
reload(processing)
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, Normalizer

params = BrainFlowInputParams()
params.ip_port = 6677
params.ip_address = "225.1.1.1"
params.master_board = BoardIds.MUSE_2_BOARD
board = BoardShim(BoardIds.STREAMING_BOARD, params)
board.prepare_session()
board.start_stream()

# for buffer in range(1):
while True:
    try:
        data = board.get_board_data()
        print('Empty buffer...')
        # get 5 sec
        for i in range(1):
            print('Trial exec...')
            time.sleep(5)
            data = board.get_board_data()
            print(data.shape)
            data = data[1:5, :]
            # np.save('test_data.npy', data)
            # data = np.load('test_data.npy')
            reload(processing)
            raw = processing.preprocessing(data)
            # raw.plot()

            features = processing.extract_band(raw)
            # features = np.expand_dims(features, axis=0)

            est = est = KBinsDiscretizer(n_bins=2, encode='ordinal', strategy='uniform')
            est.fit(features)
            X = est.transform(features)

            starting_rule = X.flatten()
            starting_rule = np.expand_dims(starting_rule, axis=0)
            # evolve the CA for 100 time steps, using Rule 30 as defined in NKS
            # starting_rule = cpl.init_simple(200)
            cellular_automaton = cpl.evolve(starting_rule, timesteps=50, memoize=True,
                                            apply_rule=lambda n, c, t: cpl.nks_rule(n, 30),
                                            r=1)

            # plot the resulting CA evolution
            # cpl.plot(cellular_automaton)
            ip = '127.0.0.1'
            port = 12345
            client = udp_client.SimpleUDPClient(ip, port)
            for y in range(cellular_automaton.shape[0]):
                for x in range(cellular_automaton.shape[1]):
                    val = cellular_automaton[y, x]
                    print(val)
                    x_coord = x * 10
                    y_coord = y * 10
                    client.send_message('/val', int(val))
                    client.send_message("/y", int(y_coord))
                    client.send_message("/x", int(x_coord))
                    time.sleep(0.0005)

            # cpl.plot(cellular_automaton)
            cellular_automaton_ = cellular_automaton.flatten()
            cellular_automaton_ = np.expand_dims(cellular_automaton_, axis=0)
            n_epochs = 60
            encoded, decoded = autoencoder_nn.autoencode(cellular_automaton_, n_epochs)

            ip = '127.0.0.1'
            port = 12347
            client = udp_client.SimpleUDPClient(ip, port)
            scaler = Normalizer()
            # encoded_ = encoded / 100
            encoded_ = scaler.fit_transform(encoded)
            client.send_message('/val', [float(encoded_[0][0]), float(encoded_[0][1]), float(encoded_[0][2]), float(encoded_[0][3]),
                                         float(encoded_[0][4]), float(encoded_[0][5]), float(encoded_[0][6]), float(encoded_[0][7]),
                                         float(encoded_[0][8]), float(encoded_[0][9]), float(encoded_[0][10]), float(encoded_[0][11]),
                                         float(encoded_[0][12]), float(encoded_[0][13]), float(encoded_[0][14]), float(encoded_[0][15])])

    except:
        print('No signal...')
board.stop_stream()
board.release_session()
