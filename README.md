# Exploring the Mental State Intersection by BCI, Cellular Automata and Biofeedback

A prototype that turns a user's EEG signal into a **visual** representation (an elementary cellular automaton) and an **audible** one (a sound texture built with additive synthesis), usable as a biofeedback tool.

This repository accompanies the paper presented at IEEE EUROCON 2023 (see [Publication](#publication)).

## How it works

1. **Acquisition.** 5-second EEG windows are read from a 4-electrode Muse 2 headset through a BrainFlow stream.
2. **Preprocessing** (`processing.py`). Detrending, 1–30 Hz Butterworth band-pass, power-line band-stop filters, short epochs with amplitude-based rejection, and XDAWN spatial filtering with MNE.
3. **Features.** Band power for Delta (1–4 Hz), Theta (4–8 Hz), Alpha (8–12 Hz), Sigma (12–16 Hz) and Beta (16–30 Hz), computed with Welch's method and YASA.
4. **Binarization.** Each value is discretized to 0 or 1, giving a 20-element vector (4 channels × 5 bands).
5. **Cellular automaton.** The vector is the initial condition of an elementary automaton (Rule 30, 50 time steps).
6. **Autoencoder** (`autoencoder_nn.py`). A dense autoencoder is deliberately overfitted on the 50 × 20 matrix for 60 epochs, compressing it into 16 values.
7. **Sonification** (Max/MSP). The 16 normalized values drive the oscillators of an additive synthesizer.

## Repository contents

| File | Description |
| --- | --- |
| `main.py` | Real-time loop: acquisition, processing, automaton, autoencoder, OSC output |
| `processing.py` | EEG preprocessing and band-power extraction |
| `autoencoder_nn.py` | Dense autoencoder used by the real-time loop |
| `view_eeg.py` | Connects to the Muse 2, plots the signals and publishes the BrainFlow stream |
| `Automi_Cellulari.maxpat` | Main Max patch: automaton display, reconstruction and synthesizer |
| `GUI_Automa.maxpat`, `Resonator_Automa.maxpat` | Additional Max patches |
| `model_arch.png` | Autoencoder architecture diagram |
| `autoencoder_cnn.py`, `create_dataset.py` | Experimental convolutional autoencoder and dataset generation |
| `ca_utils.py` | Utilities for probabilistic cellular automata |
| `test_script.py`, `test_script_2.py`, `collatz.py` | Exploratory scripts |
| `file.py`, `pyton2pseudocode.py`, `file.py_pseudo.txt` | Python-to-pseudocode conversion and its input and output |

## Requirements

- Muse 2 headset
- [Max/MSP](https://cycling74.com/products/max) 8
- Python 3 with:

```bash
pip install numpy scipy scikit-learn tensorflow keras brainflow mne yasa asrpy cellpylib python-osc pydot pyqtgraph PyQt5
```

[Graphviz](https://graphviz.org/) is also needed to draw the model diagram. Package versions are not pinned; the code dates from early 2023, so recent releases may require changes.

## Usage

1. Open `Automi_Cellulari.maxpat` in Max and turn audio on.
2. Start the EEG stream (published on `225.1.1.1:6677`):

   ```bash
   python view_eeg.py
   ```

3. In a second terminal, run the processing loop:

   ```bash
   python main.py
   ```

### OSC messages (localhost)

| Port | Content |
| --- | --- |
| 12345 | Cellular automaton cells (`/val`, `/x`, `/y`) |
| 12346 | Autoencoder reconstruction (`/val`, `/x`, `/y`) |
| 12347 | The 16 encoded features (`/val`) |

## Notes

- This is a research prototype, not a medical device.
- The experimental and test scripts expect local data files that are not included, and some contain absolute paths to adapt.

## Publication

T. Colafiglio, D. Lofù, P. Sorino, T. Di Noia, E. Di Sciascio, "Exploring the Mental State Intersection by Brain-Computer Interfaces, Cellular Automata and Biofeedback", *IEEE EUROCON 2023 – 20th International Conference on Smart Technologies*, Torino, Italy, 2023, pp. 461–466.

- DOI: [10.1109/EUROCON56442.2023.10198964](https://doi.org/10.1109/EUROCON56442.2023.10198964)
- Open-access post-print: [IRIS Sapienza](https://iris.uniroma1.it/handle/11573/1699389)

```bibtex
@inproceedings{colafiglio2023exploring,
  author    = {Colafiglio, Tommaso and Lof{\`u}, Domenico and Sorino, Paolo and Di Noia, Tommaso and Di Sciascio, Eugenio},
  title     = {Exploring the Mental State Intersection by Brain-Computer Interfaces, Cellular Automata and Biofeedback},
  booktitle = {IEEE EUROCON 2023 - 20th International Conference on Smart Technologies},
  year      = {2023},
  pages     = {461--466},
  doi       = {10.1109/EUROCON56442.2023.10198964}
}
```
