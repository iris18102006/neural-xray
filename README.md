# Neural Net X-ray

> Watch a neural network think, then break it live.

A tiny neural network that recognizes handwritten digits, built from scratch with NumPy (no PyTorch, no TensorFlow), and shown live in 3D so you can **see it think**, and **break it on purpose**.

Draw a digit on your phone. The big screen lights up: every ball is a neuron, every line is a connection. Cyan lines excite, magenta lines inhibit. 

![Python](https://img.shields.io/badge/Python-3-blue) ![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243) ![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688) ![Three.js](https://img.shields.io/badge/Three.js-3D-black)

## Contents

- [What it does](#what-it-does)
- [Controls](#controls)
- [How it works](#how-it-works)
- [Run it](#run-it)
- [Files](#files)
- [Limitations](#limitations)
- [Why](#why)

## What it does

- **Draw on your phone**: open `/draw`, write a digit 0-9, and the network guesses it in real time while you draw.
- **3D X-ray view**: the big screen shows all four layers (784 -> 16 -> 16 -> 10) and how the signal flows through them.
- **Kill neurons**: click a hidden neuron to switch it off and watch accuracy drop. Kill one or two and almost nothing changes (the net has backups). Kill many in one layer and it starts to fail.
- **Random digit**: feed the net a test image it never trained on.
- **Add noise**: scramble the weights and watch the net fall apart. Hit *reset* to fix it.

## Controls

| Action | Effect |
|---|---|
| Click a hidden neuron | Kills it |
| Drag | Orbits the camera |
| `random digit` | Runs a random MNIST test image |
| `add noise` | Adds random noise to all weights |
| `revive neurons` | Brings killed neurons back (noise stays) |
| `reset` | Restores the saved weights and all neurons |

## How it works

1. Your drawing is cropped, scaled to fit a 20x20 box and centered by its center of mass inside a 28x28 image, the same recipe used to make MNIST. The page shows this as "what the net sees".
2. The 784 pixels go to the server over a WebSocket.
3. The network (two hidden layers of 16 neurons, ReLU, softmax output) predicts the digit.
4. The server sends every layer's activations to the big screen, which draws them in Three.js.

The network is trained on MNIST (60,000 handwritten digits) and reaches about **95% test accuracy**. Training uses random shifts so it does not depend on the exact position of the digit.

### Architecture

```mermaid
flowchart LR
  P[Phone /draw] -- 784 pixels --> S[FastAPI server]
  S --> N[NumPy network]
  N -- activations --> S
  S -- WebSocket --> B[Big screen, Three.js]
```

### The network

| Layer | Neurons | Activation |
|---|---|---|
| Input | 784 (28x28 pixels) | none |
| Hidden 1 | 16 | ReLU |
| Hidden 2 | 16 | ReLU |
| Output | 10 (digits 0-9) | softmax |

That is 13,002 trainable weights and biases.

### Training

- Loss: cross-entropy, with backpropagation written by hand
- Optimizer: plain mini-batch gradient descent (batch 64, learning rate 0.1)
- 25 epochs, He initialization
- Each batch is shifted by up to 2 pixels

### Reading the 3D view

- Brighter, bigger balls are more active neurons.
- Cyan lines push the next neuron up, magenta lines push it down.
- Dark red balls are dead neurons.
- Hidden layers are scaled to their strongest neuron, so brightness compares neurons within a layer.

### How breaking works

Killing a neuron forces its output to 0. Noise adds random values to every weight. The accuracy on screen is recalculated on the 10,000 MNIST test images after each change.

## Run it

You need Python 3 and a browser. Three.js is included in `vendor/`.

```bash
git clone https://github.com/iris18102006/neural-xray
cd neural-xray
python3 -m venv venv
source venv/bin/activate        # fish: source venv/bin/activate.fish
pip install -r requirements.txt

python server.py
```

Trained weights are included, so training is optional. `python net.py` retrains and overwrites `weights.npz`.

The first run downloads MNIST (~11 MB), so do it once while online. After that it works without internet.

- Big screen: http://localhost:8000
- Phone (same wifi): `http://YOUR_LAPTOP_IP:8000/draw`
  Find your IP with `hostname -I`. It must be `http://`, not `https://`.

If the phone cannot connect, check the firewall (`sudo ufw allow 8000`) or use your phone's hotspot, since some wifi networks block devices from talking to each other.

### Troubleshooting

| Problem | Fix |
|---|---|
| Phone cannot connect | Same network, `http://`, port 8000 open |
| Port already in use | Stop the other server using port 8000 |
| Accuracy stays low | Press `reset` |

### Demo checklist

1. Run the server once while online.
2. Connect the laptop and phones to the same hotspot.
3. Open the big screen and press `reset`.
4. Test one drawing from a phone.

Everyone connected shares one network, so anyone on it can change what the big screen shows.

## Files

| File | What it does |
|---|---|
| `net.py` | The neural network, training and MNIST loading (NumPy only) |
| `server.py` | FastAPI + WebSocket server connecting phone and big screen |
| `xray.html` | The 3D big-screen view (Three.js) |
| `draw.html` | The phone drawing page |
| `weights.npz` | The trained weights |
| `requirements.txt` | Python dependencies |
| `vendor/` | Local copy of Three.js, for offline use |

## Limitations

- Only recognizes single digits, not letters.
- A small network on purpose, so it can be drawn on screen. It will get some drawings wrong.

## Why

AI often feels like magic, a black box nobody understands. This project shows it is just lots of simple neurons passing numbers to each other, and that you can see exactly what happens when you damage it.
