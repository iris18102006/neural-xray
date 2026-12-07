"""
Neural Net X-ray server.
  /      -> big screen (3D view)
  /draw  -> phone drawing page
  /ws    -> WebSocket shared by everyone
Run:  python server.py   (then open http://localhost:8000)
"""
import json
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from net import Net, load_data

HERE = Path(__file__).parent
app = FastAPI()
app.mount("/vendor", StaticFiles(directory=Path(__file__).parent / "vendor"), name="vendor")

net = Net()
net.load(HERE / "weights.npz")
_, Xte, _, yte = load_data()

clients = set()
last_x = None  # last input, so we can re-run it after sabotage


def init_msg():
    return {
        "type": "init",
        "sizes": net.sizes,
        "W": [w.round(3).tolist() for w in net.W],
        "mask": [m.tolist() for m in net.mask],
        "acc": net.accuracy(Xte, yte),
    }


def stats_msg():
    return {
        "type": "stats",
        "mask": [m.tolist() for m in net.mask],
        "acc": net.accuracy(Xte, yte),
    }


def snapshot(x):
    acts = net.forward(x.reshape(1, -1))
    return {
        "type": "activations",
        "acts": [a[0].round(3).tolist() for a in acts],
        "pred": int(acts[-1][0].argmax()),
    }


async def broadcast(msg):
    dead = []
    for c in clients:
        try:
            await c.send_text(json.dumps(msg))
        except Exception:
            dead.append(c)
    for c in dead:
        clients.discard(c)


async def rerun():
    if last_x is not None:
        await broadcast(snapshot(last_x))


@app.get("/")
def screen():
    return FileResponse(HERE / "xray.html")


@app.get("/draw")
def draw():
    return FileResponse(HERE / "draw.html")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    global last_x
    await sock.accept()
    clients.add(sock)
    await sock.send_text(json.dumps(init_msg()))
    if last_x is not None:
        await sock.send_text(json.dumps(snapshot(last_x)))
    try:
        while True:
            m = json.loads(await sock.receive_text())
            t = m.get("type")

            if t == "draw":
                last_x = np.clip(np.array(m["pixels"], dtype=float), 0, 1)
                await broadcast(snapshot(last_x))

            elif t == "sample":
                last_x = Xte[np.random.randint(len(Xte))]
                await broadcast(snapshot(last_x))

            elif t == "kill":
                net.kill_neuron(int(m["layer"]), int(m["idx"]))
                await broadcast(stats_msg())
                await rerun()

            elif t == "revive":
                net.revive_all()
                await broadcast(stats_msg())
                await rerun()

            elif t == "noise":
                net.add_weight_noise(scale=float(m.get("scale", 0.3)))
                await broadcast(init_msg())
                await rerun()

            elif t == "reset":
                net.load(HERE / "weights.npz")
                net.revive_all()
                await broadcast(init_msg())
                await rerun()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(sock)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
