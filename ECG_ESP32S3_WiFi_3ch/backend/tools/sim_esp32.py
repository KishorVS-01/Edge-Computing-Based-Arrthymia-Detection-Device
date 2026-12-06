#!/usr/bin/env python3
"""Fake ESP32-S3 for testing without hardware. Like the real firmware it is a TCP SERVER on
port 3333; the backend finds it and connects. It waits for START, then streams synthetic ECG
frames (with random dropped frames) at 500 Hz.
   python tools/sim_esp32.py [--port 3333] [--channels 3] [--bpm 72] [--drop 0.01]"""
import argparse, math, random, socket, struct, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=3333)
ap.add_argument("--channels", type=int, default=3)
ap.add_argument("--bpm", type=float, default=72)
ap.add_argument("--noise", type=float, default=0.01, help="white noise std in volts")
ap.add_argument("--spikes", type=float, default=0.0, help="probability of an ADC spike per frame")
ap.add_argument("--drop", type=float, default=0.01, help="probability of starting a dropped burst per frame")
a = ap.parse_args()
FS = 500

def g(t, c, w): return math.exp(-((t - c) ** 2) / (2 * w * w))
def ecg(ph):
    return (0.15 * g(ph, .16, .025) - 0.12 * g(ph, .255, .008) + 1.0 * g(ph, .28, .011)
            - 0.25 * g(ph, .305, .010) + 0.30 * g(ph, .50, .05))

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("0.0.0.0", a.port)); srv.listen(4)
st = {"conn": None, "run": False, "idx": 0}
print(f"fake ESP32-S3 listening on port {a.port}")

def rx(c):
    buf = b""
    try:
        while True:
            d = c.recv(64)
            if not d: break
            buf += d
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                cmd = line.strip().upper()
                if st["conn"] is not c: continue
                if cmd == b"START": st["idx"] = 0; st["run"] = True
                elif cmd == b"STOP": st["run"] = False
                elif cmd == b"WHORU": c.sendall(b"ECG-ESP32-S3\r\n")
                elif cmd == b"STATUS": c.sendall(b"RUNNING\r\n" if st["run"] else b"STOPPED\r\n")
    except OSError:
        pass
    if st["conn"] is c: st["conn"] = None; st["run"] = False
    try: c.close()
    except OSError: pass

def acceptor():
    while True:
        c, addr = srv.accept()
        old = st["conn"]
        st["conn"] = c; st["run"] = False        # newest connection wins, like the firmware
        if old:
            try: old.close()
            except OSError: pass
        threading.Thread(target=rx, args=(c,), daemon=True).start()
threading.Thread(target=acceptor, daemon=True).start()

t0 = time.time(); n = 0; skip = 0; out = bytearray()
while True:
    n += 1
    c = st["conn"]
    if st["run"] and c:
        i = st["idx"]; st["idx"] += 1
        t = i / FS
        if skip == 0 and random.random() < a.drop: skip = random.randint(2, 12)
        if skip > 0: skip -= 1
        else:
            ph = (t * a.bpm / 60.0) % 1.0
            f = bytearray([0xA5, 0x5A, a.channels]) + struct.pack(">I", i)
            for ch in range(a.channels):
                v = (1.65 + 0.9 * ecg(ph) * (1 - 0.25 * ch) + 0.05 * math.sin(2 * math.pi * 50 * t)
                     + 0.25 * math.sin(2 * math.pi * 0.2 * t) + random.gauss(0, a.noise)
                     + (random.choice([-1, 1]) * 0.6 if random.random() < a.spikes else 0.0))
                f += struct.pack(">H", max(0, min(4095, int(v / 3.3 * 4095))))
            f.append(0x01); out += f
    if n % 10 == 0 and out:
        try: c.sendall(bytes(out))
        except (OSError, AttributeError): pass
        out = bytearray()
    time.sleep(max(0, t0 + n / FS - time.time()))
