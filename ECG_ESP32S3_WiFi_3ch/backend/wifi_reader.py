"""
Wi-Fi (TCP) communication helper for the ECG ESP32-S3 firmware.

CONNECTION MODEL (v3): the ESP32-S3 is the TCP *server* (port 3333) and this
backend connects OUT to it. Outgoing connections are never blocked by the
Windows firewall and the PC's IP address no longer has to be typed into the
sketch. The backend finds the ESP32-S3 by itself:
  1. the IP typed in the web UI / ESP32_HOST in app.py (if any),
  2. a quick scan of every local /24 network for an open port 3333 that
     answers WHORU with "ECG-ESP32-S3",
  3. the mDNS name  ecg-esp32.local .

Once connected it parses the frame stream (1 frame = 1 sample of every channel):
        [0xA5][0x5A][NUM_CH][IDX x4, big-endian][ADC x2 per channel, big-endian][0x01]
IDX is a running sample counter (0 at START) used by the backend to detect and
repair dropped frames. It calls  on_frame(idx, [adc_ch1, adc_ch2, ...]) and lets
the caller send text commands (START / STOP / WHORU / STATUS) back to the device.
"""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

SYNC_BYTE_1 = 0xA5
SYNC_BYTE_2 = 0x5A
END_BYTE = 0x01
MAX_CHANNELS = 3
DEVICE_ID = b"ECG-ESP32-S3"
MDNS_NAME = "ecg-esp32.local"
PING_INTERVAL = 3.0      # seconds between STATUS pings
DEAD_AFTER = 10.0        # no bytes at all for this long -> link considered dead


def get_local_ip() -> str:
    """Best-effort guess at this machine's LAN IP address (for display only)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


_ips_cache = (0.0, [])


def get_all_local_ips():
    """All IPv4 addresses of this PC (cached for 30 s; name lookups can be slow on Windows)."""
    global _ips_cache
    if time.time() - _ips_cache[0] < 30 and _ips_cache[1]:
        return _ips_cache[1]
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.append(ip)
    except OSError:
        pass
    main = get_local_ip()
    if main not in ips and main != "127.0.0.1":
        ips.insert(0, main)
    ips = ips or [main]
    _ips_cache = (time.time(), ips)
    return ips


def scan_networks():
    """The /24 networks that are scanned for the ESP32-S3."""
    nets = []
    for ip in get_all_local_ips():
        net = ".".join(ip.split(".")[:3]) + ".0/24"
        if net not in nets:
            nets.append(net)
    return nets


class WiFiReader(threading.Thread):
    """Background thread that finds the ESP32-S3, connects to it and parses its stream."""

    def __init__(self, on_frame, on_connect=None, on_disconnect=None, host="", port=3333):
        super().__init__(daemon=True)
        self.on_frame = on_frame
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect
        self.manual_host = (host or "").strip()
        self.port = port
        self._stop_event = threading.Event()

        self.client_socket = None
        self.client_address = None
        self.last_ip = None          # last device that worked: retried first after a drop
        self._client_lock = threading.Lock()

    # ---------------------------------------------------------------- API ---
    @property
    def connected(self) -> bool:
        with self._client_lock:
            return self.client_socket is not None

    def set_host(self, host: str):
        """Set (or clear, with "") the ESP32-S3 IP/hostname typed by the user."""
        self.manual_host = (host or "").strip()
        with self._client_lock:
            current = self.client_address[0] if self.client_address else None
        if self.manual_host and current != self.manual_host:
            self.disconnect()   # drop the current link so the loop reconnects to the new host

    def disconnect(self):
        with self._client_lock:
            sock = self.client_socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def send_command(self, command: str):
        with self._client_lock:
            sock = self.client_socket
        if sock is not None:
            try:
                sock.sendall((command + "\n").encode())
            except OSError:
                pass

    def stop(self):
        self._stop_event.set()
        self.disconnect()

    # ---------------------------------------------------------- discovery ---
    def _probe(self, ip, timeout=0.8):
        """Connect and check that the device answers WHORU with its ID. Returns the socket or None."""
        try:
            s = socket.create_connection((ip, self.port), timeout=timeout)
        except OSError:
            return None
        try:
            s.settimeout(0.5)
            s.sendall(b"WHORU\n")
            data = b""
            end = time.time() + 2.0
            while time.time() < end and DEVICE_ID not in data:
                try:
                    chunk = s.recv(256)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                data += chunk
            if DEVICE_ID in data:
                return s
        except OSError:
            pass
        try:
            s.close()
        except OSError:
            pass
        return None

    def _port_open(self, ip):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.4)
        try:
            return s.connect_ex((ip, self.port)) == 0
        except OSError:
            return False
        finally:
            s.close()

    def _scan(self):
        own = set(get_all_local_ips())
        hosts = []
        for ip in get_all_local_ips():
            base = ".".join(ip.split(".")[:3])
            hosts += [f"{base}.{i}" for i in range(1, 255) if f"{base}.{i}" not in own]
        hosts = list(dict.fromkeys(hosts))
        with ThreadPoolExecutor(max_workers=100) as pool:
            results = list(pool.map(self._port_open, hosts))
        return [h for h, ok in zip(hosts, results) if ok]

    def _resolve_mdns(self):
        out = []

        def lookup():
            try:
                out.append(socket.gethostbyname(MDNS_NAME))
            except OSError:
                pass   # name not (yet) resolvable - perfectly normal

        t = threading.Thread(target=lookup, daemon=True)
        t.start()
        t.join(2.0)
        return out[0] if out else None

    def _discover(self):
        """Returns (socket, ip) of a verified ESP32-S3, or None."""
        if self.manual_host:
            s = self._probe(self.manual_host, timeout=2.0)
            if s:
                return s, self.manual_host
            print(f"[WiFiReader] no ECG device answered at {self.manual_host}:{self.port} - trying auto-discovery")
        if self.last_ip and self.last_ip != self.manual_host:
            s = self._probe(self.last_ip, timeout=1.5)     # fast path: same IP as before
            if s:
                return s, self.last_ip
        for ip in self._scan():
            s = self._probe(ip)
            if s:
                return s, ip
        try:
            ip = self._resolve_mdns()
        except OSError:
            ip = None
        if ip:
            s = self._probe(ip)
            if s:
                return s, ip
        return None

    # --------------------------------------------------------------- loop ---
    def run(self):
        buffer = bytearray()
        last_log = 0.0
        last_rx = last_ping = time.time()

        while not self._stop_event.is_set():
            if self.client_socket is None:
                found = self._discover()
                if found is None:
                    if time.time() - last_log > 10:
                        last_log = time.time()
                        print(f"[WiFiReader] searching for the ESP32-S3 on {', '.join(scan_networks())} "
                              f"and {MDNS_NAME} ... (type its IP into the web page if this takes long)")
                    self._stop_event.wait(2.0)
                    continue
                conn, ip = found
                conn.settimeout(1.0)
                try:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                except OSError:
                    pass
                with self._client_lock:
                    self.client_socket = conn
                    self.client_address = (ip, self.port)
                self.last_ip = ip
                buffer = bytearray()
                last_rx = last_ping = time.time()
                if self.on_connect:
                    self.on_connect(ip)
                continue

            # periodic ping + dead-link detection (an idle device sends nothing otherwise)
            now = time.time()
            if now - last_ping > PING_INTERVAL:
                last_ping = now
                self.send_command("STATUS")
            dead = now - last_rx > DEAD_AFTER

            chunk = None
            try:
                chunk = self.client_socket.recv(4096)
            except socket.timeout:
                pass
            except OSError:
                chunk = b""

            if chunk:
                last_rx = time.time()
            elif chunk is None and not dead:
                continue  # just a read timeout

            if chunk == b"" or dead:
                # ESP32-S3 disconnected (Wi-Fi drop, reset, power loss ...)
                addr = self.client_address
                with self._client_lock:
                    try:
                        self.client_socket.close()
                    except OSError:
                        pass
                    self.client_socket = None
                    self.client_address = None
                if self.on_disconnect:
                    self.on_disconnect(addr[0] if addr else None)
                continue

            buffer.extend(chunk)
            while len(buffer) >= 3:
                if buffer[0] != SYNC_BYTE_1 or buffer[1] != SYNC_BYTE_2:
                    del buffer[0:1]  # not aligned (or a text reply) -> resync
                    continue
                n_ch = buffer[2]
                if n_ch < 1 or n_ch > MAX_CHANNELS:
                    del buffer[0:1]
                    continue
                frame_len = 8 + 2 * n_ch
                if len(buffer) < frame_len:
                    break  # wait for the rest of the frame
                if buffer[frame_len - 1] != END_BYTE:
                    del buffer[0:1]
                    continue
                idx = int.from_bytes(buffer[3:7], "big")
                values = [(buffer[7 + 2 * c] << 8) | buffer[8 + 2 * c] for c in range(n_ch)]
                del buffer[0:frame_len]
                try:
                    self.on_frame(idx, values)
                except Exception as exc:   # a processing error must never kill the connection thread
                    now = time.time()
                    if now - getattr(self, "_last_err", 0) > 5:
                        self._last_err = now
                        print(f"[WiFiReader] error while processing a frame: {exc!r}")
