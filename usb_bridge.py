#!/usr/bin/env python3
"""
Petcupilot — Zero-Dependency Local USB Serial Bridge (works in Firefox & all browsers!)

Uses Linux built-in `termios` (no pyserial or pip packages required).
Opens /dev/ttyUSB* or /dev/ttyACM* at 115200 baud, auto-reconnects when the
ESP32 is unplugged/replugged, serves `index.html` and `raport-zilnic.html` on
http://localhost:8080, and saves pulled ML `/ride_XXX.csv` clips directly into
`ml/rides/`.

Usage:
  python3 usb_bridge.py
  Then open http://localhost:8080/index.html or http://localhost:8080/raport-zilnic.html in Firefox!
  (Press Ctrl+C before uploading new firmware from Arduino IDE.)
"""

import argparse
import fcntl
import glob
import json
import os
import select
import struct
import sys
import termios
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
RIDES_OUT_DIR = os.path.join(REPO_DIR, "ml", "rides")


def configure_serial_fd(fd: int, baud: int = 115200) -> None:
    baud_map = {
        9600: termios.B9600,
        57600: termios.B57600,
        115200: termios.B115200,
        230400: termios.B230400,
        460800: termios.B460800,
    }
    speed = baud_map.get(baud, termios.B115200)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0  # iflag: raw input
    attrs[1] = 0  # oflag: raw output
    # cflag: 8N1, local, enable receiver, no hw flow control, no hangup DTR toggle
    attrs[2] = (attrs[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.HUPCL)) | termios.CS8 | termios.CREAD | termios.CLOCAL
    if hasattr(termios, "CRTSCTS"):
        attrs[2] &= ~termios.CRTSCTS
    attrs[3] = 0  # lflag: non-canonical, no echo
    attrs[4] = speed
    attrs[5] = speed
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)

    # Explicitly release DTR & RTS (prevents ESP32 CH340/CP2102 from staying held
    # in RESET or UART download bootloader mode after Linux open())
    try:
        bits = struct.pack("I", termios.TIOCM_DTR | termios.TIOCM_RTS)
        fcntl.ioctl(fd, termios.TIOCMBIC, bits)
        # Brief clean EN reset pulse (DTR=0, RTS=1 -> 40ms -> RTS=0) so ESP32 boots app cleanly
        fcntl.ioctl(fd, termios.TIOCMBIS, struct.pack("I", termios.TIOCM_RTS))
        time.sleep(0.04)
        fcntl.ioctl(fd, termios.TIOCMBIC, bits)
    except OSError:
        pass  # Ignored on virtual PTYs that lack modem control lines


def detect_serial_ports() -> List[str]:
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return ports


class Esp32UsbBridge:
    def __init__(self, forced_port: Optional[str] = None, baud: int = 115200):
        self.forced_port = forced_port
        self.baud = baud
        self.fd: Optional[int] = None
        self.port_name: Optional[str] = None
        self.last_error: str = ""
        self.stop_event = threading.Event()

        self.state_lock = threading.Lock()
        self.cmd_lock = threading.Lock()

        self.latest_live: Optional[Dict[str, Any]] = None
        self.latest_live_ts: float = 0.0
        self.latest_status: Optional[Dict[str, Any]] = None
        self.last_live_poll_ts: float = 0.0
        self.live_enabled_on_esp: bool = False
        self._cmd_in_progress: bool = False

        # Active command capture state (guarded by state_lock)
        self._capture_active = False
        self._capture_begin_prefix: Optional[str] = None
        self._capture_end_marker: str = ""
        self._capture_started = False
        self._capture_lines: List[str] = []
        self._capture_error: Optional[str] = None
        self._capture_last_rx: float = 0.0
        self._capture_done_evt = threading.Event()

        self.thread = threading.Thread(target=self._io_loop, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop_event.set()
        self._disconnect()

    def _disconnect(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
        with self.state_lock:
            self.fd = None
            self.port_name = None
            self.live_enabled_on_esp = False
            self.latest_live = None
            self.latest_live_ts = 0.0

    def _try_connect(self) -> bool:
        candidates = [self.forced_port] if self.forced_port else detect_serial_ports()
        if not candidates:
            self.last_error = "No /dev/ttyUSB* or /dev/ttyACM* device plugged in."
            return False

        for dev in candidates:
            if not dev or not os.path.exists(dev):
                continue
            try:
                fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                configure_serial_fd(fd, self.baud)
                self.fd = fd
                self.port_name = dev
                self.last_error = ""
                print(f"[USB] Connected to {dev} @ {self.baud} baud")
                # Give ESP32 time to finish clean EN reset boot, then sync status + live
                time.sleep(1.3)
                self._write_raw("STATUS\n")
                if time.monotonic() - self.last_live_poll_ts < 10.0:
                    self._write_raw("LIVE ON\n")
                return True
            except PermissionError:
                self.last_error = f"Permission denied on {dev}. Run: sudo chmod 666 {dev} (or add user to dialout group)."
            except OSError as exc:
                self.last_error = f"Could not open {dev}: {exc}"
        return False

    def _write_raw(self, text: str) -> bool:
        if self.fd is None:
            return False
        data = text.encode("utf-8")
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(self.fd, view[written:])
                if n <= 0:
                    break
                written += n
            return True
        except OSError as exc:
            print(f"[USB] Write error ({exc}); disconnecting...")
            self._disconnect()
            return False

    def _handle_line(self, line: str) -> None:
        trimmed = line.strip()
        if not trimmed:
            return

        # 1. If a synchronous capture command (LIST / GET / SYNC) is waiting, feed it
        with self.state_lock:
            if self._capture_active:
                self._capture_last_rx = time.monotonic()
                if trimmed.startswith("===ERROR "):
                    self._capture_error = trimmed
                    self._capture_active = False
                    self._capture_done_evt.set()
                    return
                if not self._capture_started:
                    if not self._capture_begin_prefix or trimmed.startswith(self._capture_begin_prefix):
                        self._capture_started = True
                    return
                if trimmed == self._capture_end_marker:
                    self._capture_active = False
                    self._capture_done_evt.set()
                    return
                self._capture_lines.append(trimmed)
                return

        # 2. Boot ready banner -> refresh STATUS and re-enable LIVE if browser is watching
        if trimmed.startswith("[READY]"):
            print(f"[ESP32] {trimmed}")
            self._write_raw("STATUS\n")
            if time.monotonic() - self.last_live_poll_ts < 5.0:
                self._write_raw("LIVE ON\n")
                self.live_enabled_on_esp = True
            return

        # 3. Parse JSON packets (telemetry or status)
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                obj = json.loads(trimmed)
            except json.JSONDecodeError:
                return
            with self.state_lock:
                if "risk" in obj and "mu" in obj:
                    self.latest_live = obj
                    self.latest_live_ts = time.monotonic()
                elif "mode" in obj and "mpuOk" in obj:
                    self.latest_status = obj
                elif "liveUsb" in obj:
                    self.live_enabled_on_esp = bool(obj["liveUsb"])
        else:
            # Print human boot/diagnostic lines so wiring or bootloader issues are immediately visible
            print(f"[ESP32] {trimmed}")

    def _io_loop(self) -> None:
        buf = bytearray()
        while not self.stop_event.is_set():
            if self.fd is None:
                if not self._try_connect():
                    time.sleep(1.0)
                    continue
                buf.clear()

            try:
                rlist, _, _ = select.select([self.fd], [], [], 0.25)
            except (OSError, ValueError):
                self._disconnect()
                continue

            if not rlist:
                # Auto-enable LIVE ON if index.html is actively polling and no command holds lock
                if (
                    self.fd is not None
                    and not self._capture_active
                    and not self._cmd_in_progress
                    and (time.monotonic() - self.last_live_poll_ts < 3.0)
                    and (time.monotonic() - self.latest_live_ts > 1.5)
                ):
                    self._write_raw("LIVE ON\n")
                    self.latest_live_ts = time.monotonic() - 0.5
                continue

            try:
                chunk = os.read(self.fd, 4096)
                if not chunk:
                    print("[USB] Serial device closed/unplugged.")
                    self._disconnect()
                    continue
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    raw_line = bytes(buf[:nl])
                    del buf[: nl + 1]
                    self._handle_line(raw_line.decode("utf-8", errors="replace"))
            except BlockingIOError:
                continue
            except OSError as exc:
                print(f"[USB] Read error ({exc}); reconnecting...")
                self._disconnect()

    def get_bridge_info(self) -> Dict[str, Any]:
        with self.state_lock:
            return {
                "connected": self.fd is not None,
                "port": self.port_name,
                "error": self.last_error,
                "status": self.latest_status,
                "hasLive": self.latest_live is not None and (time.monotonic() - self.latest_live_ts < 5.0),
            }

    def get_live_snapshot(self) -> Optional[Dict[str, Any]]:
        self.last_live_poll_ts = time.monotonic()
        with self.state_lock:
            if self.latest_live is None:
                return None
            return dict(self.latest_live)

    def send_simple_command(self, cmd: str) -> Dict[str, Any]:
        with self.cmd_lock:
            if self.fd is None:
                raise RuntimeError(self.last_error or "ESP32 not connected over USB")
            self._write_raw(cmd.strip() + "\n")
            if cmd.strip().upper().startswith(("MODE", "LABEL", "REC")):
                time.sleep(0.18)
                self._write_raw("STATUS\n")
                time.sleep(0.15)
            return self.get_bridge_info()

    def run_framed_command(
        self,
        cmd: str,
        begin_prefix: str,
        end_marker: str,
        idle_timeout_sec: float = 8.0,
    ) -> List[str]:
        with self.cmd_lock:
            if self.fd is None:
                raise RuntimeError(self.last_error or "ESP32 not connected over USB")

            was_live = (time.monotonic() - self.last_live_poll_ts) < 5.0
            self._cmd_in_progress = True
            try:
                self._write_raw("LIVE OFF\n")
                time.sleep(0.18)

                with self.state_lock:
                    self._capture_active = True
                    self._capture_begin_prefix = begin_prefix
                    self._capture_end_marker = end_marker
                    self._capture_started = False
                    self._capture_lines = []
                    self._capture_error = None
                    self._capture_last_rx = time.monotonic()
                    self._capture_done_evt.clear()

                if not self._write_raw(cmd.strip() + "\n"):
                    with self.state_lock:
                        self._capture_active = False
                    raise RuntimeError("USB write failed while sending command.")

                # Wait with idle-reset timeout (never cuts off large CSV transfers mid-stream)
                while not self._capture_done_evt.wait(timeout=0.25):
                    with self.state_lock:
                        idle = time.monotonic() - self._capture_last_rx
                        if self.fd is None or idle > idle_timeout_sec:
                            self._capture_active = False
                            raise TimeoutError(f"USB timeout ({idle_timeout_sec:.0f}s idle) waiting for {cmd}")

                with self.state_lock:
                    err = self._capture_error
                    lines = list(self._capture_lines)
            finally:
                self._cmd_in_progress = False
                if was_live and self.fd is not None:
                    self._write_raw("LIVE ON\n")

            if err:
                raise RuntimeError(err)
            return lines


BRIDGE: Optional[Esp32UsbBridge] = None


class BridgeHttpHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=REPO_DIR, **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        # Keep console clean (only log non-polling endpoints)
        if args and "/api/live" in str(args[0]):
            return
        super().log_message(fmt, *args)

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        assert BRIDGE is not None

        if parsed.path == "/api/bridge":
            self._send_json(200, BRIDGE.get_bridge_info())
            return

        if parsed.path == "/api/live":
            snap = BRIDGE.get_live_snapshot()
            info = BRIDGE.get_bridge_info()
            if not info["connected"]:
                self._send_json(503, {"error": info["error"] or "ESP32 disconnected", "bridge": info})
                return
            if snap is None:
                self._send_json(202, {"waiting": True, "bridge": info})
                return
            self._send_json(200, snap)
            return

        if parsed.path == "/api/files":
            try:
                lines = BRIDGE.run_framed_command("LIST", "===BEGIN_LIST===", "===END_LIST===", idle_timeout_sec=6.0)
                files = []
                for l in lines:
                    if l.startswith("{") and l.endswith("}"):
                        try:
                            files.append(json.loads(l))
                        except json.JSONDecodeError:
                            pass
                info = BRIDGE.get_bridge_info()
                sd_ok = info["status"].get("sdOk", True) if info.get("status") else True
                self._send_json(200, {"files": files, "sdOk": sd_ok})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        assert BRIDGE is not None

        if parsed.path == "/api/cmd":
            cmd = (qs.get("c") or [""])[0].strip()
            if not cmd:
                self._send_json(400, {"error": "Missing ?c=COMMAND"})
                return
            try:
                info = BRIDGE.send_simple_command(cmd)
                self._send_json(200, {"ok": True, "cmd": cmd, "bridge": info})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if parsed.path == "/api/sync":
            clear_after = (qs.get("clear") or ["0"])[0] == "1"
            try:
                lines = BRIDGE.run_framed_command(
                    "SYNC", "===BEGIN_FLEET_SYNC===", "===END_FLEET_SYNC===", idle_timeout_sec=8.0
                )
                summaries = []
                for l in lines:
                    if l.startswith("{") and l.endswith("}"):
                        try:
                            obj = json.loads(l)
                            if obj.get("type") == "trip_summary":
                                summaries.append(obj)
                        except json.JSONDecodeError:
                            pass
                cleared = False
                if clear_after and summaries:
                    BRIDGE.send_simple_command("CLEAR_TRIPS")
                    cleared = True
                self._send_json(200, {"summaries": summaries, "cleared": cleared})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if parsed.path == "/api/pull_csv":
            name = (qs.get("name") or [""])[0].strip()
            pull_all = (qs.get("all") or ["0"])[0] == "1"
            os.makedirs(RIDES_OUT_DIR, exist_ok=True)
            try:
                targets: List[str] = []
                if pull_all:
                    list_lines = BRIDGE.run_framed_command("LIST", "===BEGIN_LIST===", "===END_LIST===", idle_timeout_sec=6.0)
                    for l in list_lines:
                        if l.startswith("{") and l.endswith("}"):
                            try:
                                fobj = json.loads(l)
                                fn = str(fobj.get("name", ""))
                                if fn.startswith("/ride_") and fn.endswith(".csv"):
                                    targets.append(fn)
                            except json.JSONDecodeError:
                                pass
                elif name:
                    if not name.startswith("/"):
                        name = "/" + name
                    targets.append(name)

                saved = []
                for sd_path in targets:
                    if ".." in sd_path:
                        continue
                    print(f"[USB] Pulling {sd_path} -> ml/rides/ ...")
                    content_lines = BRIDGE.run_framed_command(
                        f"GET {sd_path}", "===BEGIN_FILE ", "===END_FILE===", idle_timeout_sec=10.0
                    )
                    if content_lines and content_lines[-1] == "":
                        content_lines.pop()
                    out_name = os.path.basename(sd_path)
                    out_path = os.path.join(RIDES_OUT_DIR, out_name)
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write("\n".join(content_lines) + "\n")
                    saved.append({"name": out_name, "path": os.path.relpath(out_path, REPO_DIR), "lines": len(content_lines)})
                    print(f"[USB] Saved {out_path} ({len(content_lines)} lines)")

                self._send_json(200, {"saved": saved, "dir": "ml/rides"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if parsed.path == "/api/clear_rides":
            try:
                BRIDGE.send_simple_command("CLEAR_RIDES")
                self._send_json(200, {"ok": True})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Unknown endpoint"})


def main() -> None:
    global BRIDGE
    parser = argparse.ArgumentParser(description="Petcupilot Zero-Dependency Local USB Bridge for Firefox/Chrome")
    parser.add_argument("--port", default=None, help="Serial device path (default: auto-detect /dev/ttyUSB*)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--http-port", type=int, default=8080, help="Local HTTP server port (default: 8080)")
    args = parser.parse_args()

    BRIDGE = Esp32UsbBridge(forced_port=args.port, baud=args.baud)
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), BridgeHttpHandler)
    print("==================================================================")
    print(f" Petcupilot Local USB Bridge running on http://127.0.0.1:{args.http_port}")
    print(f"  - Live Monitor : http://127.0.0.1:{args.http_port}/index.html")
    print(f"  - Fleet & ML   : http://127.0.0.1:{args.http_port}/raport-zilnic.html")
    print(" Press Ctrl+C before uploading firmware in Arduino IDE.")
    print("==================================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[USB] Bridge stopped. Serial port released.")
    finally:
        server.server_close()
        BRIDGE.close()


if __name__ == "__main__":
    main()
