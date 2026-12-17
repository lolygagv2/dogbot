#!/usr/bin/env python3
"""
services/network/wifi_manager.py - NetworkManager wrapper using nmcli

Provides WiFi management functions for:
- Connecting to known networks
- Scanning for available networks
- Creating AP hotspot mode (via hostapd + dnsmasq)
- Saving new WiFi credentials
"""

import os
import subprocess
import re
import time
import signal
import logging
import threading
from typing import Optional, List, Dict, Tuple, Callable

logger = logging.getLogger(__name__)

# Thread-safe singleton pattern to prevent race conditions in wireless driver
_wifi_manager_instance: Optional['WiFiManager'] = None
_wifi_manager_lock = threading.Lock()


def get_wifi_manager() -> 'WiFiManager':
    """Get singleton WiFiManager instance (thread-safe).

    Multiple threads creating separate WiFiManager instances and calling
    nmcli/pgrep concurrently causes kernel wireless driver deadlock.
    Use this factory function to ensure all code shares one instance.
    """
    global _wifi_manager_instance
    with _wifi_manager_lock:
        if _wifi_manager_instance is None:
            _wifi_manager_instance = WiFiManager()
        return _wifi_manager_instance

# hostapd + dnsmasq config paths for AP mode
HOSTAPD_CONF = "/tmp/wimz-hostapd.conf"
DNSMASQ_CONF = "/tmp/wimz-dnsmasq.conf"
HOSTAPD_PID = "/tmp/wimz-hostapd.pid"
DNSMASQ_PID = "/tmp/wimz-dnsmasq.pid"


class WiFiManager:
    """NetworkManager wrapper for WiFi operations"""

    DEFAULT_INTERFACE = "wlan0"
    HOTSPOT_CONNECTION_NAME = "WIMZ-Hotspot"
    HOTSPOT_IP = "192.168.4.1"
    # The ONE AP password, every scenario (setup portal, WiFi-loss fallback,
    # app-commanded local mode). Paired with get_ap_ssid() — there is no other
    # AP flavor; WIMZ-Demo was removed 2026-07 (phones couldn't follow the
    # SSID swap mid-session).
    AP_PASSWORD = "wimzsetup"
    # Keep a fallback AP up this long after the last phone was seen on it.
    AP_STA_GRACE_S = 600

    def __init__(self, interface: str = None):
        self.interface = interface or self.DEFAULT_INTERFACE
        self._cached_networks = []  # Cache scan results before AP mode
        self._cached_at: Optional[float] = None  # epoch of that scan
        # Scan asked for from the AP (rescan_from_ap_in_background): the AP has
        # to drop for it, so the phone that asked reads the result afterwards.
        self._ap_scan_running = False
        self._ap_scan_error: Optional[str] = None
        self._in_ap_mode = False
        self._wifi_driver: Optional[str] = None  # cached for netdev recovery
        # Serialize all wireless operations to prevent kernel driver deadlock
        self._op_lock = threading.RLock()
        # True while the current AP was raised on explicit app/user command
        # (local mode) — the WiFi monitor must not auto-rejoin away from it.
        self.ap_deliberate = False
        # Breadcrumb for the last "network cancel" (power-button long press or
        # the /system/network-cancel endpoint): which WiFi we walked away
        # from and when. Informational only — nothing about the saved
        # profile is changed; cloud_mode / app connect clears it.
        self.cancelled_ssid: Optional[str] = None
        self.cancelled_at: Optional[float] = None
        self.cancel_reason: Optional[str] = None
        # AP occupancy memory: monotonic time a phone was last seen associated
        # to our AP (has_associated_stations). The WiFi monitor keeps the AP up
        # for AP_STA_GRACE_S after the last sighting — an idle phone that
        # dropped the no-internet network must find the SAME AP when it comes
        # back, not a 2-minute hole while we go looking for home WiFi.
        self.last_station_seen: Optional[float] = None
        # Consecutive failed rejoin attempts from a fallback AP (backoff input).
        self.ap_rejoin_failures = 0
        # Last/background credential connect (portal + API): see
        # connect_in_background(). The phone that submitted the credentials
        # is kicked off our AP the moment save_credentials() starts, so the
        # outcome has to be stored here and served later, not returned inline.
        self._connect_job: Optional[Dict] = None
        self._job_lock = threading.Lock()

    def raise_local_ap(self, reason: str = "local_mode") -> bool:
        """Raise the ONE AP sticky (app Local Mode semantics) — shared by
        /system/local-mode, /system/network-cancel and the power-button flag.

        Idempotent: if the AP is already up, just (re)assert stickiness.
        Records the WiFi we left as a breadcrumb for status/network_state.
        The saved profile is NOT modified — this is an escape hatch, not a
        judgement about the network (we often don't know why it failed).
        """
        if self.is_ap_mode():
            self.ap_deliberate = True
            logger.info(f"[LOCAL] AP already up — reasserting sticky ({reason})")
            return True

        try:
            status = self.get_connection_status()
            left_ssid = status.get('ssid') if status.get('connected') else None
        except Exception:
            left_ssid = None

        ssid = self.get_ap_ssid()
        logger.info(f"[LOCAL] Raising AP {ssid} ({reason}); leaving WiFi "
                    f"{left_ssid or '(none)'}")
        ok = self.start_demo_hotspot(ssid=ssid, password=self.AP_PASSWORD)
        if ok:
            # Sticky: user asked for this AP — the WiFi monitor won't
            # auto-rejoin away from it (cleared by cloud-mode, reboot, or
            # 10 min with no phone associated).
            self.ap_deliberate = True
            self.cancelled_ssid = left_ssid
            self.cancelled_at = time.time()
            self.cancel_reason = reason
        else:
            # Bring-up failed; _cleanup_ap() already cleared AP bookkeeping.
            self.ap_deliberate = False
            logger.error(f"[LOCAL] AP bring-up failed ({reason})")
        return ok

    def clear_cancel_breadcrumb(self) -> None:
        self.cancelled_ssid = None
        self.cancelled_at = None
        self.cancel_reason = None

    def get_ap_ssid(self) -> str:
        """The ONE AP SSID used for every hotspot scenario."""
        return f"WIMZ-{self.get_device_serial()}"

    def get_current_bssid(self) -> Optional[str]:
        """BSSID currently associated to (station mode), or None."""
        success, output = self._run_cmd(
            ["iw", "dev", self.interface, "link"], timeout=5)
        if not success:
            return None
        for line in output.splitlines():
            line = line.strip()
            if line.startswith("Connected to "):
                return line.split()[2].lower()
        return None

    def get_signal_dbm(self) -> Optional[int]:
        """Current link signal in dBm (station mode), or None."""
        success, output = self._run_cmd(
            ["iw", "dev", self.interface, "link"], timeout=5)
        if not success:
            return None
        for line in output.splitlines():
            line = line.strip()
            if line.startswith("signal:"):
                try:
                    return int(line.split()[1])
                except (IndexError, ValueError):
                    return None
        return None

    def get_active_connection_name(self) -> Optional[str]:
        """NM connection profile name active on our interface, or None."""
        success, output = self._run_nmcli(
            ["-t", "-f", "NAME,DEVICE", "connection", "show", "--active"],
            timeout=10)
        if not success:
            return None
        for line in output.splitlines():
            # NAME may contain escaped colons; DEVICE never does, so split
            # from the right.
            name, _, device = line.rpartition(":")
            if device == self.interface and name:
                return name.replace("\\:", ":")
        return None

    def get_strongest_bssid(self) -> Optional[str]:
        """Strongest-signal BSSID broadcasting our currently-connected SSID.

        Used by roam-flap damping to pick which radio/mesh node to pin to.
        Triggers a scan (station mode only — do not call while in AP mode).
        """
        ssid = self.get_connection_status().get('ssid')
        if not ssid:
            return None
        success, output = self._run_nmcli(
            ["-t", "-f", "BSSID,SIGNAL,SSID", "device", "wifi", "list",
             "ifname", self.interface],
            timeout=20)
        if not success:
            return None
        best_bssid, best_signal = None, -1
        for line in output.splitlines():
            # nmcli -t escapes the BSSID's colons as '\:'
            parts = line.replace("\\:", "|").split(":")
            if len(parts) < 3:
                continue
            bssid = parts[0].replace("|", ":").lower()
            try:
                signal = int(parts[1])
            except ValueError:
                continue
            if ":".join(parts[2:]) == ssid and signal > best_signal:
                best_bssid, best_signal = bssid, signal
        return best_bssid

    def set_bssid_pin(self, bssid: Optional[str]) -> bool:
        """Pin the active connection to one BSSID (roam-flap damping), or
        clear the pin with bssid=None. Takes effect on the next (re)activation.
        """
        name = self.get_active_connection_name()
        if not name:
            return False
        # sudo: polkit denies connection-profile modification for the
        # treatbot user (live-verified "Insufficient privileges").
        success, _ = self._run_cmd(
            ["sudo", "nmcli", "connection", "modify", name,
             "802-11-wireless.bssid", bssid or ""],
            timeout=10)
        if success:
            logger.info(f"BSSID pin {'set to ' + bssid if bssid else 'cleared'} on '{name}'")
        return success

    def reactivate_connection(self) -> bool:
        """Re-activate the current connection (applies a just-set BSSID pin)."""
        name = self.get_active_connection_name()
        if not name:
            return False
        with self._op_lock:
            success, _ = self._run_cmd(
                ["sudo", "nmcli", "connection", "up", name,
                 "ifname", self.interface], timeout=45)
        return success

    def _hostapd_running(self) -> bool:
        """True if hostapd is live on our config.

        pgrep exits 1 when nothing matches — that's the NORMAL WiFi-mode
        answer, not a command failure, so don't route it through _run_cmd's
        warning (it was flooding the journal every 30s from the WiFi monitor).
        """
        try:
            result = subprocess.run(
                ["pgrep", "-f", f"hostapd.*{HOSTAPD_CONF}"],
                capture_output=True, text=True, timeout=10)
            return result.returncode == 0
        except Exception:
            return False

    def is_ap_mode(self) -> bool:
        """True if the interface is really serving an AP right now.

        Answers from the live hostapd process, never from the bookkeeping flag
        alone. A failed AP rebuild used to leave _in_ap_mode True with hostapd
        dead, and every consumer (relay reconnect guard, WiFi monitor, scan
        cache) then believed the robot was hosting an AP until reboot — the
        robot silently dropped off the cloud with nothing in the journal.
        Reconcile the flag here so a stale one can never outlive its AP.
        """
        with self._op_lock:
            running = self._hostapd_running()
            if self._in_ap_mode and not running:
                logger.warning("AP flag stale — hostapd not running, clearing")
                self._in_ap_mode = False
            return running

    def has_associated_stations(self) -> bool:
        """True if any STA is associated to our AP, via `iw station dump` (L2).

        Unlike get_hotspot_clients() (which parses the ARP table and only sees a
        client *after* it has done DHCP/ARP), this reflects association the
        instant the phone connects. That closes the race where the WiFi monitor
        tore the AP down in the same second a phone associated — before it ever
        got an IP, so the ARP table was still empty.

        Only meaningful while in AP mode: on a station interface `iw station
        dump` lists the upstream router, so callers MUST gate this on AP mode.
        """
        success, output = self._run_cmd(
            ["iw", "dev", self.interface, "station", "dump"], timeout=5
        )
        if not success:
            return False
        present = any(line.strip().startswith("Station") for line in output.splitlines())
        if present:
            self.last_station_seen = time.monotonic()
        return present

    def station_seen_recently(self, grace_s: Optional[float] = None) -> bool:
        """True if a phone was associated to our AP within grace_s (default
        AP_STA_GRACE_S). Used by the WiFi monitor to hold the AP for a phone
        that went idle and dropped the no-internet network."""
        if self.last_station_seen is None:
            return False
        grace = self.AP_STA_GRACE_S if grace_s is None else grace_s
        return (time.monotonic() - self.last_station_seen) < grace

    def get_saved_ssids(self) -> List[str]:
        """SSIDs of saved WiFi profiles (profile name can differ from SSID)."""
        ssids = []
        for conn in self.get_saved_connections():
            name = conn.get('name')
            if not name:
                continue
            ok, out = self._run_nmcli(
                ["-g", "802-11-wireless.ssid", "connection", "show", name], timeout=5)
            ssid = out.strip() if ok else ""
            ssids.append(ssid or name)
        return ssids

    def known_network_in_cache(self) -> Optional[bool]:
        """Was any saved SSID visible in the scan cached just before AP mode?

        Returns None when there is no cache to judge from (caller should treat
        that as unknown and attempt normally). We cannot scan while hostapd
        owns the interface, so this is the only in-AP evidence of whether a
        teardown-and-rejoin has any chance of succeeding."""
        if not self._cached_networks:
            return None
        visible = {n.get('ssid') for n in self._cached_networks}
        try:
            saved = set(self.get_saved_ssids())
        except Exception:
            return None
        return bool(visible & saved)

    def get_active_ap_ssid(self) -> Optional[str]:
        """Return SSID of the currently running AP by parsing the hostapd config."""
        try:
            with open(HOSTAPD_CONF, 'r') as f:
                for line in f:
                    if line.startswith('ssid='):
                        return line.split('=', 1)[1].strip()
        except Exception:
            pass
        return None

    def _run_cmd(self, cmd: List[str], timeout: int = 30) -> Tuple[bool, str]:
        """Run a shell command and return (success, output)"""
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            output = result.stdout + result.stderr
            success = result.returncode == 0
            if not success:
                logger.warning(f"Command failed: {' '.join(cmd)}")
                logger.warning(f"Output: {output}")
            return success, output
        except subprocess.TimeoutExpired:
            logger.error(f"Command timed out: {' '.join(cmd)}")
            return False, "Command timed out"
        except Exception as e:
            logger.error(f"Command error: {e}")
            return False, str(e)

    def _run_nmcli(self, args: List[str], timeout: int = 30) -> Tuple[bool, str]:
        """Run nmcli (via sudo) and return (success, output).

        treatbot.service runs as `morgan` with NO login session, and polkit
        then answers `auth` (interactive) for every NetworkManager write —
        device disconnect, managed no/yes, wifi rescan, connection up/modify —
        and `no` for settings.modify.system. Every AP bring-up from the
        service was silently half-failing on this (2026-09-25 power-button
        cancel RCA: hostapd came up while NM kept wlan0 associated, so the
        phone got no DHCP lease and the relay reconnected over home WiFi).
        sudo is NOPASSWD for morgan and a no-op for wifi-provision (root);
        reads work either way.
        """
        return self._run_cmd(["sudo", "-n", "nmcli"] + args, timeout=timeout)

    def get_device_serial(self) -> str:
        """Get last 4 characters of device serial from /proc/cpuinfo"""
        try:
            with open('/proc/cpuinfo', 'r') as f:
                for line in f:
                    if line.startswith('Serial'):
                        serial = line.strip().split(':')[-1].strip()
                        return serial[-4:].upper()
        except Exception as e:
            logger.warning(f"Could not read serial: {e}")

        # Fallback: use part of MAC address
        try:
            success, output = self._run_nmcli([
                "-t", "-f", "GENERAL.HWADDR",
                "device", "show", self.interface
            ])
            if success and output:
                mac = output.strip().split(':')[-1].replace(':', '')
                return mac[-4:].upper()
        except:
            pass

        return "0000"

    def get_saved_connections(self) -> List[Dict]:
        """Get list of saved WiFi connections"""
        connections = []
        success, output = self._run_nmcli([
            "-t", "-f", "NAME,TYPE,DEVICE",
            "connection", "show"
        ])

        if not success:
            return connections

        for line in output.strip().split('\n'):
            if not line:
                continue
            parts = line.split(':')
            if len(parts) >= 2 and parts[1] == '802-11-wireless':
                connections.append({
                    'name': parts[0],
                    'type': 'wifi',
                    'device': parts[2] if len(parts) > 2 else ''
                })

        return connections

    def forget_connection(self, ssid: str) -> Tuple[bool, str]:
        """Delete a saved WiFi connection by SSID"""
        logger.info(f"Forgetting saved connection: {ssid}")
        success, output = self._run_nmcli(["connection", "delete", ssid])
        if success:
            logger.info(f"Deleted saved connection: {ssid}")
            return True, f"Forgot '{ssid}'"
        else:
            logger.warning(f"Failed to delete connection '{ssid}': {output}")
            return False, f"Could not forget '{ssid}'"

    def _saved_profile_targets(self, saved: List[Dict]) -> List[tuple]:
        """[(profile_name, ssid, hidden)] for saved WiFi profiles.

        Profile name and SSID can differ, and hidden profiles never appear in
        a scan, so both are needed to decide which profiles are worth a
        `connection up` attempt.
        """
        out = []
        for conn in saved:
            name = conn.get('name')
            if not name:
                continue
            ssid, hidden = name, False
            ok, raw = self._run_nmcli(
                ["-g", "802-11-wireless.ssid,802-11-wireless.hidden",
                 "connection", "show", name], timeout=5)
            if ok:
                lines = raw.strip().split('\n')
                if lines and lines[0].strip():
                    ssid = lines[0].strip().replace('\\:', ':')
                if len(lines) > 1:
                    hidden = lines[1].strip().lower() in ('yes', 'true', '1')
            out.append((name, ssid, hidden))
        return out

    def get_connection_status(self) -> Dict:
        """Get current WiFi connection status"""
        with self._op_lock:
            status = {
                'connected': False,
                'ssid': None,
                'ip_address': None,
                'signal': None,
                'state': 'disconnected'
            }

            # Check device state
            success, output = self._run_nmcli([
                "-t", "-f", "GENERAL.STATE,GENERAL.CONNECTION,IP4.ADDRESS",
                "device", "show", self.interface
            ])

            if not success:
                return status

            for line in output.strip().split('\n'):
                if ':' not in line:
                    continue
                key, _, value = line.partition(':')
                if 'STATE' in key and '100' in value:
                    status['connected'] = True
                    status['state'] = 'connected'
                elif 'CONNECTION' in key and value and value != '--':
                    status['ssid'] = value
                elif 'IP4.ADDRESS' in key and value:
                    # Extract IP from CIDR notation
                    status['ip_address'] = value.split('/')[0]

            # Get signal strength if connected
            if status['connected']:
                success, output = self._run_nmcli([
                    "-t", "-f", "IN-USE,SIGNAL,SSID",
                    "device", "wifi", "list", "ifname", self.interface
                ])
                if success:
                    for line in output.strip().split('\n'):
                        if line.startswith('*:'):
                            parts = line.split(':')
                            if len(parts) >= 2:
                                try:
                                    status['signal'] = int(parts[1])
                                except ValueError:
                                    pass

            return status

    def is_connected(self) -> bool:
        """Check if WiFi is connected to any network"""
        return self.get_connection_status()['connected']

    def try_connect_known(self, timeout: int = 15) -> bool:
        """Try to connect to any known WiFi network"""
        with self._op_lock:
            logger.info("Attempting to connect to known WiFi networks...")

            # First check if already connected (RLock allows nested acquisition)
            if self.is_connected():
                logger.info("Already connected to WiFi")
                return True

            # Get saved connections
            saved = self.get_saved_connections()
            if not saved:
                logger.info("No saved WiFi connections found")
                return False

            logger.info(f"Found {len(saved)} saved WiFi connections")

            nmcli_timeout = min(timeout, 10)

            # Scan FIRST and only bring up profiles whose SSID is actually in
            # range. `nmcli connection up` on an out-of-range profile does not
            # fail fast — it sits until our timeout — so the old blind loop over
            # every saved profile burned ~110 s (10 profiles x 10 s) and logged
            # a "Command timed out" ERROR for each before the setup AP could
            # even come up (2026-10-23 boot at a new location). Hidden-SSID
            # profiles never show in a scan, so they are always attempted.
            visible = {n['ssid']: n.get('signal', 0) for n in self._do_scan()}
            targets = self._saved_profile_targets(saved)
            if visible:
                candidates = [(name, ssid) for (name, ssid, hidden) in targets
                              if ssid in visible or hidden]
                candidates.sort(key=lambda t: visible.get(t[1], -1), reverse=True)
                if not candidates:
                    logger.info(
                        f"None of the {len(targets)} saved networks are in range "
                        f"(scan saw {len(visible)} SSIDs) — skipping connect attempts")
                    return False
                logger.info(f"Saved networks in range: {[ssid for _, ssid in candidates]}")
            else:
                logger.warning("Scan returned no networks — trying every saved profile")
                candidates = [(name, ssid) for (name, ssid, _hidden) in targets]

            # Reactivate a saved profile *by name* first. Coming out of AP mode,
            # wlan0 has no active profile, so a bare `nmcli device connect wlan0`
            # fails with "A 'wireless' setting is required if no AP path was
            # given" (NM has nothing to auto-pick) — the exact error that left
            # the robot stranded for ~40s during the demo. Bringing a saved
            # connection up by name avoids it and is what actually recovers WiFi.
            for name, _ssid in candidates:
                ok, _out = self._run_nmcli(
                    ["connection", "up", name, "ifname", self.interface],
                    timeout=nmcli_timeout
                )
                if ok and self.is_connected():
                    status = self.get_connection_status()
                    logger.info(f"Connected to {status['ssid']} ({status['ip_address']}) via '{name}'")
                    return True

            # Fall back to letting NM auto-pick an in-range autoconnect profile.
            success, output = self._run_nmcli(
                ["device", "connect", self.interface],
                timeout=nmcli_timeout
            )

            if success:
                status = self.get_connection_status()
                logger.info(f"Connected to {status['ssid']} ({status['ip_address']})")
                return True

            # If nmcli says no network found, fail immediately - no point polling
            if "could not be found" in output.lower() or "timed out" in output.lower():
                logger.info("No known WiFi networks in range - skipping wait")
                return False

            # Poll for connection for remaining time (nmcli may have started a bg connect)
            start_time = time.time()
            remaining = timeout - nmcli_timeout
            while time.time() - start_time < remaining:
                if self.is_connected():
                    status = self.get_connection_status()
                    logger.info(f"Connected to {status['ssid']} ({status['ip_address']})")
                    return True
                time.sleep(2)

            logger.warning(f"Failed to connect to any known network within {timeout}s")
            return False

    def scan_networks(self) -> List[Dict]:
        """Scan for available WiFi networks (returns cached results in AP mode)"""
        if self._in_ap_mode:
            logger.info(f"In AP mode - returning {len(self._cached_networks)} cached networks")
            return self._cached_networks
        return self._do_scan()

    def cached_scan(self) -> Dict:
        """Last scan result held for AP mode, with its age and whether a
        scan from the AP is running now. Never touches the interface."""
        return {
            'networks': list(self._cached_networks),
            'scanned_at': self._cached_at,
            'scanning': self._ap_scan_running,
            'error': self._ap_scan_error,
        }

    def rescan_from_ap_in_background(self, delay_s: float = 1.0) -> bool:
        """Fresh scan while hosting the AP: AP down, scan, the same AP back up.

        The radio cannot scan while hostapd holds it, so the AP is gone for
        about 15-20 s and the phone that asked loses its connection. The
        result is therefore kept (cached_scan()) for the phone to read once it
        is back, instead of being returned to a request that cannot survive.
        Returns False if a scan is already running. delay_s lets the HTTP
        reply that started this reach the phone before the AP drops.
        """
        with self._job_lock:
            if self._ap_scan_running:
                return False
            self._ap_scan_running = True
            self._ap_scan_error = None
        threading.Thread(target=self._rescan_from_ap, args=(delay_s,),
                         name="ApRescan", daemon=True).start()
        return True

    def _rescan_from_ap(self, delay_s: float) -> None:
        try:
            time.sleep(delay_s)
            # One lock for the whole cycle: the WiFi monitor waits instead of
            # seeing "no AP" halfway through and starting its own recovery.
            with self._op_lock:
                if not self.is_ap_mode():
                    self._ap_scan_error = "hotspot was no longer running"
                    return
                deliberate = self.ap_deliberate   # _cleanup_ap() clears it
                previous = list(self._cached_networks)
                logger.info("[LOCAL] WiFi scan from AP mode: AP down, scan, AP back up")
                self.stop_hotspot()
                networks = self._do_scan()
                if not networks:
                    time.sleep(2)             # NM had only just taken the radio back
                    networks = self._do_scan()
                if not networks:
                    self._ap_scan_error = "scan found no networks"
                    networks = previous       # an old list beats an empty one
                ssid = self.get_ap_ssid()
                ok = self.start_demo_hotspot(ssid=ssid, password=self.AP_PASSWORD,
                                             networks=networks)
                if not ok:
                    logger.warning("[LOCAL] AP did not come back after scan, retrying once")
                    ok = self.start_demo_hotspot(ssid=ssid, password=self.AP_PASSWORD,
                                                 networks=networks)
                if ok:
                    self.ap_deliberate = deliberate
                    # A phone was on the AP a moment ago and is coming back for
                    # the list: hold the AP for the usual station grace period.
                    self.last_station_seen = time.monotonic()
                    logger.info(f"[LOCAL] AP back up after scan ({len(networks)} networks)")
                else:
                    self._ap_scan_error = "hotspot failed to restart after the scan"
                    logger.error("[LOCAL] AP failed to restart after scan")
        except Exception as e:
            self._ap_scan_error = str(e)
            logger.error(f"[LOCAL] Scan from AP mode failed: {e}")
        finally:
            self._ap_scan_running = False

    def _do_scan(self) -> List[Dict]:
        """Actually perform WiFi scan via nmcli"""
        networks = []

        # Rescan first
        self._run_nmcli(["device", "wifi", "rescan", "ifname", self.interface], timeout=10)
        time.sleep(2)  # Give time for scan to complete

        # Get scan results
        success, output = self._run_nmcli([
            "-t", "-f", "SSID,SIGNAL,SECURITY,BSSID",
            "device", "wifi", "list", "ifname", self.interface
        ])

        if not success:
            logger.error("Failed to scan networks")
            return networks

        seen_ssids = set()
        for line in output.strip().split('\n'):
            if not line:
                continue
            parts = line.split(':')
            if len(parts) >= 3:
                ssid = parts[0]
                if not ssid or ssid in seen_ssids:
                    continue
                seen_ssids.add(ssid)

                try:
                    signal = int(parts[1])
                except ValueError:
                    signal = 0

                security = parts[2] if parts[2] else 'Open'

                networks.append({
                    'ssid': ssid,
                    'signal': signal,
                    'security': security,
                    'secured': security != 'Open' and security != ''
                })

        # Sort by signal strength
        networks.sort(key=lambda x: x['signal'], reverse=True)
        return networks

    def _wait_for_ssid_in_scan(self, ssid: str, timeout: int = 30) -> bool:
        """Poll NM scan results until target SSID appears (after AP→client switch)"""
        logger.info(f"Waiting for '{ssid}' to appear in scan results (timeout={timeout}s)...")
        start = time.time()
        attempt = 0
        while time.time() - start < timeout:
            attempt += 1
            # Trigger a rescan
            self._run_nmcli(
                ["device", "wifi", "rescan", "ifname", self.interface],
                timeout=10
            )
            time.sleep(3)
            # Check scan results for target SSID
            success, output = self._run_nmcli([
                "-t", "-f", "SSID",
                "device", "wifi", "list", "ifname", self.interface
            ])
            if success:
                ssids = [line.strip() for line in output.strip().split('\n') if line.strip()]
                if ssid in ssids:
                    elapsed = time.time() - start
                    logger.info(f"Found '{ssid}' in scan results after {elapsed:.1f}s (attempt {attempt})")
                    return True
                # Log what we ARE seeing on first and last attempts for debugging
                if attempt == 1 or time.time() - start > timeout - 5:
                    logger.info(f"Scan attempt {attempt}: {len(ssids)} networks visible, target '{ssid}' not found")
                    if attempt == 1 and ssids:
                        logger.info(f"  Sample SSIDs: {ssids[:5]}")
                else:
                    logger.debug(f"Scan attempt {attempt}: {len(ssids)} networks, '{ssid}' not yet found")
            else:
                logger.warning(f"Scan attempt {attempt}: nmcli wifi list failed (NM may not be ready)")

        logger.warning(f"SSID '{ssid}' not found after {timeout}s ({attempt} attempts)")
        return False

    # ── AP interface resilience + cross-user file handling ───────────

    def _sudo_rm(self, path: str):
        """Remove a file that may be root-owned.

        wifi-provision.service runs as root and creates /tmp/wimz-*.conf and
        .pid files owned by root. The treatbot app runs as 'morgan', so a plain
        os.remove()/open('w') on those files raises EPERM and the AP can never
        be rebuilt. Removing via sudo lets either user manage the AP.
        """
        try:
            self._run_cmd(["sudo", "rm", "-f", path])
        except Exception as e:
            logger.debug(f"_sudo_rm({path}) failed: {e}")

    def _cache_wifi_driver(self):
        """Remember the kernel module backing wlanX while it still exists, so
        _ensure_interface_ready() can reload the right driver if the netdev is
        torn down by a failed hostapd AP-mode init."""
        if self._wifi_driver:
            return
        try:
            link = os.path.realpath(
                f"/sys/class/net/{self.interface}/device/driver/module"
            )
            mod = os.path.basename(link)
            if mod and mod != "module":
                self._wifi_driver = mod
                logger.info(f"WiFi driver module: {mod}")
        except Exception as e:
            logger.debug(f"Could not detect WiFi driver: {e}")

    def _interface_present(self) -> bool:
        """True if the wlan netdev currently exists in the kernel."""
        return os.path.exists(f"/sys/class/net/{self.interface}")

    def _wait_for_interface(self, timeout: int) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._interface_present():
                logger.info(f"{self.interface} present again")
                time.sleep(1)  # let the netdev settle
                return True
            time.sleep(1)
        return False

    def _reclaim_for_ap(self) -> bool:
        """Put a freshly-recovered interface back into AP-ready (unmanaged) state."""
        self._run_nmcli(["device", "disconnect", self.interface])
        self._run_nmcli(["device", "set", self.interface, "managed", "no"])
        time.sleep(0.5)
        return True

    def _ensure_interface_ready(self, timeout: int = 15) -> bool:
        """Make sure wlanX exists before AP setup; recover it if it vanished.

        A failed hostapd nl80211 AP-mode init can leave the brcmfmac/rtw88
        netdev torn down ('Could not read interface flags: No such device'),
        after which every later command fails and the AP can't be rebuilt.
        Bring the interface back so AP bring-up always starts from a live
        device.
        """
        if self._interface_present():
            return True

        logger.warning(f"{self.interface} missing — attempting recovery")

        # 1) Let NetworkManager re-probe / power the radio back on
        self._run_nmcli(["radio", "wifi", "on"])
        self._run_nmcli(["device", "set", self.interface, "managed", "yes"])
        if self._wait_for_interface(timeout):
            return self._reclaim_for_ap()

        # 2) Last resort: reload the WiFi driver module
        if self._wifi_driver:
            logger.warning(f"Reloading WiFi driver {self._wifi_driver}")
            self._run_cmd(["sudo", "modprobe", "-r", self._wifi_driver])
            time.sleep(2)
            self._run_cmd(["sudo", "modprobe", self._wifi_driver])
            if self._wait_for_interface(timeout):
                return self._reclaim_for_ap()

        logger.error(f"{self.interface} could not be recovered")
        return False

    def _start_hostapd_with_retry(self, attempts: int = 3) -> bool:
        """Configure the interface IP and start hostapd, retrying on failure.

        AP-mode nl80211 init can fail intermittently if hostapd grabs the
        interface mid-transition. Each retry re-settles (and recovers) the
        interface before trying again. Assumes HOSTAPD_CONF is already written.
        """
        for attempt in range(1, attempts + 1):
            if not self._ensure_interface_ready():
                logger.error("Interface unavailable — cannot start hostapd")
                return False

            # Static AP IP on the interface
            self._run_cmd(["sudo", "ip", "addr", "flush", "dev", self.interface])
            self._run_cmd(["sudo", "ip", "addr", "add", f"{self.HOTSPOT_IP}/24", "dev", self.interface])
            self._run_cmd(["sudo", "ip", "link", "set", self.interface, "up"])
            time.sleep(1.5)  # let the driver settle before AP-mode init

            success, output = self._run_cmd(
                ["sudo", "hostapd", "-B", "-P", HOSTAPD_PID, HOSTAPD_CONF],
                timeout=15
            )
            if success:
                logger.info(f"hostapd started (attempt {attempt}/{attempts})")
                return True

            first = output.strip().splitlines()[0] if output.strip() else "unknown error"
            logger.warning(f"hostapd attempt {attempt}/{attempts} failed: {first}")

            # Clean up the half-started hostapd + cycle the interface before retry
            self._run_cmd(["sudo", "pkill", "-f", f"hostapd.*{HOSTAPD_CONF}"])
            time.sleep(0.5)
            self._run_cmd(["sudo", "ip", "link", "set", self.interface, "down"])
            time.sleep(1)
            self._run_cmd(["sudo", "ip", "link", "set", self.interface, "up"])
            time.sleep(2)

        logger.error(f"hostapd failed to start after {attempts} attempts")
        return False

    def _demo_hostapd_conf(self, ssid: str, password: str, band: str) -> str:
        """Build the demo AP hostapd.conf for a given band.

        band='5g' → 5 GHz ch36 (non-DFS in US), 802.11n HT40, WMM on: far more
        airtime + lower latency, which is what the laggy driving needed.
        band='2g' → 2.4 GHz ch6 fallback for older phones / longer range.

        WMM (wmm_enabled=1) is on for both — it's required for 802.11n rates and
        enables 802.11e airtime QoS so small control packets aren't stuck behind
        bulk video.
        """
        if band == "5g":
            radio = (
                "country_code=US\n"
                "ieee80211d=1\n"
                "hw_mode=a\n"
                "channel=36\n"
                "ieee80211n=1\n"
                "ht_capab=[HT40+][SHORT-GI-40]\n"
            )
        else:
            radio = (
                "hw_mode=g\n"
                "channel=6\n"
                "ieee80211n=1\n"
                "ht_capab=[HT40+][SHORT-GI-20]\n"
            )
        return (
            f"interface={self.interface}\n"
            "driver=nl80211\n"
            f"ssid={ssid}\n"
            f"{radio}"
            "wmm_enabled=1\n"
            # Idle-phone tolerance. Defaults kick a power-saving phone that
            # stops ACKing (disassoc_low_ack=1) or goes quiet for 300 s
            # (ap_max_inactivity + inactivity poll). A phone sitting idle on
            # a no-internet AP does both; let it stay associated for an hour
            # and never deauth it for weak ACKs.
            "disassoc_low_ack=0\n"
            "ap_max_inactivity=3600\n"
            "skip_inactivity_poll=1\n"
            "macaddr_acl=0\n"
            "auth_algs=1\n"
            "ignore_broadcast_ssid=0\n"
            "wpa=2\n"
            f"wpa_passphrase={password}\n"
            "wpa_key_mgmt=WPA-PSK\n"
            "rsn_pairwise=CCMP\n"
        )

    def start_demo_hotspot(self, ssid: str, password: str,
                           networks: Optional[List[Dict]] = None) -> bool:
        """Start a clean WiFi AP for direct robot control (no captive portal, no DNS hijack).

        ssid/password are required on purpose: callers must pass
        get_ap_ssid()/AP_PASSWORD so every AP scenario raises the SAME network
        (a missed caller fails loudly instead of silently raising a stray SSID).

        Unlike start_hotspot(), this creates a plain WiFi network:
        - No DNS redirect (address=/#/...)
        - DHCP range limited to 192.168.4.10-50
        - Designed for the app to connect directly to treatbot at 192.168.4.1:8000
        """
        with self._op_lock:
            logger.info(f"[LOCAL] Starting demo hotspot: {ssid}")

            # Cache scan results before taking over the interface (a caller
            # that has just scanned passes its list in `networks` instead).
            if networks is None:
                logger.info("Caching WiFi scan results before demo AP mode...")
                networks = self._do_scan()
            self._cached_networks = networks
            self._cached_at = time.time()
            logger.info(f"Cached {len(self._cached_networks)} networks")

            # Recover the interface if a prior AP attempt tore it down, then
            # release it from NetworkManager for AP mode.
            self._cache_wifi_driver()
            self._ensure_interface_ready()
            self._run_nmcli(["device", "disconnect", self.interface])
            self._run_nmcli(["device", "set", self.interface, "managed", "no"])
            time.sleep(0.5)

            # Clear any root-owned stale hostapd config first (so a morgan-run
            # caller can overwrite a file the root wifi-provision service made).
            # The per-band config is written in the bring-up loop below.
            self._sudo_rm(HOSTAPD_CONF)

            # Write dnsmasq config — DHCP only, NO DNS hijack
            dnsmasq_config = f"""interface={self.interface}
bind-interfaces
dhcp-range=192.168.4.10,192.168.4.50,255.255.255.0,24h
"""
            self._sudo_rm(DNSMASQ_CONF)
            try:
                with open(DNSMASQ_CONF, 'w') as f:
                    f.write(dnsmasq_config)
            except Exception as e:
                logger.error(f"Failed to write dnsmasq config: {e}")
                return False

            # Bring the AP up. Prefer 5 GHz ch36 (non-DFS): far more airtime and
            # much lower latency than 2.4 GHz ch6, which drowned drive commands
            # behind the video stream and made driving laggy/dangerous. Fall back
            # to 2.4 GHz if 5 GHz won't start (older phone, range, regulatory).
            started = False
            for band, label in (("5g", "5 GHz ch36"), ("2g", "2.4 GHz ch6")):
                try:
                    with open(HOSTAPD_CONF, 'w') as f:
                        f.write(self._demo_hostapd_conf(ssid, password, band))
                except Exception as e:
                    logger.error(f"Failed to write hostapd config: {e}")
                    self._cleanup_ap()
                    return False
                logger.info(f"[LOCAL] Bringing up demo AP on {label}...")
                if self._start_hostapd_with_retry(attempts=2 if band == "5g" else 3):
                    logger.info(f"[LOCAL] Demo AP hostapd up on {label}")
                    started = True
                    break
                logger.warning(f"[LOCAL] {label} AP failed to start — trying next band")
            if not started:
                logger.error("Failed to start hostapd for demo AP on any band")
                self._cleanup_ap()
                return False

            # Start dnsmasq for DHCP only. dnsmasq binds the interface
            # exclusively and exits with "unknown interface wlan0" if it races
            # a netdev that hostapd is still re-creating — seen on an AP
            # rebuild. Confirm the interface is there before binding it.
            if not self._interface_present():
                logger.info(f"Waiting for {self.interface} before dnsmasq...")
                deadline = time.time() + 5
                while time.time() < deadline and not self._interface_present():
                    time.sleep(0.25)
                if not self._interface_present():
                    logger.warning(
                        f"{self.interface} still missing — dnsmasq may fail")
                else:
                    time.sleep(0.5)  # let the netdev settle

            self._run_cmd(["sudo", "pkill", "-f", f"dnsmasq.*{DNSMASQ_CONF}"])
            time.sleep(0.3)

            success, output = self._run_cmd([
                "sudo", "dnsmasq", "-C", DNSMASQ_CONF, "--pid-file=" + DNSMASQ_PID
            ], timeout=10)

            if not success:
                logger.error(f"Failed to start dnsmasq: {output}")
                self._cleanup_ap()
                return False

            logger.info(f"[LOCAL] Demo hotspot started: {ssid} @ {self.HOTSPOT_IP}")
            self._in_ap_mode = True
            return True

    def start_hotspot(self, ssid: str, password: str) -> bool:
        """Start WiFi hotspot using hostapd + dnsmasq (bypasses NM's broken AP mode)"""
        with self._op_lock:
            logger.info(f"Starting hotspot: {ssid}")

            # Cache scan results BEFORE we take over the interface
            # (can't scan while in AP mode)
            logger.info("Caching WiFi scan results before AP mode...")
            self._cached_networks = self._do_scan()
            self._cached_at = time.time()
            logger.info(f"Cached {len(self._cached_networks)} networks")

            # Recover the interface if a prior AP attempt tore it down, then
            # release it from NetworkManager for AP mode.
            self._cache_wifi_driver()
            self._ensure_interface_ready()
            self._run_nmcli(["device", "disconnect", self.interface])
            self._run_nmcli(["device", "set", self.interface, "managed", "no"])
            time.sleep(0.5)

            # Write hostapd config (clear any root-owned stale copy first)
            hostapd_config = f"""interface={self.interface}
driver=nl80211
ssid={ssid}
hw_mode=g
channel=6
wmm_enabled=0
macaddr_acl=0
auth_algs=1
ignore_broadcast_ssid=0
wpa=2
wpa_passphrase={password}
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
"""
            self._sudo_rm(HOSTAPD_CONF)
            try:
                with open(HOSTAPD_CONF, 'w') as f:
                    f.write(hostapd_config)
                logger.info("hostapd config written")
            except Exception as e:
                logger.error(f"Failed to write hostapd config: {e}")
                return False

            # Write dnsmasq config (DHCP + DNS hijack for captive portal)
            dnsmasq_config = f"""interface={self.interface}
bind-interfaces
dhcp-range=192.168.4.10,192.168.4.100,255.255.255.0,24h
address=/#/{self.HOTSPOT_IP}
"""
            self._sudo_rm(DNSMASQ_CONF)
            try:
                with open(DNSMASQ_CONF, 'w') as f:
                    f.write(dnsmasq_config)
                logger.info("dnsmasq config written")
            except Exception as e:
                logger.error(f"Failed to write dnsmasq config: {e}")
                return False

            # Configure interface + start hostapd (with retry/recovery)
            if not self._start_hostapd_with_retry():
                logger.error("Failed to start hostapd")
                self._cleanup_ap()
                return False

            logger.info("hostapd started")

            # Start dnsmasq for DHCP + DNS — kill any existing first
            self._run_cmd(["sudo", "pkill", "-f", f"dnsmasq.*{DNSMASQ_CONF}"])
            time.sleep(0.3)

            success, output = self._run_cmd([
                "sudo", "dnsmasq", "-C", DNSMASQ_CONF, "--pid-file=" + DNSMASQ_PID
            ], timeout=10)

            if not success:
                logger.error(f"Failed to start dnsmasq: {output}")
                self._cleanup_ap()
                return False

            logger.info("dnsmasq started (DHCP + DNS)")
            logger.info(f"Hotspot started: {ssid} @ {self.HOTSPOT_IP}")
            self._in_ap_mode = True
            return True

    def _cleanup_ap(self):
        """Kill hostapd and dnsmasq, clean up config files.

        Clears _in_ap_mode first: this runs from every failure return in
        start_hotspot()/start_demo_hotspot() as well as from stop_hotspot(),
        and after it the AP is definitively down. Leaving the flag set here is
        what poisoned is_ap_mode() for the rest of the boot.
        """
        self._in_ap_mode = False
        self.ap_deliberate = False

        # Stop hostapd and dnsmasq via their PID files
        for pidfile in [HOSTAPD_PID, DNSMASQ_PID]:
            try:
                with open(pidfile, 'r') as f:
                    pid = f.read().strip()
                # Use sudo kill since these run as root
                self._run_cmd(["sudo", "kill", pid])
                logger.info(f"Stopped process {pid} ({pidfile})")
            except (FileNotFoundError, ValueError):
                pass

        # Fallback: pkill
        self._run_cmd(["sudo", "pkill", "-f", f"hostapd.*{HOSTAPD_CONF}"])
        self._run_cmd(["sudo", "pkill", "-f", f"dnsmasq.*{DNSMASQ_CONF}"])
        time.sleep(0.5)

        # Clean up config/PID files. These may be root-owned (created by the
        # root-run wifi-provision.service), so remove via sudo — a plain
        # os.remove() as 'morgan' would raise EPERM and leave stale configs.
        for path in [HOSTAPD_CONF, DNSMASQ_CONF, HOSTAPD_PID, DNSMASQ_PID]:
            self._sudo_rm(path)

    def _wait_for_nm_ready(self, timeout: int = 20) -> bool:
        """Wait for NetworkManager to show wlan0 in a scannable state (disconnected)"""
        logger.info(f"Waiting for NetworkManager to be ready (timeout={timeout}s)...")
        start = time.time()
        while time.time() - start < timeout:
            success, output = self._run_nmcli([
                "-t", "-f", "DEVICE,STATE",
                "device", "status"
            ])
            if success:
                for line in output.strip().split('\n'):
                    parts = line.split(':')
                    if len(parts) >= 2 and parts[0] == self.interface:
                        state = parts[1].strip()
                        if state in ("disconnected", "connected"):
                            elapsed = time.time() - start
                            logger.info(f"NM ready: wlan0 state={state} after {elapsed:.1f}s")
                            return True
                        logger.debug(f"NM device state: {state} (waiting for disconnected/connected)")
            time.sleep(1)

        logger.warning(f"NM not ready after {timeout}s")
        return False

    def stop_hotspot(self) -> bool:
        """Stop WiFi hotspot and return to client mode"""
        with self._op_lock:
            logger.info("Stopping hotspot...")

            # Stop hostapd and dnsmasq
            self._cleanup_ap()

            # Flush interface IP
            self._run_cmd(["sudo", "ip", "addr", "flush", "dev", self.interface])

            # Cycle interface down/up to force driver out of AP mode at kernel level
            # Without this, the wireless driver stays in AP mode and NM scans fail
            logger.info("Cycling interface to force station mode...")
            self._run_cmd(["sudo", "ip", "link", "set", self.interface, "down"])
            time.sleep(0.5)
            self._run_cmd(["sudo", "ip", "link", "set", self.interface, "up"])
            time.sleep(1)

            # Return interface to NetworkManager control
            self._run_nmcli(["device", "set", self.interface, "managed", "yes"])

            # Wait for NM to actually reclaim the interface and be ready to scan
            self._wait_for_nm_ready(timeout=20)

            logger.info("Hotspot stopped")
            self._in_ap_mode = False
            return True

    def save_credentials(self, ssid: str, password: str) -> Dict:
        """
        Save WiFi credentials and test connection.
        Returns dict with: success, message, has_internet, should_restart_ap
        """
        logger.info(f"Saving credentials for: {ssid}")
        result = {
            "success": False,
            "message": "",
            "has_internet": False,
            "should_restart_ap": False
        }

        # Stop hotspot if running (this now cycles the interface and waits for NM)
        self.stop_hotspot()

        # Wait for target SSID to appear in scan results
        ssid_found = self._wait_for_ssid_in_scan(ssid, timeout=30)
        if not ssid_found:
            logger.warning(f"SSID '{ssid}' not in scan results — attempting connect anyway")

        # Replace any existing profile with this name. Only delete when one
        # exists — the unconditional delete logged an "unknown connection"
        # WARNING on every first-time connect, which read as a failure.
        if any(c.get('name') == ssid for c in self.get_saved_connections()):
            self._run_nmcli(["connection", "delete", ssid])
            time.sleep(1)

        # Create new connection
        success, output = self._run_nmcli([
            "device", "wifi", "connect", ssid,
            "password", password,
            "ifname", self.interface
        ], timeout=30)

        if not success:
            logger.error(f"Failed to connect: {output}")
            # Check if it's an auth failure
            if "secrets were required" in output.lower() or "no secrets" in output.lower():
                result["message"] = "Wrong password. Please try again."
            elif "not found" in output.lower():
                result["message"] = "Network not found. It may be out of range."
            else:
                result["message"] = "Connection failed. Please try again."
            result["should_restart_ap"] = True
            return result

        # Wait for connection
        time.sleep(3)

        if not self.is_connected():
            logger.warning("Connection failed after credentials accepted")
            result["message"] = "Could not connect. Password may be wrong."
            result["should_restart_ap"] = True
            return result

        status = self.get_connection_status()
        logger.info(f"Connected to {ssid} ({status['ip_address']})")

        # Pin dual-band SSIDs to 5 GHz. The rtw88 dongle silently loses inbound
        # LAN traffic while it band-flaps between 2.4/5 GHz BSSIDs of the same
        # SSID — outbound (relay/internet) still works, so the failure is
        # invisible from the app side. Single-band networks are left alone.
        if self._ssid_has_5ghz(ssid):
            ok, out = self._run_nmcli([
                "connection", "modify", ssid,
                "802-11-wireless.band", "a"
            ])
            if ok:
                logger.info(f"Pinned '{ssid}' to 5 GHz (dual-band SSID)")
            else:
                logger.warning(f"Could not pin '{ssid}' to 5 GHz: {out}")

        # Test internet connectivity
        has_internet = self.check_internet()
        result["has_internet"] = has_internet

        if has_internet:
            result["success"] = True
            result["message"] = f"Connected to {ssid} with internet access!"
        else:
            result["success"] = True  # WiFi connected, just no internet
            result["message"] = f"Connected to {ssid} but no internet detected. Proceeding anyway."

        return result

    # ── Background credential connect (captive portal + /system/wifi/connect) ──
    # save_credentials() tears the AP down as its first step, which kicks the
    # phone that just POSTed the credentials off our network — so an inline
    # response never reached it (the page showed "Connection failed", the app
    # showed a generic error, and a correct password looked wrong). Answer the
    # HTTP request immediately, then connect on a worker thread and keep the
    # outcome here for GET .../connect/status once the phone can reach us again
    # (home WiFi on success; the restarted setup AP on failure).
    CONNECT_RESPONSE_GRACE_S = 1.5   # let the HTTP response leave before the AP drops

    def connect_in_background(self, ssid: str, password: str,
                              on_success: Optional[Callable] = None,
                              restart_ap: Optional[Callable] = None):
        """Start save_credentials() on a worker thread; return (started, job)."""
        with self._job_lock:
            job = self._connect_job
            if job and job['state'] == 'connecting':
                return False, dict(job)
            self._connect_job = {
                'ssid': ssid, 'state': 'connecting', 'started': time.time(),
                'finished': None, 'success': None, 'message': '',
                'has_internet': None, 'ap_restarted': False,
            }
            job = dict(self._connect_job)
        threading.Thread(
            target=self._connect_worker, args=(ssid, password, on_success, restart_ap),
            daemon=True, name="wifi-connect").start()
        return True, job

    def _connect_worker(self, ssid: str, password: str,
                        on_success: Optional[Callable], restart_ap: Optional[Callable]):
        time.sleep(self.CONNECT_RESPONSE_GRACE_S)
        try:
            result = self.save_credentials(ssid, password)
        except Exception as e:
            logger.error(f"Background connect to '{ssid}' crashed: {e}")
            result = {"success": False, "message": f"Error: {e}",
                      "has_internet": False, "should_restart_ap": True}

        ap_restarted = False
        if result.get("success"):
            if on_success:
                try:
                    on_success(ssid, result)
                except Exception as e:
                    logger.warning(f"connect on_success callback failed: {e}")
        else:
            logger.warning(f"Connect to '{ssid}' failed: {result.get('message')}")
            if result.get("should_restart_ap"):
                logger.info("Restarting setup AP so the phone can try again...")
                try:
                    if restart_ap:
                        ap_restarted = bool(restart_ap())
                    else:
                        ap_restarted = bool(self.start_hotspot(self.get_ap_ssid(), self.AP_PASSWORD))
                except Exception as e:
                    logger.error(f"Setup AP restart failed: {e}")

        with self._job_lock:
            if self._connect_job and self._connect_job.get('ssid') == ssid:
                self._connect_job.update(
                    state='done', finished=time.time(),
                    success=bool(result.get("success")), message=result.get("message", ""),
                    has_internet=result.get("has_internet"), ap_restarted=ap_restarted)

    def get_connect_job(self) -> Optional[Dict]:
        """Copy of the last background connect job, or None."""
        with self._job_lock:
            return dict(self._connect_job) if self._connect_job else None

    def _ssid_has_5ghz(self, ssid: str) -> bool:
        """Return True if any visible BSSID for this SSID is on 5 GHz."""
        self._run_nmcli(["device", "wifi", "rescan", "ifname", self.interface], timeout=10)
        time.sleep(3)
        success, output = self._run_nmcli([
            "-t", "-f", "SSID,FREQ",
            "device", "wifi", "list", "ifname", self.interface, "--rescan", "no"
        ])
        if not success:
            return False
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            idx = line.rfind(':')
            if idx < 0:
                continue
            scanned_ssid = line[:idx].replace('\\:', ':')
            try:
                freq_mhz = int(line[idx + 1:].strip().split()[0])
            except (ValueError, IndexError):
                continue
            if scanned_ssid == ssid and 4900 <= freq_mhz <= 5900:
                return True
        return False

    def check_internet(self, timeout: int = 5) -> bool:
        """Check if we have internet connectivity"""
        # Try to ping a reliable host
        success, _ = self._run_cmd(
            ["ping", "-c", "1", "-W", str(timeout), "8.8.8.8"],
            timeout=timeout + 2
        )
        if success:
            logger.info("Internet connectivity confirmed")
            return True

        # Fallback: try DNS resolution
        success, _ = self._run_cmd(
            ["host", "-W", str(timeout), "google.com"],
            timeout=timeout + 2
        )
        if success:
            logger.info("DNS working, internet likely available")
            return True

        logger.warning("No internet connectivity detected")
        return False

    def get_hotspot_clients(self) -> List[Dict]:
        """Get list of clients connected to hotspot"""
        clients = []
        try:
            # Check ARP table for connected clients
            result = subprocess.run(
                ["arp", "-n"],
                capture_output=True,
                text=True,
                timeout=5
            )
            for line in result.stdout.strip().split('\n')[1:]:  # Skip header
                parts = line.split()
                if len(parts) >= 3 and parts[0].startswith('192.168.4.'):
                    clients.append({
                        'ip': parts[0],
                        'mac': parts[2] if len(parts) > 2 else 'unknown'
                    })
        except Exception as e:
            logger.warning(f"Could not get hotspot clients: {e}")

        return clients


# Test function
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    wifi = WiFiManager()

    print(f"Device serial: {wifi.get_device_serial()}")
    print(f"Connection status: {wifi.get_connection_status()}")
    print(f"Saved connections: {wifi.get_saved_connections()}")

    print("\nScanning for networks...")
    networks = wifi.scan_networks()
    for net in networks[:5]:
        print(f"  {net['ssid']}: {net['signal']}% ({net['security']})")
