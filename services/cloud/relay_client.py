#!/usr/bin/env python3
"""
Cloud Relay WebSocket Client for WIM-Z

Maintains persistent connection to the cloud relay server for:
- WebRTC signaling (video streaming to mobile app)
- Command forwarding
- Event broadcasting
"""

import asyncio
import hashlib
import hmac
import traceback
import sys
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass

import aiohttp
from collections import deque

from core.bus import get_bus, CloudEvent
from core.state import get_state, SystemMode

# Robot version for connection announcement
ROBOT_VERSION = "1.0.0"


@dataclass
class RelayConfig:
    """Cloud relay configuration"""
    enabled: bool = False
    relay_url: str = "wss://api.wimzai.com/ws/device"
    device_id: str = ""
    device_secret: str = ""
    reconnect_delay: float = 5.0
    heartbeat_interval: float = 30.0
    connect_timeout: float = 10.0


class RelayClient:
    """
    WebSocket client for cloud relay server

    Handles:
    - Authentication via HMAC signature
    - WebRTC signaling messages
    - Command forwarding to robot
    - Event broadcasting to cloud
    - Auto-reconnection on disconnect
    """

    def __init__(self, config: RelayConfig):
        self.config = config
        self.logger = logging.getLogger('RelayClient')
        self.bus = get_bus()
        self.state = get_state()

        # Connection state
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._connected = False
        self._running = False
        # True while _reconnect_loop is deferring on a local AP, so the
        # deferral logs once per episode instead of never (silent) or every
        # 15s (spam).
        self._ap_defer_logged = False
        # webrtc_close for sessions this robot never created (see
        # _note_unknown_close): monotonic timestamps + last self-heal time.
        self._unknown_close_times: deque = deque(maxlen=32)
        self._last_unknown_close_reset = 0.0
        self._reconnect_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._telemetry_task: Optional[asyncio.Task] = None

        # WebRTC service reference (set during integration)
        self._webrtc_service = None

        # Track app connection state (informational only - no mode changes on disconnect)
        self._app_connected = False

        # Message handlers
        self._message_handlers: Dict[str, Callable] = {
            'webrtc_request': self._handle_webrtc_request,
            'webrtc_answer': self._handle_webrtc_answer,
            'webrtc_ice': self._handle_webrtc_ice,
            'webrtc_close': self._handle_webrtc_close,
            # Relay-side name for the same teardown (observed 2026-07-12);
            # same handler — do not fork the close path.
            'session_ended': self._handle_webrtc_close,
            'command': self._handle_command,
            'ping': self._handle_ping,
            'profiles': self._handle_profiles,
            'audio_message': self._handle_audio_message,
            'audio_request': self._handle_audio_request,
            'user_connected': self._handle_user_connected,
            'user_disconnected': self._handle_user_disconnected,
            # Cloud voice-command sync (contract 2026-07-30). The cloud path
            # moved to relay-mediated storage in Build 87 but the robot slice
            # was never written, so these arrived as "Unknown message type" and
            # cloud voice sync was silently dead. WS 'upload_voice' remains the
            # local-AP path — both land in voice_manager.save_voice().
            'voice_command_updated': self._handle_voice_command_updated,
            'voice_command_deleted': self._handle_voice_command_deleted,
            # CONTRACT v2 FINAL (2026-11-06): per-key settings push and sound
            # override push. Events go out over HTTP POST /events (outbox pump);
            # commands keep the existing command frame (+command_id -> command_result).
            'settings_updated': self._handle_settings_updated,
            'sound_updated': self._handle_sound_updated,
            # Dog Identity v1: the relay answers every photo_upload frame
            'photo_upload_ack': self._handle_photo_upload_ack,
        }

        # Last reported camera availability, for edge-triggered alerting.
        # None until the first telemetry tick so boot isn't reported as a change.
        self._last_camera_ok: Optional[bool] = None

        # Dedup key for voice syncs: (dog_id, command_id) -> updated_at.
        # The relay re-pushes on reconnect (and sent the same row twice on
        # 2026-07-30), so skip a re-download when nothing actually changed.
        self._voice_sync_seen: Dict[tuple, str] = {}

        # Track connected user
        self._connected_user_id: Optional[str] = None

        # Watchdog timers: offer sent but no SDP answer yet, keyed by session_id.
        # Fires a WARNING so a broken app/relay answer leg is visible in robot
        # logs instead of sessions silently dying at 0 frames.
        self._pending_answer_timers: Dict[str, asyncio.Task] = {}

        # Profile manager reference
        self._profile_manager = None

        # Event loop for async operations
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

        # Send failure tracking - suppress repeated log spam
        self._send_fail_count = 0
        self._send_fail_logged = False

        # Message queue for offline buffering (limited)
        self._message_queue: list = []
        self._max_queue_size = 50

        # Event backlog: events emitted while the relay socket is down are
        # buffered here (already stamped with id+timestamp at emission time)
        # and replayed in order on reconnect, so cloud activity history has no
        # gaps. The relay dedupes on the event 'id', so replays are idempotent.
        # In-memory only: a service restart drops the backlog (v1 tradeoff).
        self._event_backlog: deque = deque(maxlen=500)

        # Protocol v2 durable outbox (services/cloud/relay_outbox.py): the new
        # structured event types are inserted into wimz.db at emission time and
        # drained by ONE pump coroutine in strict seq order, so a reconnect
        # backlog and fresh live events can never interleave out of order.
        self._outbox = None
        self._outbox_wake: Optional[asyncio.Event] = None
        self._outbox_task: Optional[asyncio.Task] = None
        self._outbox_fail_logged_at: Optional[float] = None
        self._outbox_held_logged_at = 0.0
        self._outbox_last_status: Optional[int] = None
        # Per-row rejections since start: {event type: count}, and the latest one.
        self._outbox_rejected_counts: Dict[str, int] = {}
        self._outbox_last_rejection: Optional[dict] = None

        self.logger.info(f"RelayClient initialized (enabled={config.enabled})")

    def set_webrtc_service(self, webrtc_service):
        """Set WebRTC service reference for signaling"""
        self._webrtc_service = webrtc_service
        self.logger.info("WebRTC service connected to relay client")

    @staticmethod
    def _get_sw_version() -> str:
        """Robot software version for telemetry (OTA contract)."""
        try:
            from core.version import get_version
            return get_version()
        except Exception:
            return 'unknown'

    def _generate_auth_signature(self, timestamp: int) -> str:
        """Generate HMAC signature for authentication"""
        message = f"{self.config.device_id}:{timestamp}"
        signature = hmac.new(
            self.config.device_secret.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()
        return signature

    async def _connect(self) -> bool:
        """Establish WebSocket connection to relay server"""
        if not self.config.enabled:
            self.logger.debug("Relay client disabled")
            return False

        if not self.config.device_id or not self.config.device_secret:
            self.logger.warning("Missing device credentials - relay disabled")
            return False

        try:
            # Create session if needed
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession()

            # Generate auth payload
            timestamp = int(time.time())
            signature = self._generate_auth_signature(timestamp)

            # Connect with auth headers
            headers = {
                'X-Device-ID': self.config.device_id,
                'X-Timestamp': str(timestamp),
                'X-Signature': signature,
            }

            self.logger.info(f"Connecting to relay: {self.config.relay_url}")

            self._ws = await self._session.ws_connect(
                self.config.relay_url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.config.connect_timeout),
                heartbeat=self.config.heartbeat_interval
            )

            self._connected = True
            self.logger.info("Connected to cloud relay")
            self.logger.info(
                f"[RTC-TIMING] step2 relay signaling websocket OPEN "
                f"({self.config.relay_url}) | "
                f"t={time.time():.3f} mono={time.monotonic():.3f}"
            )

            # Send robot_connected announcement
            await self._send({
                'type': 'robot_connected',
                'device_id': self.config.device_id,
                'version': ROBOT_VERSION
            })
            self.logger.info(
                f"[RTC-TIMING] step3 sent robot_connected — registered as "
                f"available robot (device_id={self.config.device_id}) | "
                f"t={time.time():.3f} mono={time.monotonic():.3f}"
            )

            # Request dog profiles from cloud
            await self.request_profiles()
            # Dog Identity v1: pick up name-call recordings made while offline
            # (a few seconds later, once the profiles have arrived)
            asyncio.get_running_loop().call_later(
                8.0, lambda: asyncio.ensure_future(self._sync_name_calls()))

            # Tell the relay/app how to reach us — including the local-AP
            # credentials — so the app can offer "switch to local mode" when
            # this robot later drops offline. nmcli/iw calls are blocking, so
            # run them off the event loop.
            asyncio.get_running_loop().run_in_executor(
                None, self._send_network_state)

            return True

        except aiohttp.ClientError as e:
            self.logger.error(f"Connection failed: {e}")
            self._connected = False
            return False
        except Exception as e:
            self.logger.error(f"Unexpected connection error: {e}")
            self._connected = False
            return False

    async def _disconnect(self, send_goodbye: bool = False):
        """Close WebSocket connection

        Args:
            send_goodbye: If True, send robot_disconnecting before closing
        """
        # Send goodbye message if requested and still connected
        if send_goodbye and self._connected and self._ws and not self._ws.closed:
            try:
                await self._ws.send_json({
                    'type': 'robot_disconnecting',
                    'device_id': self.config.device_id
                })
                self.logger.info("Sent robot_disconnecting to relay")
            except Exception as e:
                self.logger.debug(f"Could not send goodbye: {e}")

        self._connected = False

        if self._ws and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception as e:
                self.logger.debug(f"Error closing WebSocket: {e}")

        self._ws = None
        self.logger.info("Disconnected from relay")

    async def _send(self, message: dict) -> bool:
        """Send message to relay server"""
        if not self._connected or not self._ws:
            # Queue message for later if not connected (limited buffer)
            if len(self._message_queue) < self._max_queue_size:
                self._message_queue.append(message)
            return False

        # Check if websocket is closing/closed
        if self._ws.closed:
            self._connected = False
            if len(self._message_queue) < self._max_queue_size:
                self._message_queue.append(message)
            return False

        try:
            await self._ws.send_json(message)
            # Reset failure tracking on success
            if self._send_fail_count > 0:
                self.logger.info(f"Send recovered after {self._send_fail_count} failures")
            self._send_fail_count = 0
            self._send_fail_logged = False
            return True
        except Exception as e:
            self._send_fail_count += 1
            # Only log first failure, then suppress until recovered
            if not self._send_fail_logged:
                self.logger.warning(f"Send failed (will suppress repeats): {e}")
                self._send_fail_logged = True
            self._connected = False
            return False

    async def _receive_loop(self):
        """Main message receive loop"""
        while self._running and self._connected and self._ws:
            try:
                msg = await self._ws.receive(timeout=60.0)

                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    await self._handle_message(data)

                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    self.logger.info("WebSocket closed by server")
                    self._connected = False
                    break

                elif msg.type == aiohttp.WSMsgType.ERROR:
                    self.logger.error(f"WebSocket error: {self._ws.exception()}")
                    self._connected = False
                    break

            except asyncio.TimeoutError:
                # Timeout is normal, continue loop
                continue
            except json.JSONDecodeError as e:
                self.logger.warning(f"Invalid JSON received: {e}")
            except Exception as e:
                self.logger.error(f"Receive error: {e}")
                self._connected = False
                break

    def _status_watchdog(self) -> None:
        """Relay change 2026-11-07: the relay has no stored status unless we
        POST `status` rows (every 60 s from BehaviorEventService._loop). That
        loop stalled silently once (2026-11-06 22:39, no error logged), so
        when the last status row is older than 3 periods, log the stalled
        thread's stack once and emit status from here. emit_status_now()
        takes no BehaviorEventService lock, so it works even if the loop
        thread is wedged holding one."""
        try:
            from services.cloud.behavior_events import get_behavior_event_service
            svc = get_behavior_event_service()
            if not svc._running or not svc._last_status_t:
                return
            age = time.time() - svc._last_status_t
            limit = 3 * float(svc.config.get('status_period_s', 60.0))
            if age < limit:
                self._status_stall_logged = False
                return
            if not getattr(self, '_status_stall_logged', False):
                self._status_stall_logged = True
                th = getattr(svc, '_thread', None)
                frame = sys._current_frames().get(th.ident) if th else None
                stack = ''.join(traceback.format_stack(frame)) if frame else '<thread not found>'
                self.logger.error(f"[STATUS-WD] no status row for {age:.0f}s; BehaviorEvents thread "
                                  f"alive={bool(th and th.is_alive())}; stack:\n{stack}")
            svc.emit_status_now()
            self.logger.warning("[STATUS-WD] status emitted by relay heartbeat fallback")
        except Exception as e:
            self.logger.debug(f"[STATUS-WD] skipped: {e}")

    async def _heartbeat_loop(self):
        """Send heartbeat every 30 seconds while connected"""
        while self._running and self._connected:
            try:
                await asyncio.sleep(self.config.heartbeat_interval)
                if self._connected:
                    await self._send({
                        'type': 'heartbeat',
                        'device_id': self.config.device_id,
                        'timestamp': int(time.time())
                    })
                    self.logger.debug("Heartbeat sent")
                # Off the event loop: the fallback builds a status row, and if
                # anything in that blocks it must not stop heartbeats, sends
                # and receives (2026-12-17: it did, for 93 minutes). One at a
                # time, so a stuck run does not pile up threads.
                wd = getattr(self, '_status_wd_future', None)
                if wd is None or wd.done():
                    self._status_wd_future = asyncio.get_running_loop().run_in_executor(
                        None, self._status_watchdog)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.debug(f"Heartbeat error: {e}")

    async def _telemetry_loop(self):
        """Send telemetry (battery, temperature, mode) every 5 seconds while connected"""
        from datetime import datetime

        # ROBOT-STATE v2: mode is one of the five; anything else is "idle".
        from core.state import contract_mode
        from services.power.sleep_manager import is_asleep

        while self._running and self._connected:
            try:
                await asyncio.sleep(5.0)  # Send every 5 seconds
                if self._connected and self._app_connected:
                    # Get state
                    state_dict = self.state.get_full_state()
                    hardware = state_dict.get("hardware", {})

                    # Calculate battery percentage
                    battery_voltage = hardware.get("battery_voltage", 0)
                    # One formula fleet-wide (battery_monitor.SOC_CURVE) — never a local line
                    from services.power.battery_monitor import BatteryMonitorService
                    battery_pct = BatteryMonitorService.voltage_to_percentage(battery_voltage)

                    # Get mode
                    internal_mode = state_dict.get("mode", "idle")
                    reported_mode = contract_mode(internal_mode)

                    # Get WebRTC connection type (LAN/WAN) for app badge
                    connection_type = None
                    if self._webrtc_service:
                        connection_type = self._webrtc_service.connection_type

                    # Current system volume (single source of truth, 0-100).
                    # Lets the app show the real volume without polling
                    # GET /audio/volume — survives reboots and reflects
                    # changes made from the Xbox controller.
                    try:
                        from services.media.volume_manager import get_volume_manager
                        current_volume = get_volume_manager().get_volume()
                    except Exception:
                        current_volume = None

                    # Camera health. treatbot2's CSI latch is broken, so the
                    # ribbon can unseat at any time — without this the app sees
                    # a perfectly healthy robot that happens to send no video.
                    camera_ok, camera_error = self._get_camera_health()

                    # Send telemetry event
                    await self._send({
                        'event': 'status',
                        'device_id': self.config.device_id,
                        'data': {
                            'battery': round(battery_pct, 1),
                            'temperature': hardware.get("cpu_temp", 0),
                            'mode': reported_mode,
                            'asleep': bool(is_asleep()),
                            'selected_dog_id': self.state.get_current_dog_id(),
                            'selected_dog_changed_locally': self.state.selected_dog_changed_locally(),
                            'session_dog_id': self.state.get_session_dog_id(),
                            'is_charging': hardware.get("is_charging", False),
                            'treats_remaining': self._get_treats_remaining(),
                            'connection_type': connection_type,  # "LAN", "WAN", or null
                            'volume': current_volume,  # 0-100, or null if unavailable
                            'camera_ok': camera_ok,      # False = running blind
                            'camera_error': camera_error,  # reason string, or null
                            # OTA contract 2026-08-07: app compares this against
                            # the relay's latest.version (plain string equality)
                            # to decide whether to offer an update.
                            'sw_version': self._get_sw_version(),
                            # Beam truth (2026-12-06): dispenser_state,
                            # treats_level, dispenser_state_since — add-only,
                            # absent when dispenser_beam_truth_enabled is off
                            **self._get_dispenser_status_fields(),
                            # Dog Identity v1 (C3, C14): nothing while the flag is off
                            **self._dog_identity_status(),
                        },
                        'timestamp': datetime.utcnow().isoformat() + "Z"
                    })

                    # Telemetry is periodic; an edge also gets its own event so
                    # the app can alert on the transition instead of diffing.
                    if camera_ok is not None and camera_ok != self._last_camera_ok:
                        if self._last_camera_ok is not None:
                            self.logger.warning(
                                f"[CAMERA] Availability changed: "
                                f"{self._last_camera_ok} -> {camera_ok} "
                                f"(reason={camera_error})")
                            await self._send({
                                'event': 'camera_status_changed',
                                'device_id': self.config.device_id,
                                'data': {'camera_ok': camera_ok,
                                         'camera_error': camera_error},
                                'timestamp': datetime.utcnow().isoformat() + "Z"
                            })
                        self._last_camera_ok = camera_ok
                    self.logger.debug(f"Telemetry sent: {battery_pct:.0f}%, {hardware.get('cpu_temp', 0)}C")
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.debug(f"Telemetry error: {e}")

    async def _handle_message(self, data: dict):
        """Route incoming message to appropriate handler"""
        msg_type = data.get('type')
        msg_device_id = data.get('device_id')

        self.logger.debug(f"Relay message received: type={msg_type}, device_id={msg_device_id}")

        # Filter by device_id if present - ignore messages for other robots
        if msg_device_id and msg_device_id != self.config.device_id:
            self.logger.debug(f"Ignoring message for different device: {msg_device_id}")
            return

        # Relay/app sometimes sends a bare {"command": ...} with no type
        # (observed 2026-07-12). Route it to the normal command handler so
        # the press isn't dropped, but keep a warning so the sender gets fixed.
        if msg_type is None and 'command' in data:
            self.logger.warning(
                f"Message missing 'type', routing as command: "
                f"command={data.get('command')}")
            msg_type = 'command'

        handler = self._message_handlers.get(msg_type)
        if handler:
            try:
                await handler(data)
            except Exception as e:
                self.logger.error(f"Handler error for {msg_type}: {e}", exc_info=True)
                cid = data.get('command_id') if isinstance(data, dict) else None
                if cid and msg_type == 'command':
                    # CONTRACT v2: exactly one command_result per command_id —
                    # a crash in the handler must not leave the relay waiting.
                    try:
                        self.send_message({'type': 'command_result', 'command_id': cid,
                                           'command': data.get('command'), 'success': False,
                                           'result': {'message': str(e)},
                                           'error': 'exception', 'duration_ms': 0})
                    except Exception as e2:
                        self.logger.error(f"[CMD] command_result for {cid} failed: {e2}")
        else:
            self.logger.warning(
                f"Unknown message type: {msg_type} | keys={sorted(data.keys())}")

    async def _handle_webrtc_request(self, data: dict):
        """Handle WebRTC stream request from app via relay

        Note: App sends set_mode command separately - we just track the connection here.
        """
        session_id = data.get('session_id')
        ice_servers = data.get('ice_servers', {})

        self.logger.info(f"WebRTC request received: session={session_id}")
        # Asleep: the camera is off. The app re-requests video by itself
        # whenever its stream drops (observed 2026-11-18: that woke the robot
        # seconds after every Sleep tap), so a video request is NOT a wake.
        # Decline it; the app gets video again after an explicit wake.
        try:
            from services.power import sleep_manager as _sm
            if _sm.is_asleep():
                self.logger.info(f"[SLEEP] webrtc_request declined while asleep: session={session_id}")
                await self._send({'type': 'webrtc_error', 'device_id': self.config.device_id,
                                  'session_id': session_id, 'error': 'robot_asleep'})
                return
        except Exception as e:
            self.logger.error(f"[SLEEP] webrtc sleep gate: {e}")
        # [RTC-TIMING] step4 — robot is the offerer; relay's inbound msg is a
        # webrtc_request (not an SDP offer). Robot will build+send the offer next.
        _ice_in = data.get('ice_servers')
        self.logger.info(
            f"[RTC-TIMING] step4 webrtc_request received from relay "
            f"session={session_id} | ice_servers={'provided' if _ice_in else 'NONE'} | "
            f"t={time.time():.3f} mono={time.monotonic():.3f}"
        )
        if _ice_in:
            self.logger.info(f"[RTC-TIMING] step4 relay-supplied ICE servers: {_ice_in}")

        # Track that app is connected (mode change comes via set_mode command)
        self._app_connected = True

        if not self._webrtc_service:
            self.logger.error("WebRTC service not available")
            await self._send({
                'type': 'webrtc_error',
                'device_id': self.config.device_id,
                'session_id': session_id,
                'error': 'WebRTC service not available'
            })
            return

        try:
            # Create ICE candidate callback
            async def on_ice_candidate(candidate):
                if candidate:
                    await self._send({
                        'type': 'webrtc_ice',
                        'device_id': self.config.device_id,
                        'session_id': session_id,
                        'candidate': {
                            'candidate': candidate.candidate,
                            'sdpMid': candidate.sdpMid,
                            'sdpMLineIndex': candidate.sdpMLineIndex
                        }
                    })

            # Create offer
            offer = await self._webrtc_service.create_offer(
                session_id=session_id,
                ice_servers=ice_servers,
                on_ice_candidate=on_ice_candidate
            )

            # Send offer to relay
            await self._send({
                'type': 'webrtc_offer',
                'device_id': self.config.device_id,
                'session_id': session_id,
                'sdp': offer
            })

            self.logger.info(f"Sent WebRTC offer for session {session_id}")
            self.logger.info(
                f"[RTC-TIMING] step6 SDP offer sent to relay session={session_id} | "
                f"t={time.time():.3f} mono={time.monotonic():.3f}"
            )
            self._arm_answer_watchdog(session_id)

        except Exception as e:
            self.logger.error(f"Failed to create WebRTC offer: {e}", exc_info=True)
            await self._send({
                'type': 'webrtc_error',
                'device_id': self.config.device_id,
                'session_id': session_id,
                'error': str(e)
            })

    def _arm_answer_watchdog(self, session_id: str, timeout: float = 10.0):
        """Warn if no SDP answer arrives for this session within timeout."""
        self._cancel_answer_watchdog(session_id)

        async def _watch():
            try:
                await asyncio.sleep(timeout)
                self.logger.warning(
                    f"[WEBRTC] No SDP answer for session {session_id} after "
                    f"{timeout:.0f}s — offer was sent to relay but the app's "
                    f"answer never arrived (app/relay answer leg)"
                )
            except asyncio.CancelledError:
                pass
            finally:
                self._pending_answer_timers.pop(session_id, None)

        self._pending_answer_timers[session_id] = asyncio.create_task(_watch())

    def _cancel_answer_watchdog(self, session_id: str):
        task = self._pending_answer_timers.pop(session_id, None)
        if task:
            task.cancel()

    async def _handle_webrtc_answer(self, data: dict):
        """Handle SDP answer from app"""
        session_id = data.get('session_id')
        sdp = data.get('sdp')

        self._cancel_answer_watchdog(session_id)
        self.logger.info(f"WebRTC answer received: session={session_id}")
        self.logger.info(
            f"[RTC-TIMING] step6b SDP answer received from app session={session_id} | "
            f"t={time.time():.3f} mono={time.monotonic():.3f}"
        )

        if not self._webrtc_service:
            self.logger.error("WebRTC service not available")
            return

        try:
            await self._webrtc_service.handle_answer(session_id, sdp)
        except Exception as e:
            self.logger.error(f"Failed to handle answer: {e}")

    async def _handle_webrtc_ice(self, data: dict):
        """Handle ICE candidate from app"""
        session_id = data.get('session_id')
        candidate = data.get('candidate')

        self.logger.debug(f"ICE candidate received: session={session_id}")

        if not self._webrtc_service:
            return

        try:
            await self._webrtc_service.add_ice_candidate(session_id, candidate)
        except Exception as e:
            self.logger.error(f"Failed to add ICE candidate: {e}")

    async def _handle_webrtc_close(self, data: dict):
        """Handle WebRTC close request

        Mode is NOT changed here — only explicit set_mode commands change mode.
        WebRTC session lifecycle is independent of mode state.
        """
        session_id = data.get('session_id')
        reason = data.get('reason', '')
        known = bool(self._webrtc_service and self._webrtc_service.has_session(session_id))
        # Name the frame: session_ended and webrtc_close share this handler,
        # and on 2026-12-14 telling them apart took a relay-log cross-check.
        frame = data.get('type') or 'webrtc_close'
        self.logger.info(
            f"[WEBRTC] Close request ({frame}): session={session_id}"
            f"{f' reason={reason}' if reason else ''}"
            f"{'' if known else ' (session unknown to this robot)'} - mode unchanged")
        self._cancel_answer_watchdog(session_id)

        if self._webrtc_service:
            await self._webrtc_service.close_connection(session_id)

        if not known:
            await self._note_unknown_close(session_id, reason)

    # A relay that keeps closing a session this robot never had means the
    # relay (or the app) is holding a stale session for us — observed
    # 2026-10-23 12:07: user_connected -> webrtc_close(superseded, same stale
    # id) every ~2 s for 90 s, no webrtc_request ever arrived, and only a
    # robot reboot (fresh relay registration) broke the loop. Re-register
    # ourselves instead of waiting for someone to power-cycle the robot.
    UNKNOWN_CLOSE_WINDOW_S = 20
    UNKNOWN_CLOSE_TRIGGER = 5
    UNKNOWN_CLOSE_COOLDOWN_S = 120

    async def _note_unknown_close(self, session_id: str, reason: str):
        now = time.monotonic()
        self._unknown_close_times.append(now)
        while (self._unknown_close_times
               and now - self._unknown_close_times[0] > self.UNKNOWN_CLOSE_WINDOW_S):
            self._unknown_close_times.popleft()
        n = len(self._unknown_close_times)
        if n < self.UNKNOWN_CLOSE_TRIGGER:
            return
        if now - self._last_unknown_close_reset < self.UNKNOWN_CLOSE_COOLDOWN_S:
            return
        if self._webrtc_service and self._webrtc_service.active_session_count() > 0:
            return  # a live stream exists; never drop it for a self-heal
        self._last_unknown_close_reset = now
        self._unknown_close_times.clear()
        self.logger.warning(
            f"[WEBRTC] Relay closed session {session_id} (reason={reason or 'n/a'}) "
            f"{n}x in {self.UNKNOWN_CLOSE_WINDOW_S}s but this robot never had it — "
            "relay/app connect loop; re-registering with the relay to clear the stale session")
        await self._disconnect(send_goodbye=True)

    # Command staleness thresholds (seconds)
    COMMAND_MAX_AGE_SEC = 30  # General commands
    SAFETY_COMMAND_MAX_AGE_SEC = 5  # Safety-critical commands (physical actions)
    SAFETY_COMMANDS = {'dispense_treat', 'motor_command', 'drive', 'emergency_stop'}

    @staticmethod
    def _parse_cmd_ts_ms(val) -> Optional[int]:
        """Command-frame timestamp -> epoch ms, or None if absent/unparseable.
        Accepts epoch ms or s (int/float/numeric string) and ISO 8601
        (with 'Z' or offset; naive = UTC)."""
        if val is None or val == '':
            return None
        try:
            if isinstance(val, str):
                v = val.strip()
                try:
                    num = float(v)
                except ValueError:
                    from datetime import datetime, timezone
                    if v.endswith('Z') or v.endswith('z'):
                        v = v[:-1] + '+00:00'
                    dt = datetime.fromisoformat(v)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return int(dt.timestamp() * 1000)
            else:
                num = float(val)
            if num <= 0:
                return None
            return int(num if num > 1e11 else num * 1000)
        except Exception:
            return None

    async def _handle_command(self, data: dict):
        """Handle command from app

        Message formats supported:
        - {"type": "command", "command": "treat", "data": {...}}
        - {"type": "command", "command": "set_mode", "mode": "manual"}  (mode at top level)
        """
        rx_mono = time.monotonic()     # moment of receipt (command budget clock)
        command = data.get('command')
        params = data.get('data', {})  # Params may be in 'data' field

        # Also check for top-level params (app sends mode at top level)
        if not params:
            params = {k: v for k, v in data.items() if k not in ('type', 'command')}

        command_id = data.get('command_id')
        if command_id:
            self.logger.info(f"[CMD] {command} command_id={command_id} keys={sorted(params)}")

        # --- Staleness check: reject commands with old timestamps ---
        # The relay sends `timestamp` as an ISO string (observed 2026-11-07:
        # "unsupported operand type(s) for -: 'int' and 'str'" killed every
        # take_photo before it reached the dispatcher, so no command_result
        # was ever sent and the relay timed out). Parse ms/s/numeric
        # string/ISO; an unparseable value skips the check, never crashes.
        _inner = data.get('data') if isinstance(data.get('data'), dict) else {}
        cmd_timestamp = self._parse_cmd_ts_ms(data.get('timestamp') or _inner.get('timestamp'))
        if cmd_timestamp is not None:
            now_ms = int(time.time() * 1000)
            age_sec = (now_ms - cmd_timestamp) / 1000.0

            # Pick threshold based on command type
            max_age = self.SAFETY_COMMAND_MAX_AGE_SEC if command in self.SAFETY_COMMANDS else self.COMMAND_MAX_AGE_SEC

            if age_sec > max_age:
                self.logger.warning(
                    f"STALE command rejected: {command}, age={age_sec:.1f}s (max={max_age}s), "
                    f"timestamp={cmd_timestamp}"
                )
                if command_id:
                    self.send_message({'type': 'command_result', 'command_id': command_id,
                                       'command': command, 'success': False,
                                       'result': {'message': f'command too old ({age_sec:.1f}s > {max_age}s)'},
                                       'error': 'stale', 'duration_ms': 0})
                    return
                await self._send({
                    'type': 'command_ack',
                    'command': command,
                    'success': False,
                    'error': f'Command too old ({age_sec:.1f}s > {max_age}s limit)'
                })
                return

            if age_sec < -5:
                # Clock skew: command timestamp is >5s in the future
                self.logger.warning(
                    f"FUTURE command rejected: {command}, age={age_sec:.1f}s, "
                    f"timestamp={cmd_timestamp} (clock skew?)"
                )
                if command_id:
                    self.send_message({'type': 'command_result', 'command_id': command_id,
                                       'command': command, 'success': False,
                                       'result': {'message': f'command timestamp {-age_sec:.1f}s in the future'},
                                       'error': 'future_timestamp', 'duration_ms': 0})
                    return
                await self._send({
                    'type': 'command_ack',
                    'command': command,
                    'success': False,
                    'error': f'Command timestamp in future ({age_sec:.1f}s skew)'
                })
                return

        # --- Session check: warn if no user session is active ---
        if not self._app_connected and command not in ('set_mode', 'local_mode', 'cloud_mode'):
            self.logger.warning(
                f"Command received with no active user session: {command} "
                f"(user={self._connected_user_id})"
            )

        self.logger.debug(f"Command: {command}, params: {params}")

        if command is None:
            self.logger.warning(f"Missing command in message: {data}")
            await self._send({
                'type': 'command_ack',
                'command': 'unknown',
                'success': False,
                'error': 'Missing command field'
            })
            return

        # CONTRACT v2: command_id present and the dispatcher knows the command
        # -> run it there and answer with command_result (exactly once).
        # (The dispatcher wakes a sleeping robot itself before an action.)
        if self._dispatch_v2_command(command, data, params, rx_mono):
            return

        # Sleep: set_sleep / set_mode / select_dog were handled by the
        # dispatcher above. Any other action command wakes the robot first,
        # then runs below.
        try:
            from services.power import sleep_manager as _sm
            if not _sm.is_awake() and _sm.is_action_command(command, params):
                # Command budget: not begun within 1500 ms of receipt -> not
                # executed ("expired"). The wake still completes.
                awake = await asyncio.get_running_loop().run_in_executor(
                    None, _sm.awake_within, f"relay {command}", rx_mono + _sm.COMMAND_START_BUDGET_S)
                if not awake:
                    self.logger.info(f"[CMD] {command} expired (robot asleep, waking); not executed")
                    if command_id:
                        self.send_message({'type': 'command_result', 'command_id': command_id,
                                           'command': command, 'success': False,
                                           'result': {'executed': False, 'asleep': True},
                                           'error': 'expired',
                                           'duration_ms': int((time.monotonic() - rx_mono) * 1000)})
                    else:
                        await self._send({'type': 'command_ack', 'command': command,
                                          'success': False, 'error': 'expired'})
                    return
        except Exception as e:
            self.logger.error(f"[SLEEP] relay wake gate: {e}")

        # HOTFIX: Reset manual timeout on ANY app command while in MANUAL mode
        # This prevents 5-minute timeout when app is actively controlling
        if self.state.get_mode() == SystemMode.MANUAL:
            try:
                from orchestrators.mode_fsm import get_mode_fsm
                fsm = get_mode_fsm()
                if fsm:
                    fsm.last_manual_input_time = time.time()
            except Exception:
                pass

        # Handle local_mode command - switch to AP mode for direct control
        if command == 'local_mode':
            await self._handle_local_mode_switch()
            return

        # Handle cloud_mode command - switch back to client/cloud mode
        if command == 'cloud_mode':
            await self._handle_cloud_mode_switch()
            return

        # Handle motor_command - relay-path fallback for analog drive.
        # App sends pre-mixed {left, right} floats in [-1.0, 1.0]; mixing
        # (Y +/- X -> L, R) happens app-side. Robot applies per-channel deadzone
        # (default 0.10, configurable via controller.app_input_deadzone in
        # robot_profiles/<unit>.yaml) and linearly scales to +/-100 PWM-%.
        # Motor bus then applies the existing +/-70 safety clamp.
        # Already covered by SAFETY_COMMANDS staleness gate (5s).
        if command == 'motor_command':
            try:
                from core.motor_command_bus import (
                    get_motor_bus, map_stick_to_motor_command, CommandSource,
                )
                try:
                    from config.config_loader import get_config
                    deadzone = float(
                        get_config().raw.get('controller', {}).get('app_input_deadzone', 0.10)
                    )
                except Exception:
                    deadzone = 0.10

                cmd = map_stick_to_motor_command(
                    params.get('left', 0),
                    params.get('right', 0),
                    CommandSource.RELAY,
                    deadzone=deadzone,
                )
                bus = get_motor_bus()
                ok = bool(bus and bus.running and bus.send_command(cmd))
                ack = {'type': 'command_ack', 'command': command, 'success': ok}
                if not ok:
                    ack['error'] = 'motor bus unavailable'
                await self._send(ack)
            except Exception as e:
                self.logger.error(f"motor_command relay handler error: {e}")
                await self._send({
                    'type': 'command_ack',
                    'command': command,
                    'success': False,
                    'error': str(e),
                })
            return

        # Handle audio_volume - set system volume over the cloud relay.
        # params: {"volume": 0-100}  ("level" accepted as an alias)
        # Ack: {command, success, volume, command_id?, error?}. volume is the
        # level in force after the command (clamped to 0-100), so on a failure
        # it is the level that was kept. command_id is echoed when one came.
        if command == 'audio_volume':
            raw = params.get('volume', params.get('level'))
            ok = False
            ack = {'type': 'command_ack', 'command': command, 'success': False}
            if command_id:
                ack['command_id'] = command_id
            try:
                vol = int(raw)
                from services.media.volume_manager import get_volume_manager
                vm = get_volume_manager()
                ok = bool(vm.set_volume(vol))
                ack['volume'] = vm.get_volume()
            except (TypeError, ValueError):
                self.logger.warning(f"audio_volume: invalid value {raw!r}")
                ack['error'] = 'invalid_value'
                try:
                    from services.media.volume_manager import get_volume_manager
                    ack['volume'] = get_volume_manager().get_volume()
                except Exception:
                    pass
            except Exception as e:
                self.logger.error(f"audio_volume error: {e}")
                ack['error'] = str(e)
            ack['success'] = ok
            if not ok and 'error' not in ack:
                ack['error'] = 'not_applied'
            await self._send(ack)
            return

        # Handle set_video_quality - adaptive bitrate manual override.
        # params: {"mode": "auto"|"low"|"medium"|"high"}
        if command == 'set_video_quality':
            mode = params.get('mode', 'auto')
            ok = False
            if self._webrtc_service:
                try:
                    ok = self._webrtc_service.set_video_quality(mode)
                except Exception as e:
                    self.logger.error(f"set_video_quality error: {e}")
            await self._send({
                'type': 'command_ack', 'command': command, 'success': ok,
            })
            return

        # Handle sg_config - live-tune Silent Guardian thresholds from the app.
        # Mirrors POST /sg/config but reachable via the relay socket so the
        # "punishment level" slider can push updates without HTTP.
        # params: {"bark_threshold", "confidence_minimum", "bark_count_threshold",
        #          "fast_escalation_bpm"} — all optional; only sent fields apply.
        if command == 'sg_config':
            try:
                from modes.silent_guardian import get_silent_guardian_mode
                sg = get_silent_guardian_mode()
                bark = sg.config.setdefault('bark_detection', {})
                updated = {}
                if 'bark_threshold' in params:
                    bark['loudness_threshold_db'] = float(params['bark_threshold'])
                    updated['loudness_threshold_db'] = bark['loudness_threshold_db']
                if 'confidence_minimum' in params:
                    bark['confidence_minimum'] = float(params['confidence_minimum'])
                    updated['confidence_minimum'] = bark['confidence_minimum']
                if 'bark_count_threshold' in params:
                    bark['threshold'] = int(params['bark_count_threshold'])
                    updated['bark_count_threshold'] = bark['threshold']
                if 'fast_escalation_bpm' in params:
                    bark['fast_escalation_bpm'] = int(params['fast_escalation_bpm'])
                    updated['fast_escalation_bpm'] = bark['fast_escalation_bpm']
                # Treat limits are NOT taken from sg_config / mission_config:
                # the relay parses the app's message, saves treat_schedule and
                # pushes settings_updated (relay brief 2026-11-09 §4).
                self.logger.info(f"sg_config applied: {updated}")
                await self._send({
                    'type': 'command_ack', 'command': command,
                    'success': True, 'updated': updated,
                })
            except Exception as e:
                self.logger.error(f"sg_config error: {e}")
                await self._send({
                    'type': 'command_ack', 'command': command,
                    'success': False, 'error': str(e),
                })
            return

        # Handle mood_led - blue LED toggle via relay.
        # params: {"action": "on"|"off"|"toggle"}
        # Routes through LedService's LedController — the single legitimate
        # owner of GPIO 25. The old api.server.blue_led_direct_control() path
        # made an independent lgpio.gpio_claim_output() on the same pin, which
        # loses a startup race with LedController and then fails 'GPIO busy'
        # for the rest of the process lifetime (silently returning False).
        if command in ('set_night_mode_override', 'set_night_mode', 'night_mode_override'):
            raw = params.get('override', params.get('mode', params.get('value')))
            ok = False
            status = None
            try:
                from modes.night_mode_controller import get_night_mode_controller, normalize_override
                nm = get_night_mode_controller()
                override = normalize_override(raw)
                if override is not None:
                    ok = nm.set_override(override)   # pushes night_mode_state over relay + local WS
                status = nm.get_status()
            except Exception as e:
                self.logger.error(f"set_night_mode_override error: {e}")
            await self._send({
                'type': 'command_ack', 'command': command, 'success': ok,
                'night_mode': status,
                'error': None if ok else f"invalid override {raw!r} (use auto/force_day/force_night)",
            })
            return

        if command in ('night_mode_status', 'get_night_mode', 'night_mode_pull'):
            status = None
            try:
                from modes.night_mode_controller import get_night_mode_controller
                nm = get_night_mode_controller()
                status = nm.get_status()
                self.send_event('night_mode_state', nm.state_event_payload('status_pull'))
            except Exception as e:
                self.logger.error(f"night_mode_status error: {e}")
            await self._send({'type': 'command_ack', 'command': command,
                              'success': status is not None, 'night_mode': status})
            return

        # Smart plug without a command_id (legacy ack path; with a command_id the
        # ToolDispatcher answered above with command_result).
        # params: {"action": "on"|"off"|"toggle"|"status"}
        if command == 'smart_plug':
            try:
                from services.cloud.tool_dispatcher import ToolDispatcher
                import threading as _threading
                res = await asyncio.to_thread(ToolDispatcher._tool_smart_plug,
                                              dict(params or {}), _threading.Event())
            except Exception as e:
                self.logger.error(f"smart_plug error: {e}")
                res = {'ok': False, 'error': {'code': 'exception', 'message': str(e)}}
            err = res.get('error')
            await self._send({
                'type': 'command_ack', 'command': command, 'success': bool(res.get('ok')),
                'smart_plug': {k: v for k, v in res.items() if k not in ('ok', 'error')},
                'error': (err.get('message') if isinstance(err, dict) else err) if not res.get('ok') else None,
            })
            return

        if command == 'mood_led':
            action = params.get('action', 'toggle')
            ok = False
            try:
                from services.media.led import get_led_service
                led = get_led_service().led
                if led is None:
                    raise RuntimeError("LED service unavailable")
                # Don't pre-check blue_chip: blue_on/off lazily (re)claim GPIO25,
                # self-healing the boot-time 'GPIO busy' race. ok reflects reality.
                if action == 'on':
                    ok = bool(led.blue_on())
                elif action == 'off':
                    ok = bool(led.blue_off())
                else:
                    ok = bool(led.blue_off() if getattr(led, 'blue_is_on', False)
                              else led.blue_on())
            except Exception as e:
                self.logger.error(f"mood_led error: {e}")
            await self._send({
                'type': 'command_ack', 'command': command, 'success': ok,
            })
            return

        # Handle controller_* — remote Bluetooth game-controller pairing.
        # All branches delegate to the single ControllerManager brain, which
        # does the (slow, blocking) bluetoothctl work on its own worker thread
        # and pushes controller_status/scan_result/pair_progress/error events
        # back via the emitter registered in main_treatbot. We ack immediately.
        if command.startswith('controller_'):
            try:
                from services.control.controller_manager import get_controller_manager
                ack = get_controller_manager().handle_command(command, params)
            except Exception as e:
                self.logger.error(f"controller command error: {e}")
                ack = {'success': False, 'error': str(e)}
            await self._send({'type': 'command_ack', 'command': command, **ack})
            return

        # Publish command to event bus for other services to handle
        self.bus.publish(CloudEvent(
            subtype='command',
            data={'command': command, 'params': params},
            source='relay_client'
        ))

        # Acknowledge command received (processing happens async via bus)
        await self._send({
            'type': 'command_ack',
            'command': command,
            'success': True
        })

    async def _handle_ping(self, data: dict):
        """Handle ping from relay"""
        await self._send({'type': 'pong', 'device_id': self.config.device_id, 'timestamp': time.time()})

    async def _handle_local_mode_switch(self):
        """Switch to AP mode for direct local control.

        This sends the hotspot info BEFORE switching (since we'll lose relay connection).
        """
        try:
            from services.network.wifi_manager import get_wifi_manager

            wifi = get_wifi_manager()
            ssid = wifi.get_ap_ssid()
            password = wifi.AP_PASSWORD

            self.logger.info(f"Switching to Local Mode (AP: {ssid})")

            # Idempotent: two local_mode commands can land seconds apart (a
            # double tap, or relay redelivery — the handler blocks the loop
            # ~8s, so #2 queues behind #1). Rebuilding a live AP is what
            # produced 'Match already configured', a failed rebuild, and a
            # poisoned AP state that stranded the robot off the cloud. If the
            # AP is genuinely up already, just re-ack it.
            if await self._ap_mode_now():
                self.logger.info(
                    f"Local Mode already active (AP: {ssid}) — re-acking, "
                    "no teardown")
                await self._send({
                    'type': 'local_mode_starting',
                    'ssid': ssid,
                    'password': password,
                    'ip': wifi.HOTSPOT_IP,
                    'api': f'http://{wifi.HOTSPOT_IP}:8000',
                    'ws': f'ws://{wifi.HOTSPOT_IP}:8000/ws/local'
                })
                wifi.ap_deliberate = True
                return

            # Send response BEFORE switching (we'll lose relay connection)
            await self._send({
                'type': 'local_mode_starting',
                'ssid': ssid,
                'password': password,
                'ip': wifi.HOTSPOT_IP,
                'api': f'http://{wifi.HOTSPOT_IP}:8000',
                'ws': f'ws://{wifi.HOTSPOT_IP}:8000/ws/local'
            })

            # Give time for message to send
            await asyncio.sleep(1)

            # Now switch to AP mode (this will disconnect us from relay).
            # Clean AP (no captive-portal DNS hijack), 5GHz-first for driving
            # latency — same SSID as every other AP scenario.
            success = wifi.start_demo_hotspot(ssid=ssid, password=password)

            if success:
                # Sticky: user asked for this AP — the WiFi monitor must not
                # auto-rejoin away from it (cleared by cloud-mode command,
                # reboot, or 10 min with no stations associated).
                wifi.ap_deliberate = True
                self.logger.info(f"Local Mode active - AP: {ssid}")
            else:
                # Bring-up failed and _cleanup_ap() has already put the manager
                # back to "not in AP mode" — clear stickiness too so the WiFi
                # monitor treats this as ordinary station mode.
                wifi.ap_deliberate = False
                self.logger.error(
                    "Failed to start AP mode — staying on current network")

        except Exception as e:
            self.logger.error(f"Local mode switch error: {e}")
            await self._send({
                'type': 'command_ack',
                'command': 'local_mode',
                'success': False,
                'error': str(e)
            })

    async def _handle_cloud_mode_switch(self):
        """Switch back to client/cloud mode.

        This stops the hotspot and reconnects to saved WiFi.
        """
        try:
            from services.network.wifi_manager import get_wifi_manager

            wifi = get_wifi_manager()

            self.logger.info("Switching to Cloud Mode")

            # Clear stickiness BEFORE teardown so the WiFi monitor can't race
            # back into the deliberate-AP hold while we reconnect.
            wifi.ap_deliberate = False
            wifi.clear_cancel_breadcrumb()

            # Stop hotspot
            wifi.stop_hotspot()

            # Try to reconnect to known networks
            connected = wifi.try_connect_known(timeout=30)

            if connected:
                status = wifi.get_connection_status()
                self.logger.info(f"Cloud Mode active - connected to {status.get('ssid')}")
                # Note: The relay client will auto-reconnect to relay server
            else:
                self.logger.warning("Hotspot stopped but could not reconnect to WiFi")

        except Exception as e:
            self.logger.error(f"Cloud mode switch error: {e}")

    async def _handle_profiles(self, data: dict):
        """Handle dog profiles from cloud

        Expected format:
        {
            "type": "profiles",
            "profiles": [
                {"name": "Bezik", "dog_id": "<app id>", "aruco_id": 832, "color": "black"},
                {"name": "Elsa", "dog_id": "<app id>", "aruco_id": 1, "color": "yellow"}
            ]
        }

        dog_id is the app's canonical dog id (relay contract 2026-07-12);
        the robot stores it and echoes it verbatim on outgoing events.
        """
        profiles = data.get('profiles', [])
        self.logger.debug(f"Received {len(profiles)} dog profiles from cloud")

        # Get profile manager lazily to avoid circular import
        if self._profile_manager is None:
            try:
                from core.dog_profile_manager import get_dog_profile_manager
                self._profile_manager = get_dog_profile_manager()
            except ImportError as e:
                self.logger.warning(f"Could not import profile manager: {e}")
                return

        if self._profile_manager:
            self._profile_manager.update_profiles_from_cloud(profiles)
            self.logger.debug("Updated dog profiles from cloud")

        # CONTRACT v2: settings live per dog on the relay — fetch once the
        # paired dog ids are known (connect + every profiles push).
        try:
            asyncio.get_running_loop().create_task(self.fetch_settings())
        except Exception as e:
            self.logger.debug(f"settings fetch not scheduled: {e}")

    async def request_profiles(self):
        """Request dog profiles from cloud relay"""
        await self._send({
            'type': 'get_profiles',
            'device_id': self.config.device_id
        })
        self.logger.debug("Requested dog profiles from cloud")

    async def _handle_audio_message(self, data: dict):
        """Handle audio_message - play audio from app (push-to-talk)

        Expected format:
        {"type": "audio_message", "data": "<base64>", "format": "aac"}
        """
        try:
            from services.media.push_to_talk import get_push_to_talk_service
            ptt_service = get_push_to_talk_service()

            audio_data = data.get('data')
            audio_format = data.get('format', 'aac')

            if not audio_data:
                self.logger.warning("[PTT] Audio message missing data field")
                return

            import base64
            raw_size = len(base64.b64decode(audio_data))
            self.logger.info(f"[PTT] Received from relay: {raw_size} bytes, format={audio_format}")

            result = ptt_service.play_audio_base64(audio_data, audio_format)

            # Send ack immediately (playback is async/queued)
            await self._send({
                'event': 'audio_played',
                'device_id': self.config.device_id,
                'success': result.get('success'),
                'error': result.get('error'),
                'queue_depth': result.get('queue_depth', 1)
            })
            self.logger.info(f"[PTT] ACK sent to relay (success={result.get('success')})")

        except Exception as e:
            self.logger.error(f"[PTT] Relay audio message error: {e}")
            # Always send ack even on error
            try:
                await self._send({
                    'event': 'audio_played',
                    'device_id': self.config.device_id,
                    'success': False,
                    'error': str(e)
                })
            except Exception:
                pass

    async def _handle_audio_request(self, data: dict):
        """Handle audio_request - record from mic and send back (listen feature)

        Expected format:
        {"type": "audio_request", "duration": 5, "format": "aac"}
        """
        try:
            import asyncio
            from services.media.push_to_talk import get_push_to_talk_service
            ptt_service = get_push_to_talk_service()

            duration = data.get('duration', 5)
            audio_format = data.get('format', 'aac')

            self.logger.debug(f"Audio request: starting mic capture ({duration}s, format={audio_format})")

            # Run blocking record_audio in a thread to avoid freezing the event loop
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, lambda: ptt_service.record_audio(duration=duration, format=audio_format)
            )

            if result.get('success'):
                self.logger.debug(f"Recording complete, sending {result.get('size_bytes')} bytes to app")
                await self._send({
                    'event': 'audio_message',
                    'device_id': self.config.device_id,
                    'data': result.get('data'),
                    'format': audio_format,
                    'duration_ms': result.get('duration_ms'),
                    'size_bytes': result.get('size_bytes')
                })
                self.logger.debug(f"Sent PTT audio to cloud ({result.get('size_bytes')} bytes)")
            else:
                self.logger.error(f"Recording failed: {result.get('error')}")
                await self._send({
                    'event': 'audio_error',
                    'device_id': self.config.device_id,
                    'error': result.get('error')
                })

        except Exception as e:
            self.logger.error(f"Audio request error: {e}", exc_info=True)
            await self._send({
                'event': 'audio_error',
                'device_id': self.config.device_id,
                'error': str(e)
            })

    def _relay_http_base(self) -> str:
        """HTTPS origin of the relay, derived from the configured WS URL.

        relay_url is 'wss://api.wimzai.com/ws/device' (overridable via
        RELAY_URL env / cloud.relay_url yaml), so a hard-coded host here would
        silently point a staging robot at production.
        """
        from urllib.parse import urlsplit
        parts = urlsplit(self.config.relay_url)
        scheme = 'https' if parts.scheme in ('wss', 'https') else 'http'
        return f"{scheme}://{parts.netloc}"

    async def _handle_voice_command_updated(self, data: dict):
        """Fetch a per-dog voice clip the app synced through the relay.

        {"type": "voice_command_updated", "dog_id": "<uuid>",
         "command_id": "come", "audio_url": "/api/voice-commands/file/...",
         "updated_at": "<ISO8601>"}

        command_id is the command NAME (identity mapping) — the same string
        voice_lookup.resolve_voice_file() turns into a filename. audio_url is
        RELATIVE and must be prefixed with the relay origin (same trap as the
        Build 40 MP3 download fix). Bytes are WAV; save_voice() transcodes to
        MP3 so cloud and local uploads land identically.
        """
        dog_id = data.get('dog_id')
        command_id = data.get('command_id')
        audio_url = data.get('audio_url')
        updated_at = data.get('updated_at')

        if not dog_id or not command_id or not audio_url:
            self.logger.warning(
                f"[VOICE-SYNC] Ignoring incomplete voice_command_updated: "
                f"dog_id={dog_id!r} command_id={command_id!r} "
                f"audio_url={audio_url!r}")
            return

        # Warn-but-accept on an unrecognised command: save_voice() sanitizes to
        # an allowlist of filename chars, so an unknown name is safe to store
        # and rejecting it would break the next command the app adds.
        try:
            from services.media.voice_lookup import list_voice_types
            if command_id not in list_voice_types():
                self.logger.warning(
                    f"[VOICE-SYNC] command_id={command_id!r} not in known "
                    f"vocabulary — storing anyway")
        except Exception:
            pass

        seen_key = (dog_id, command_id)
        if updated_at and self._voice_sync_seen.get(seen_key) == updated_at:
            self.logger.debug(
                f"[VOICE-SYNC] Skipping {command_id} for {dog_id} — "
                f"already synced at {updated_at}")
            return

        if audio_url.startswith(('http://', 'https://')):
            url = audio_url
        else:
            url = f"{self._relay_http_base()}/{audio_url.lstrip('/')}"

        try:
            session = self._session
            if session is None or session.closed:
                self.logger.warning(
                    "[VOICE-SYNC] No relay HTTP session; skipping fetch")
                return

            self.logger.info(
                f"[VOICE-SYNC] Fetching {command_id} for dog {dog_id} -> {url}")
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status != 200:
                    self.logger.error(
                        f"[VOICE-SYNC] Download failed for {command_id}: "
                        f"HTTP {resp.status}")
                    return
                audio_bytes = await resp.read()

        except asyncio.TimeoutError:
            self.logger.error(f"[VOICE-SYNC] Timeout downloading {command_id} from {url}")
            return
        except Exception as e:
            self.logger.error(f"[VOICE-SYNC] Download error for {command_id}: {e}")
            return

        if not audio_bytes:
            self.logger.error(f"[VOICE-SYNC] Empty download for {command_id} — not saving")
            return

        # save_voice() shells out to ffmpeg for non-MP3 input, so keep it off
        # the event loop — this socket also carries motor commands.
        try:
            from services.media.voice_manager import get_voice_manager
            voice_manager = get_voice_manager()
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, lambda: voice_manager.save_voice(dog_id, command_id, audio_bytes)
            )
        except Exception as e:
            self.logger.error(f"[VOICE-SYNC] Save error for {command_id}: {e}")
            return

        if result.get('success'):
            if updated_at:
                self._voice_sync_seen[seen_key] = updated_at
            self.logger.info(
                f"[VOICE-SYNC] Saved {command_id} for dog {dog_id} "
                f"({len(audio_bytes)} bytes) -> {result.get('filepath')}")
        else:
            self.logger.error(
                f"[VOICE-SYNC] Save failed for {command_id}: {result.get('error')}")

    async def _handle_voice_command_deleted(self, data: dict):
        """Remove a per-dog voice clip the app deleted.

        {"type": "voice_command_deleted", "dog_id": "<uuid>", "command_id": "come"}

        Deleting the file is the whole job — voice_lookup falls back to
        talks/default/ on its own once the custom file is gone.
        """
        dog_id = data.get('dog_id')
        command_id = data.get('command_id')

        if not dog_id or not command_id:
            self.logger.warning(
                f"[VOICE-SYNC] Ignoring incomplete voice_command_deleted: "
                f"dog_id={dog_id!r} command_id={command_id!r}")
            return

        try:
            from services.media.voice_manager import get_voice_manager
            voice_manager = get_voice_manager()
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, lambda: voice_manager.delete_voice(dog_id, command_id)
            )
        except Exception as e:
            self.logger.error(f"[VOICE-SYNC] Delete error for {command_id}: {e}")
            return

        self._voice_sync_seen.pop((dog_id, command_id), None)

        if result.get('success'):
            self.logger.info(f"[VOICE-SYNC] Deleted {command_id} for dog {dog_id}")
        else:
            # Already absent is the normal case when the robot never had it.
            self.logger.info(
                f"[VOICE-SYNC] Delete {command_id} for dog {dog_id}: "
                f"{result.get('error')}")

    async def _handle_user_connected(self, data: dict):
        """Handle user_connected event from relay

        Sent when an app user connects to the robot.
        Expected format: {"type": "user_connected", "user_id": "user_123"}
        """
        user_id = data.get('user_id')
        self.logger.info(f"User connected: {user_id}")

        self._connected_user_id = user_id
        self._app_connected = True

        # Publish event for other services
        self.bus.publish(CloudEvent(
            subtype='user_connected',
            data={'user_id': user_id},
            source='relay_client'
        ))

        # Request fresh dog profiles when user connects
        await self.request_profiles()

        # The app gets mode / asleep / dogs from the relay's `robot_state`
        # push on connect (ROBOT-STATE v2 E2).
        await asyncio.sleep(1.0)
        from core.state import contract_mode as _contract_mode
        contract_mode = _contract_mode(self.state.get_mode())

        # Also send battery telemetry with mode (second chance for app to pick up mode)
        try:
            from services.power.battery_monitor import get_battery_monitor
            batt = get_battery_monitor()
            await self._send({
                'event': 'battery',
                'device_id': self.config.device_id,
                'level': batt.percentage,
                'voltage': batt.voltage,
                'charging': batt.charging_detected,
                'mode': contract_mode,
                'temperature': self.state.hardware.temperature,
            })
        except Exception as e:
            self.logger.debug(f"Could not send battery sync on connect: {e}")

        # Night-vision state on connect. Before 2026-10-24 the app only heard
        # night_mode_state on a transition or the 60 s heartbeat, so the
        # settings screen showed "waiting for the robot" for up to a minute.
        try:
            from modes.night_mode_controller import get_night_mode_controller
            nm = get_night_mode_controller()
            await self._send({
                'event': 'night_mode_state',
                'device_id': self.config.device_id,
                **nm.state_event_payload('user_connected sync'),
                'timestamp': time.time(),
            })
        except Exception as e:
            self.logger.debug(f"Could not send night_mode_state on connect: {e}")

        self.logger.info(f"Sent mode sync to app on connect: {contract_mode}")

    async def _handle_user_disconnected(self, data: dict):
        """Handle user_disconnected event from relay

        Sent after 5-min grace period when app user disconnects.
        Expected format: {"type": "user_disconnected", "user_id": "user_123"}

        Actions:
        - Clear user-specific state
        - Stop any pending operations that require user interaction
        - Keep Silent Guardian running (autonomous mode)
        """
        user_id = data.get('user_id')
        self.logger.info(f"User disconnected: {user_id}")

        self._connected_user_id = None
        self._app_connected = False

        # Stop any active missions (require user interaction)
        try:
            from orchestrators.mission_engine import get_mission_engine
            mission_engine = get_mission_engine()
            if mission_engine.active_session:
                self.logger.info("Stopping active mission due to user disconnect")
                mission_engine.stop_mission()
        except Exception as e:
            self.logger.warning(f"Could not stop mission on disconnect: {e}")

        # Stop any active programs
        try:
            from orchestrators.program_engine import get_program_engine
            program_engine = get_program_engine()
            if program_engine.active_session:
                self.logger.info("Stopping active program due to user disconnect")
                program_engine.stop_program()
        except Exception as e:
            self.logger.warning(f"Could not stop program on disconnect: {e}")

        # Close WebRTC sessions if active
        if self._webrtc_service:
            try:
                await self._webrtc_service.cleanup()
                self.logger.info("Closed WebRTC connections on user disconnect")
            except Exception as e:
                self.logger.warning(f"Could not close WebRTC on disconnect: {e}")

        # Publish event for other services
        self.bus.publish(CloudEvent(
            subtype='user_disconnected',
            data={'user_id': user_id},
            source='relay_client'
        ))

        # Note: Silent Guardian continues running - it's autonomous

    async def _ap_mode_now(self) -> bool:
        """True if hostapd is really serving our AP right now.

        is_ap_mode() runs a blocking pgrep and may grab the wifi manager's lock
        during an AP transition, so run it in the default executor rather than
        on this asyncio loop.
        """
        try:
            from services.network.wifi_manager import get_wifi_manager
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, get_wifi_manager().is_ap_mode)
        except Exception:
            return False

    async def _is_serving_local_ap(self) -> bool:
        """True if the robot is hosting its local AP AND has no cloud route.

        Station-mode association with an IP is stronger evidence of a usable
        cloud route than any AP bookkeeping, so if we are on a real network we
        dial the relay regardless of what the AP state claims. That keeps a
        wrong AP answer from silently stranding the robot off the cloud.
        """
        def _check() -> bool:
            from services.network.wifi_manager import get_wifi_manager
            wifi = get_wifi_manager()
            if not wifi.is_ap_mode():
                return False
            try:
                if wifi.is_connected():
                    return False
            except Exception:
                pass
            return True

        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _check)
        except Exception:
            return False

    async def _reconnect_loop(self):
        """Reconnection loop with exponential backoff (1s, 2s, 4s, ... max 30s)"""
        backoff = 1.0  # Start at 1 second

        while self._running:
            if not self._connected:
                # Don't dial the cloud relay while the robot is serving its
                # local AP — there's no internet route, so every attempt fails
                # after the backoff and just adds churn/log noise during a demo.
                # Wait out AP mode instead. (Checked off-loop so the blocking
                # pgrep in is_ap_mode() doesn't stall this event loop.)
                if await self._is_serving_local_ap():
                    if not self._ap_defer_logged:
                        self.logger.info(
                            "Relay reconnect deferred — local AP active")
                        self._ap_defer_logged = True
                    await asyncio.sleep(15)
                    continue

                if self._ap_defer_logged:
                    self.logger.info(
                        "Relay reconnect resuming — local AP no longer active")
                    self._ap_defer_logged = False

                self.logger.info(f"Attempting reconnection in {backoff:.1f}s...")
                await asyncio.sleep(backoff)

                if await self._connect():
                    backoff = 1.0  # Reset to 1 second on success
                    # Flush queued messages
                    await self._flush_queue()
                    # Replay events buffered while the socket was down
                    await self._flush_event_backlog()
                    # Start heartbeat and telemetry in background
                    self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
                    self._telemetry_task = asyncio.create_task(self._telemetry_loop())
                    self._outbox_task = asyncio.create_task(self._outbox_pump())
                    # Start receive loop
                    await self._receive_loop()
                    # Cancel background tasks when receive loop ends
                    if self._heartbeat_task:
                        self._heartbeat_task.cancel()
                    if self._telemetry_task:
                        self._telemetry_task.cancel()
                    self._cancel_outbox_pump()
                    self._on_socket_lost()
                else:
                    backoff = min(backoff * 2, 30.0)  # Double each time, cap at 30s
            else:
                await asyncio.sleep(1.0)

    async def _flush_event_backlog(self):
        """Replay events buffered while the relay socket was down.

        Events carry their original emission-time 'timestamp' and a unique
        'id'; the relay dedupes on id, so a replay can never double-count.
        """
        if not self._event_backlog:
            return
        self.logger.info(f"Replaying {len(self._event_backlog)} buffered events after reconnect")
        while self._event_backlog and self._connected:
            await self._send(self._event_backlog.popleft())

    async def _flush_queue(self):
        """Send queued messages after reconnection"""
        if not self._message_queue:
            return

        queue_size = len(self._message_queue)
        self.logger.info(f"Flushing {queue_size} queued messages")

        # Process queue
        messages_to_send = self._message_queue.copy()
        self._message_queue.clear()

        for msg in messages_to_send:
            if self._connected:
                await self._send(msg)
            else:
                break  # Stop if we lost connection again

    def _on_socket_lost(self) -> None:
        """Relay WebSocket ended (receive loop returned). Mark the link down
        so send paths queue instead of writing; the outbox pump is cancelled
        by the caller and restarted on reconnect, its rows untouched.
        (Called from _run and _reconnect_loop since 5be5c06 but was never
        defined, so the first socket drop raised AttributeError out of _run
        and the client never reached _reconnect_loop.)"""
        self._connected = False
        self._socket_lost_at = time.time()
        self.logger.warning(f"[RTC-TIMING] relay signaling websocket LOST "
                            f"(url={self.config.relay_url}) | t={self._socket_lost_at:.3f}")

    async def _run(self):
        """Main async run loop"""
        self._running = True

        if await self._connect():
            # Start heartbeat and telemetry in background
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            self._telemetry_task = asyncio.create_task(self._telemetry_loop())
            self._outbox_task = asyncio.create_task(self._outbox_pump())
            await self._receive_loop()
            # Cancel background tasks when receive loop ends
            if self._heartbeat_task:
                self._heartbeat_task.cancel()
            if self._telemetry_task:
                self._telemetry_task.cancel()
            self._cancel_outbox_pump()
            self._on_socket_lost()

        # Start reconnection loop if still running
        if self._running:
            await self._reconnect_loop()

    def _run_thread(self):
        """Thread entry point for running async loop"""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._run())
        finally:
            self._loop.close()

    def start(self) -> bool:
        """Start relay client in background thread"""
        if not self.config.enabled:
            self.logger.info("Relay client disabled - not starting")
            return False

        if self._thread and self._thread.is_alive():
            self.logger.warning("Relay client already running")
            return True

        self._thread = threading.Thread(
            target=self._run_thread,
            daemon=True,
            name="RelayClient"
        )
        self._thread.start()
        self.logger.info("Relay client started")
        return True

    def stop(self):
        """Stop relay client"""
        self.logger.info("Stopping relay client...")
        self._running = False

        # Cancel background tasks
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
        if self._telemetry_task:
            self._telemetry_task.cancel()
        self._cancel_outbox_pump()

        # Schedule disconnect in the event loop and wait for it (with goodbye message)
        if self._loop and self._connected:
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self._disconnect(send_goodbye=True), self._loop
                )
                future.result(timeout=3.0)  # Wait for disconnect to complete
            except Exception as e:
                self.logger.debug(f"Disconnect wait error: {e}")

        # Close session and wait for it
        if self._session and not self._session.closed:
            if self._loop:
                try:
                    future = asyncio.run_coroutine_threadsafe(self._session.close(), self._loop)
                    future.result(timeout=2.0)  # Wait for session close
                except Exception as e:
                    self.logger.debug(f"Session close error: {e}")

        # Wait for thread
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

        self.logger.info("Relay client stopped")

    def _get_dispenser_status_fields(self) -> Dict[str, Any]:
        try:
            from services.reward.dispenser import get_dispenser_service
            return get_dispenser_service().dispenser_status_fields()
        except Exception:
            return {}

    def _get_treats_remaining(self) -> int:
        """Get actual treats remaining from dispenser service"""
        try:
            from services.reward.dispenser import get_dispenser_service
            return get_dispenser_service().treats_remaining
        except Exception:
            return 0

    def _get_camera_health(self):
        """(camera_ok, camera_error) for telemetry.

        Read from the detector rather than state.hardware: update_hardware()
        is only called once at init, so a camera lost at runtime leaves the
        cached state saying True forever. Returns (None, None) if the detector
        isn't up yet so a startup race isn't reported as a camera fault.
        """
        try:
            from services.perception.detector import get_detector_service
            status = get_detector_service().get_camera_status()
            ok = bool(status.get('initialized'))
            return ok, (None if ok else (status.get('error_reason') or 'unknown'))
        except Exception as e:
            self.logger.debug(f"Camera health unavailable: {e}")
            return None, None

    def _send_network_state(self):
        """Emit a network_state event describing how to reach this robot.

        Runs in an executor (blocking nmcli/iw calls). Best-effort — never
        raises into the caller.
        """
        try:
            from services.network.wifi_manager import get_wifi_manager
            wifi = get_wifi_manager()
            status = wifi.get_connection_status()
            self.send_event('network_state', {
                'mode': 'ap' if wifi.is_ap_mode() else 'wifi',
                'ssid': status.get('ssid'),
                'ip': status.get('ip_address'),
                'signal': wifi.get_signal_dbm(),
                # Set when the AP was raised by a "network cancel" (power
                # button long press): the WiFi we walked away from.
                'cancelled_ssid': wifi.cancelled_ssid,
                'cancel_reason': wifi.cancel_reason,
                'local_ap': {
                    'ssid': wifi.get_ap_ssid(),
                    'password': wifi.AP_PASSWORD,
                    'ip': wifi.HOTSPOT_IP,
                    'api': f'http://{wifi.HOTSPOT_IP}:8000',
                    'ws': f'ws://{wifi.HOTSPOT_IP}:8000/ws/local',
                },
            })
        except Exception as e:
            self.logger.debug(f"network_state event failed: {e}")

    # ------------------------------------------------------------------
    # Relay protocol v2 (2026-11-06): durable outbox, settings, tools, audio
    # ------------------------------------------------------------------

    def _get_outbox(self):
        if self._outbox is None:
            from services.cloud.relay_outbox import get_relay_outbox
            self._outbox = get_relay_outbox()
        return self._outbox

    def enqueue_event(self, event: dict) -> Optional[int]:
        """Durably queue a contract-v2 event (thread-safe).

        `event` is the row POSTed to /events: {"event_id","type","device_id",
        "dog_id","timestamp","data":{...}}. The pump ships rows in seq order
        in batches of <=200; nothing bypasses it, so ordering holds across
        restarts. Works with the relay disabled or offline (rows accumulate
        up to the outbox cap) so producers never check connectivity.
        """
        try:
            seq = self._get_outbox().enqueue(event)
        except Exception as e:
            self.logger.error(f"[OUTBOX] enqueue failed: {e}")
            return None
        self._wake_outbox()
        return seq

    def _wake_outbox(self) -> None:
        loop, wake = self._loop, self._outbox_wake
        if loop and wake and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass

    def _cancel_outbox_pump(self) -> None:
        if self._outbox_task:
            self._outbox_task.cancel()
            self._outbox_task = None

    # ---- HTTP (HMAC) -------------------------------------------------

    def _http_headers(self) -> dict:
        ts = int(time.time())
        return {'X-Device-ID': self.config.device_id, 'X-Timestamp': str(ts),
                'X-Signature': self._generate_auth_signature(ts)}

    def _http_url(self, path: str) -> str:
        if path.startswith(('http://', 'https://')):
            return path
        return self._relay_http_base() + (path if path.startswith('/') else '/' + path)

    async def _http(self, method: str, path: str, *, json_body=None, data=None,
                    timeout: float = 15.0):
        """One authenticated request. Returns (status, parsed_json|bytes|None)."""
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession()
        url = self._http_url(path)
        async with self._session.request(
                method, url, json=json_body, data=data, headers=self._http_headers(),
                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            ctype = resp.headers.get('Content-Type', '')
            if 'json' in ctype:
                try:
                    body = await resp.json(content_type=None)
                except Exception:
                    body = None
            else:
                body = await resp.read()
            return resp.status, body

    def http_sync(self, method: str, path: str, *, json_body=None, data=None,
                  timeout: float = 15.0):
        """Thread-safe blocking wrapper for callers off the relay loop."""
        if not self._loop or self._loop.is_closed():
            raise RuntimeError('relay loop not running')
        fut = asyncio.run_coroutine_threadsafe(
            self._http(method, path, json_body=json_body, data=data, timeout=timeout), self._loop)
        return fut.result(timeout=timeout + 5)

    async def download(self, url: str, timeout: float = 20.0) -> Optional[bytes]:
        """GET a relay-hosted asset (audio) with device HMAC."""
        try:
            status, body = await self._http('GET', url, timeout=timeout)
            if 200 <= status < 300 and isinstance(body, (bytes, bytearray)):
                return bytes(body)
            self.logger.warning(f"[HTTP] download {url} -> {status}")
        except Exception as e:
            self.logger.warning(f"[HTTP] download {url} failed: {e}")
        return None

    def download_sync(self, url: str, timeout: float = 20.0) -> Optional[bytes]:
        if not self._loop or self._loop.is_closed():
            return None
        try:
            return asyncio.run_coroutine_threadsafe(
                self.download(url, timeout), self._loop).result(timeout=timeout + 5)
        except Exception as e:
            self.logger.warning(f"[HTTP] download_sync failed: {e}")
            return None

    def upload_media_sync(self, filepath: Optional[str], content_type: str = 'image/jpeg',
                          timeout: float = 20.0, filename: Optional[str] = None,
                          data: Optional[bytes] = None) -> Optional[str]:
        """Upload a file to the relay media store (POST /api/media/upload —
        the same endpoint the video path uses) and return an absolute
        download URL, or None. Used for treat / bark_episode stills."""
        import os
        if data is not None:
            blob = data            # in-memory image (scan crops are never written to disk)
        else:
            try:
                with open(filepath, 'rb') as f:
                    blob = f.read()
            except OSError as e:
                self.logger.warning(f"[MEDIA] cannot read {filepath}: {e}")
                return None
        form = aiohttp.FormData()
        form.add_field('device_id', str(self.config.device_id))
        form.add_field('file', blob, filename=filename or os.path.basename(filepath or 'image.jpg'),
                       content_type=content_type)
        try:
            status, body = self.http_sync('POST', '/api/media/upload', data=form, timeout=timeout)
        except Exception as e:
            self.logger.warning(f"[MEDIA] upload failed: {e}")
            return None
        if status != 200 or not isinstance(body, dict):
            self.logger.warning(f"[MEDIA] upload -> {status}")
            return None
        url = body.get('download_url') or body.get('url') or ''
        if url and not url.startswith('http'):
            url = self._relay_http_base() + url
        return url or None

    # ---- outbox pump: POST /events ----------------------------------

    OUTBOX_BATCH = 200
    OUTBOX_BACKOFF_MAX_S = 60.0

    async def _outbox_pump(self):
        """Single writer: POST /events in seq order, batches of <=200.

        A row leaves the queue only on the relay's word: marked sent on a
        per-row "accepted"/"duplicate", dropped on a per-row "rejected".
        A 2xx with no per-row detail accepts the whole batch. Any whole-batch
        failure (network, 4xx incl. 422 validation, 5xx) keeps every row
        pending and retries with exponential backoff (1 s .. 60 s) — a
        validation error never destroys queued events. Independent of the
        WebSocket — it only needs a route to the relay host.
        """
        self._outbox_wake = asyncio.Event()
        self._outbox_wake.set()
        loop = asyncio.get_running_loop()
        try:
            outbox = self._get_outbox()
        except Exception as e:
            self.logger.error(f"[OUTBOX] unavailable, pump idle: {e}")
            return
        backoff = 1.0
        try:
            while self._running:
                try:
                    await asyncio.wait_for(self._outbox_wake.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    pass
                self._outbox_wake.clear()
                while self._running:
                    # Wider window than one batch so rows the relay cannot take
                    # yet (held) never block the sendable rows behind them.
                    window = await loop.run_in_executor(None, outbox.pending, self.OUTBOX_BATCH * 5)
                    if not window:
                        backoff = 1.0
                        break
                    wire, unsendable = [], []
                    for seq, ev in window:
                        w = self._wire_event(ev)
                        (wire if w is not None else unsendable).append((seq, w if w is not None else ev))
                    wire = wire[:self.OUTBOX_BATCH]
                    if unsendable:
                        await loop.run_in_executor(None, outbox.mark_attempt, [s for s, _ in unsendable])
                        if time.time() - self._outbox_held_logged_at > 600:
                            self._outbox_held_logged_at = time.time()
                            kinds = sorted({ev.get('type') for _, ev in unsendable if isinstance(ev, dict)})
                            self.logger.warning(f"[OUTBOX] {len(unsendable)} row(s) held (no dog_id; relay "
                                                f"requires one on dog-scoped types) types={kinds}; kept pending")
                    if not wire:
                        backoff = 1.0
                        break
                    batch = wire
                    seqs = [seq for seq, _ in batch]
                    ok, sent_ids, rejected_ids = await self._post_events([ev for _, ev in wire])
                    if ok:
                        if sent_ids is None:
                            sent = seqs
                        else:
                            sent = [seq for seq, ev in wire if ev['event_id'] in sent_ids]
                        dropped = [seq for seq, ev in wire
                                   if seq not in sent and ev['event_id'] in rejected_ids]
                        held = [seq for seq in seqs if seq not in sent and seq not in dropped]
                        if sent:
                            await loop.run_in_executor(None, outbox.mark_sent, sent)
                        if dropped:
                            # Only a per-row "rejected" verdict removes a row.
                            await loop.run_in_executor(None, outbox.mark_attempt, dropped)
                            await loop.run_in_executor(None, outbox.mark_sent, dropped)
                            self._note_rejections([(ev, rejected_ids.get(ev['event_id']))
                                                   for seq, ev in wire if seq in dropped])
                            self.logger.warning(f"[OUTBOX] relay rejected {len(dropped)} row(s) "
                                                f"per-row; dropped")
                        if held:
                            # Relay neither accepted nor rejected these: stay pending.
                            await loop.run_in_executor(None, outbox.mark_attempt, held)
                        if self._outbox_fail_logged_at is not None:
                            self.logger.info("[OUTBOX] POST /events recovered")
                            self._outbox_fail_logged_at = None
                        self.logger.info(f"[OUTBOX] posted {len(sent)}/{len(batch)} event(s)"
                                         + (f", {len(held)} held" if held else ""))
                        if sent or dropped:
                            backoff = 1.0
                            continue
                        # No progress on a 2xx: back off rather than spin.
                    else:
                        await loop.run_in_executor(None, outbox.mark_attempt, seqs)
                    # One WARNING per outage (and every ~10 min while it lasts), DEBUG otherwise.
                    if (self._outbox_fail_logged_at is None
                            or time.time() - self._outbox_fail_logged_at > 600):
                        self._outbox_fail_logged_at = time.time()
                        self.logger.warning(f"[OUTBOX] POST /events failing (last status "
                                            f"{self._outbox_last_status}); rows kept, retrying with "
                                            f"backoff, pending="
                                            f"{await loop.run_in_executor(None, outbox.pending_count)}"
                                            + (f" | {self._outbox_last_body}"
                                               if getattr(self, '_outbox_last_body', '') else ""))
                    else:
                        self.logger.debug(f"[OUTBOX] POST /events failed; retry in {backoff:.0f}s")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, self.OUTBOX_BACKOFF_MAX_S)
                    self._outbox_wake.set()
                    break
                await loop.run_in_executor(None, outbox.prune)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.error(f"[OUTBOX] pump error: {e}")
        finally:
            self._outbox_wake = None

    # Relay EventIn (api.wimzai.com/openapi.json, 2026-11-06; relay change
    # 2026-11-07): required event_id, type (enum), ts; dog_id required on
    # every type EXCEPT `status` (device-scoped: battery/mode, no dog) —
    # the relay only fills a missing dog_id itself when the owner has
    # exactly one dog, otherwise it rejects the row. Optional duration_s,
    # data, device_id. No id_method / timestamp keys.
    # Home-wide types. `status` ships with no dog_id key; `mode_change` ships
    # "dog_id": null (ROBOT-STATE v2 E1: dog_id = null ALWAYS).
    DEVICE_SCOPED_TYPES = frozenset({'status', 'mode_change'})

    @classmethod
    def _wire_event(cls, ev: dict) -> Optional[dict]:
        """Queued row -> relay EventIn row, or None when the row cannot
        satisfy the schema (a dog-scoped type with no dog_id — the relay
        would reject it per-row; holding keeps it for a later rule change).
        `status` ships without a dog_id key. Rows from older builds
        ('id'/'timestamp') are rewritten so a restart ships them unchanged."""
        dog_id = ev.get('dog_id')
        etype = ev.get('type')
        # ROBOT-STATE v2 A6: a row nothing could attribute ships with
        # dog_id null and data.id_method "none". Rows queued by older builds
        # with no dog and no id_method stay held, as before.
        unattributed = (not dog_id and ev.get('id_method') == 'none')
        if not dog_id and not unattributed and etype not in cls.DEVICE_SCOPED_TYPES:
            return None
        data = dict(ev.get('data') or {})
        if ev.get('id_method') and 'id_method' not in data:
            data['id_method'] = ev['id_method']
        ts = ev.get('ts') or ev.get('timestamp')
        if etype == 'mode_change' and data.get('start') and 'next_mode' in data:
            # Row queued by a build before 2026-11-18: one per completed stay,
            # stamped when the stay ENDED. The relay reads mode_change as "the
            # robot entered `mode` at ts", so ship it at the stay's start.
            ts = data['start']
        out = {
            'event_id': ev.get('event_id') or ev.get('id'),
            'type': etype,
            'ts': ts,
            'data': data,
            'device_id': ev.get('device_id'),
        }
        if etype == 'mode_change':
            out['dog_id'] = None
        elif dog_id:
            out['dog_id'] = str(dog_id)
        elif unattributed:
            out['dog_id'] = None
        dur = ev.get('duration_s', data.get('duration_s'))
        if isinstance(dur, (int, float)):
            out['duration_s'] = max(0.0, min(float(dur), 86400.0))
        return out

    @staticmethod
    def _id_set(val) -> set:
        """Per-row lists may be bare ids or {"event_id": ...} objects."""
        out = set()
        for x in (val or []):
            if isinstance(x, dict):
                x = x.get('event_id') or x.get('id')
            if x:
                out.add(x)
        return out

    @staticmethod
    def _reject_reasons(val) -> dict:
        """The relay's per-row "rejected" list -> {event_id: reason or None}."""
        out = {}
        for x in (val or []):
            reason = None
            if isinstance(x, dict):
                reason = x.get('reason') or x.get('error') or x.get('detail') or x.get('message')
                x = x.get('event_id') or x.get('id')
            if x:
                out[x] = str(reason)[:300] if reason else None
        return out

    def _note_rejections(self, rows: list) -> None:
        """One WARNING per rejected row (type + the relay's reason) and a
        running count per type for get_status(). `rows` = (wire event, reason)."""
        for ev, reason in rows:
            etype = str(ev.get('type') or 'unknown')
            self._outbox_rejected_counts[etype] = self._outbox_rejected_counts.get(etype, 0) + 1
            self._outbox_last_rejection = {'type': etype, 'reason': reason, 'event_id': ev.get('event_id'),
                                           'at': time.time()}
            self.logger.warning(f"[OUTBOX] relay rejected type={etype} event_id={ev.get('event_id')} "
                                f"reason={reason or 'none given'}; dropped")

    async def _post_events(self, events: list):
        """POST /events. Returns (ok, accepted_ids|None, rejected).
        rejected = {event_id: the relay's reason or None}.

        ok=False -> network / auth / 4xx (incl. 422 validation) / 5xx:
                    whole batch stays pending, retry with backoff.
        accepted_ids=None -> 2xx with no per-row detail: all accepted.
        Per-row detail honoured when present: accepted + duplicate count as
        sent; rejected is the ONLY thing that drops a row; anything else
        stays pending.
        """
        if not self.config.device_id or not self.config.device_secret:
            return False, None, {}
        body = {'device_id': self.config.device_id, 'events': events}
        try:
            status, resp = await self._http('POST', '/events', json_body=body, timeout=20.0)
        except Exception as e:
            self._outbox_last_status = None
            self._outbox_last_body = ''
            self.logger.debug(f"[OUTBOX] POST /events error: {e}")
            return False, None, {}
        if 200 <= status < 300 or status == 409:
            if isinstance(resp, dict):
                acc = self._id_set(resp.get('accepted')) | self._id_set(
                    resp.get('duplicate') or resp.get('duplicates'))
                rej = self._reject_reasons(resp.get('rejected'))
                if acc or rej:
                    return True, acc, rej
            return True, None, {}
        self._outbox_last_status = status
        # Whole-batch refusal (4xx incl. 422 validation, 5xx): a contract or
        # auth mismatch to fix, never a reason to lose rows. The pump's
        # rate-limited outage WARNING carries this snippet.
        self._outbox_last_body = str(resp)[:300] if status in (400, 401, 403, 422) else ''
        self.logger.debug(f"[OUTBOX] POST /events -> {status} {self._outbox_last_body}")
        return False, None, {}

    # ---- settings -----------------------------------------------------

    def _settings_dog_ids(self) -> list:
        try:
            from core.dog_profile_manager import get_dog_profile_manager
            return [p.dog_id for p in get_dog_profile_manager().get_all_profiles() if p.dog_id]
        except Exception:
            return []

    async def fetch_settings(self) -> None:
        """GET /api/dogs/{dog_id}/settings for each paired dog and apply."""
        dog_ids = self._settings_dog_ids()
        if not dog_ids:
            self.logger.info("[SETTINGS] no paired dog ids yet; settings fetch skipped")
            return
        loop = asyncio.get_running_loop()
        from services.cloud.remote_settings import get_remote_settings
        rs = get_remote_settings()
        for dog_id in dog_ids:
            try:
                status, body = await self._http('GET', f'/api/dogs/{dog_id}/settings')
            except Exception as e:
                self.logger.warning(f"[SETTINGS] GET settings for {dog_id} failed: {e}")
                continue
            if status != 200 or not isinstance(body, dict):
                self.logger.warning(f"[SETTINGS] GET settings for {dog_id} -> {status}")
                continue
            settings = body.get('settings', body)
            if isinstance(settings, dict) and 'auto_checks' not in settings:
                # Relay brief 2026-12-26: auto_checks is read on connect. The
                # bulk document carries it today; ask for the key by itself
                # if a relay build ever leaves it out.
                try:
                    st, one = await self._http('GET', f'/api/dogs/{dog_id}/settings/auto_checks')
                    if st == 200 and isinstance(one, dict):
                        settings = {**settings, 'auto_checks': one if one.get('key') == 'auto_checks'
                                    else one.get('auto_checks', one)}
                except Exception as e:
                    self.logger.warning(f"[SETTINGS] GET auto_checks for {dog_id} failed: {e}")
            result = await loop.run_in_executor(
                None, lambda s=settings, d=dog_id: rs.apply(s, source='relay_get', dog_id=d))
            self.logger.info(f"[SETTINGS] dog {dog_id}: {result}")

    async def _handle_settings_updated(self, data: dict):
        """{type:"settings_updated", dog_id, key, value, version}"""
        key = data.get('key')
        if not key:
            self.logger.warning("settings_updated without key")
            return
        # Awaited here, and _receive_loop awaits this handler, so the next
        # frame on the socket (the relay's schedule_sync ~40 ms later) is not
        # read until the setting is applied.
        loop = asyncio.get_running_loop()
        try:
            from services.cloud.remote_settings import apply_settings_updated_frame
            result = await loop.run_in_executor(
                None, lambda: apply_settings_updated_frame(data, source='relay_push'))
            self.logger.info(f"[SETTINGS] push {key} v{data.get('version')} dog={data.get('dog_id')}: {result}")
        except Exception as e:
            self.logger.error(f"[SETTINGS] push apply failed: {e}")

    async def _handle_photo_upload_ack(self, data: dict):
        self.logger.info(f"[PHOTO] photo_upload_ack {({k: v for k, v in data.items() if k != 'device_id'})}")
        if data.get('kind') == 'frame_sample':      # Frame Feed v1: sent only once acked
            try:
                from services.perception.frame_feed import handle_ack as frame_feed_ack
                frame_feed_ack(data)
            except Exception as e:
                self.logger.debug(f"[PHOTO] frame_sample ack not applied: {e}")
            return
        try:
            from services.media.treat_evidence import handle_ack
            handle_ack(data)
        except Exception as e:
            self.logger.debug(f"[PHOTO] ack not applied: {e}")

    def _dog_identity_status(self) -> dict:
        try:
            from core.dog_identity import status_fields
            return status_fields(self.state.get_session_dog_id(), self.state.get_current_dog_id())
        except Exception:
            return {}

    async def _handle_sound_updated(self, data: dict):
        """{type:"sound_updated", sound_id, url|null, format?} -> override / reset."""
        sound_id = data.get('sound_id') or data.get('id')
        url = data.get('url')
        if not sound_id:
            self.logger.warning("sound_updated without sound_id")
            return
        loop = asyncio.get_running_loop()
        from services.media.sound_registry import get_sound_registry
        reg = get_sound_registry()
        if not url:
            res = await loop.run_in_executor(None, lambda: reg.reset(sound_id))
            self.logger.info(f"[SOUNDS] reset {sound_id}: {res}")
            return
        audio = await self.download(url)
        if not audio:
            self.logger.error(f"[SOUNDS] download failed for {sound_id}")
            return
        fmt = (data.get('format') or url.rsplit('.', 1)[-1].split('?')[0] or 'mp3').lower()
        fmt = self._audio_format(fmt, data.get('file'), audio)
        res = await loop.run_in_executor(None, lambda: reg.replace(sound_id, audio, fmt))
        self.logger.info(f"[SOUNDS] replace {sound_id}: {res}")

    _AUDIO_FORMATS = ('mp3', 'wav', 'm4a', 'aac', 'ogg', 'opus', 'webm')

    @classmethod
    def _audio_format(cls, fmt: str, file_name, audio: bytes) -> str:
        """A usable audio format: the one given, else the file name's
        extension, else read from the bytes. (Sound URLs such as
        /api/sounds/file/<dog>/<sound_id> carry no extension.)"""
        if fmt in cls._AUDIO_FORMATS:
            return fmt
        ext = str(file_name or '').rsplit('.', 1)[-1].lower()
        if ext in cls._AUDIO_FORMATS:
            return ext
        head = bytes(audio[:12])
        if head[:4] == b'RIFF':
            return 'wav'
        if head[:4] == b'OggS':
            return 'ogg'
        if head[4:8] == b'ftyp':
            return 'm4a'
        if head[:4] == b'\x1aE\xdf\xa3':
            return 'webm'
        return 'mp3'

    async def _sync_name_calls(self) -> None:
        """Dog Identity v1 (relay brief section 4): sound_updated is not
        replayed on reconnect, so on connect fetch any name_call_* recording
        (builtin false) this robot does not hold yet."""
        try:
            from core import dog_identity
            if not dog_identity.enabled():
                return
            from core.dog_profile_manager import get_dog_profile_manager
            from services.media.sound_registry import get_sound_registry
            reg = get_sound_registry()
            loop = asyncio.get_running_loop()
            dogs = [p.dog_id for p in get_dog_profile_manager().get_all_profiles() if getattr(p, 'dog_id', None)]
            for dog_id in dogs:
                status, body = await self._http('GET', f'/api/dogs/{dog_id}/sounds')
                rows = body.get('sounds') if isinstance(body, dict) else body
                if status != 200 or not isinstance(rows, list):
                    self.logger.warning(f"[SOUNDS] name-call sync: GET sounds for {dog_id} -> {status} "
                                        f"{str(body)[:200]}")
                    continue
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    sid = str(row.get('sound_id') or row.get('id') or '')
                    if not sid.startswith('name_call_') or row.get('builtin') is not False:
                        continue
                    if reg.has_override(sid):
                        continue
                    audio = await self.download(row.get('url') or f'/api/sounds/file/{dog_id}/{sid}')
                    if not audio:
                        self.logger.warning(f"[SOUNDS] name-call sync: download failed for {sid}")
                        continue
                    fmt = self._audio_format(str(row.get('format') or ''), row.get('file'), audio)
                    res = await loop.run_in_executor(None, lambda: reg.replace(sid, audio, fmt))
                    self.logger.info(f"[SOUNDS] name-call sync {sid}: {res}")
        except Exception as e:
            self.logger.warning(f"[SOUNDS] name-call sync failed: {e}")

    # ---- commands with command_id -> command_result ------------------

    def send_message(self, message: dict) -> None:
        """Thread-safe send through the normal (offline-queued) path."""
        message.setdefault('device_id', self.config.device_id)
        if not self._loop or self._loop.is_closed():
            if len(self._message_queue) < self._max_queue_size:
                self._message_queue.append(message)
            return
        asyncio.run_coroutine_threadsafe(self._send(message), self._loop)

    def _dispatch_v2_command(self, command: str, data: dict, params: dict,
                             rx_mono: Optional[float] = None) -> bool:
        """CONTRACT v2: a command frame carrying command_id is answered with
        {type:"command_result", command_id, ok, result, error} by the
        ToolDispatcher. Returns True when handled here."""
        command_id = data.get('command_id')
        # ROBOT-STATE v2 C1-C3 have exactly one implementation (the
        # dispatcher). One that arrives without a command_id still runs
        # there; there is nobody to answer, so its result is dropped.
        state_command = command in ('set_mode', 'select_dog', 'set_sleep')
        if not command_id and not state_command:
            return False
        try:
            from services.cloud.tool_dispatcher import get_tool_dispatcher
            disp = get_tool_dispatcher()
        except Exception as e:
            self.logger.error(f"[TOOL] dispatcher unavailable: {e}")
            return False
        if not disp.has_tool(command):
            return False
        args = dict(params or {})
        args.pop('command_id', None)
        args.pop('timestamp', None)
        if state_command:
            # Parameters are inside "data" (contract section 4). A missing
            # source means the relay did not stamp one.
            args = dict(data.get('data') or {}) if isinstance(data.get('data'), dict) else {}
            args.pop('timestamp', None)
            args.setdefault('source', 'relay')
        if not command_id:
            self.logger.warning(f"[CMD] {command} without command_id: running, no command_result")
            disp.dispatch({'id': None, 'name': command, 'args': args, 'received_mono': rx_mono,
                           'transport': 'relay'}, reply=lambda frame: None)
            return True
        disp.dispatch({'id': command_id, 'name': command, 'args': args, 'received_mono': rx_mono,
                       'transport': 'relay'}, reply=self.send_message)
        return True

    def send_event(self, event_type: str, data: dict):
        """Send event to relay (thread-safe)

        Format: {"event": "<type>", "device_id": "<id>", ...data fields...}
        The relay requires the "event" field to forward messages to the app.
        Device_id is included for routing/filtering on the relay/app side.
        """
        # Flat message format with "event" field as required by relay API
        # Always include device_id for proper routing
        message = {
            'event': event_type,
            'device_id': self.config.device_id,
            **data
        }

        # Stable id + timestamp so the relay can persist this as a durable
        # activity-history entry (GET /api/activity) that survives even when no
        # app is connected to receive it live. The robot is the authoritative
        # source of event time; setdefault never clobbers a caller that already
        # supplied its own id/timestamp. Stamped BEFORE the connectivity check
        # so a backlogged event keeps its true emission time, not its send time.
        message.setdefault('id', uuid.uuid4().hex)
        message.setdefault('timestamp', datetime.utcnow().isoformat() + 'Z')

        if not self._connected or not self._loop:
            # Relay down: buffer for replay-on-reconnect instead of dropping.
            self._event_backlog.append(message)
            return

        asyncio.run_coroutine_threadsafe(self._send(message), self._loop)

    @property
    def connected(self) -> bool:
        """Check if connected to relay"""
        return self._connected

    def get_status(self) -> dict:
        """Get relay client status"""
        return {
            'enabled': self.config.enabled,
            'connected': self._connected,
            'relay_url': self.config.relay_url,
            'device_id': self.config.device_id[:8] + '...' if self.config.device_id else None,
            'events_rejected': dict(self._outbox_rejected_counts),
            'events_rejected_last': self._outbox_last_rejection,
        }


# Singleton instance
_relay_client: Optional[RelayClient] = None
_relay_lock = threading.Lock()


def get_relay_client(config: Optional[RelayConfig] = None) -> RelayClient:
    """Get or create relay client singleton"""
    global _relay_client
    with _relay_lock:
        if _relay_client is None:
            if config is None:
                config = RelayConfig()
            _relay_client = RelayClient(config)
    return _relay_client


def configure_relay_from_yaml(config_dict: dict) -> RelayConfig:
    """Create RelayConfig from YAML config dictionary.

    Per-device .env overrides take precedence over the shared yaml so a single
    unit can be pointed at a different relay without forking robot_config.yaml.
    Order: RELAY_URL env > cloud.relay_url yaml > hard-coded fallback.
    """
    cloud_config = config_dict.get('cloud', {})

    device_id = cloud_config.get('device_id') or os.environ.get('DEVICE_ID', '')
    device_secret = cloud_config.get('device_secret') or os.environ.get('DEVICE_SECRET', '')
    relay_url = (
        os.environ.get('RELAY_URL')
        or cloud_config.get('relay_url')
        or 'wss://api.wimzai.com/ws/device'
    )

    return RelayConfig(
        enabled=cloud_config.get('enabled', False),
        relay_url=relay_url,
        device_id=device_id,
        device_secret=device_secret,
        reconnect_delay=cloud_config.get('reconnect_delay', 5.0),
        heartbeat_interval=cloud_config.get('heartbeat_interval', 30.0),
    )
