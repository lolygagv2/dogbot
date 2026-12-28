#!/usr/bin/env python3
"""
Coaching Engine for WIM-Z
Opportunistic trick training when dog approaches camera

State Machine:
WAITING_FOR_DOG -> ATTENTION_CHECK (2-3s) -> GREETING -> COMMAND -> WATCHING (10s) -> RESULT -> COOLDOWN

Features:
- ArUco-based dog identification
- Trick rotation (avoids repeating last 3 tricks per dog)
- Per-dog cooldowns
- Success/failure tracking
"""

import os
import sys
import time
import random
import threading
import logging
from enum import Enum
from typing import Dict, Any, Optional, List
from datetime import datetime
from dataclasses import dataclass, field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Core imports
from core.bus import get_bus, VisionEvent, publish_system_event
from services.perception.bark_detector import get_bark_detector_service
from core.state import get_state, SystemMode
from core.store import get_store
from core.data import get_wimz_store
from core.behavior_interpreter import get_behavior_interpreter

# Services
from services.media.usb_audio import get_usb_audio_service, set_agc
from services.reward.dispenser import get_dispenser_service
from services.media.led import get_led_service
from services.media.video_recorder import get_video_recorder
from services.cloud.relay_client import get_relay_client

logger = logging.getLogger(__name__)


class CoachState(Enum):
    """Coaching session state machine"""
    WAITING_FOR_DOG = "waiting_for_dog"
    ATTENTION_CHECK = "attention_check"
    GREETING = "greeting"
    COMMAND = "command"
    WATCHING = "watching"
    SUCCESS = "success"
    FAILURE = "failure"
    # Retry states - give dog second chance on first failure
    RETRY_GREETING = "retry_greeting"
    RETRY_COMMAND = "retry_command"
    RETRY_WATCHING = "retry_watching"
    FINAL_FAILURE = "final_failure"
    COOLDOWN = "cooldown"


@dataclass
class DogSession:
    """Tracking for individual dog coaching session"""
    dog_id: str
    dog_name: Optional[str] = None
    trick_requested: Optional[str] = None
    attention_start: Optional[float] = None
    command_time: Optional[float] = None
    behavior_detected: Optional[str] = None
    success: bool = False
    attempt: int = 1  # Track attempt number (1 or 2)
    # Spec-store linkage (WIMZ_Data_Architecture_Spec §4/§6)
    wimz_cue_event_id: Optional[str] = None
    wimz_response_event_id: Optional[str] = None
    response_confidence: Optional[float] = None
    response_ts_ms: Optional[int] = None


@dataclass
class DogHistory:
    """Per-dog coaching history"""
    last_tricks: List[str] = field(default_factory=list)  # Last 3 tricks
    last_session_time: float = 0.0
    total_sessions: int = 0
    successful_sessions: int = 0


class CoachingEngine:
    """
    Coaching Engine for opportunistic trick training

    Behavior:
    1. Wait for dog to enter camera view (via ArUco)
    2. Check for attention (still + facing camera for 2-3s)
    3. Greet dog by name
    4. Request ONE trick from rotation
    5. Watch for 10 seconds for behavior
    6. Success: celebrate + treat
    7. Failure: "Good try!" (no treat)
    8. 5-minute cooldown per dog
    """

    # Default tricks for rotation (loaded from config at runtime)
    # These are fallbacks if config not loaded
    # NOTE: 'crosses' removed - unreliable detection
    DEFAULT_TRICKS = ['sit', 'laydown', 'come', 'spin', 'speak']

    # Speak trick settings (loaded from config)
    SPEAK_TIMEOUT = 5.0      # Seconds to wait for barks
    SPEAK_MIN_BARKS = 1      # Minimum barks required
    SPEAK_MAX_BARKS = 2      # Maximum barks allowed (more = fail)

    def __init__(self, config: Dict[str, Any] = None):
        """Initialize coaching engine"""
        self.bus = get_bus()
        self.state = get_state()
        self.store = get_store()

        # Behavior interpreter (Layer 1) - handles all detection logic
        self.interpreter = get_behavior_interpreter()

        # Services
        self.audio = get_usb_audio_service()
        self.dispenser = get_dispenser_service()
        self.led = get_led_service()
        self.video_recorder = get_video_recorder()
        self._session_video_path: Optional[str] = None

        # Load tricks from interpreter config (Layer 2)
        self.TRICKS = self.interpreter.get_all_tricks()
        if not self.TRICKS:
            self.TRICKS = self.DEFAULT_TRICKS
        # All tricks from config are now coachable (stand renamed to come)
        logger.info(f"Available tricks for coaching: {self.TRICKS}")

        # Configuration - load from interpreter's trick_rules.yaml
        self.config = config or {}
        trick_config = self.interpreter.trick_rules
        coaching_config = getattr(self.interpreter, 'coaching_config', {})

        # Time dog must be visible before starting session (no stillness required)
        self.attention_duration = self.config.get('attention_duration',
            coaching_config.get('attention_duration_sec', 3.5))
        self.watch_duration = self.config.get('watch_duration', 10.0)  # Per-trick override below
        # Note: Per-dog cooldown removed - only global session cooldown (3 min) applies now

        # Dog identification mapping — loaded dynamically from profiles
        self.dog_names = self._load_dog_names()

        # Engine state
        self.running = False
        self.engine_thread = None
        self._lock = threading.Lock()

        # FSM state
        self.fsm_state = CoachState.WAITING_FOR_DOG
        self.current_session: Optional[DogSession] = None

        # Dog tracking
        self.dog_history: Dict[str, DogHistory] = {}
        # dog_id -> {first_seen, last_seen, frames_seen, frames_total, name}
        # Tracks presence ratio for session eligibility (3s + 66% in-frame)
        self.dogs_in_view: Dict[str, dict] = {}

        # Detection timing config
        # Reduced from 2.0s to 1.5s — at 4-10 FPS, 2s felt unresponsive
        self.detection_time_sec = 1.5      # Time dog must be visible
        self.presence_ratio_min = 0.55     # Min percentage in-frame
        self.stale_timeout_sec = 5.0       # Remove dog after this long unseen

        # Session statistics
        self.sessions_today = 0
        self.successes_today = 0

        # Testing/debug: force specific trick (None = random)
        self._forced_trick: Optional[str] = None
        # Timestamp of most recent force_trick call where the CALLER already played the
        # trick mp3 (Xbox press feedback). If engine reaches COMMAND state within
        # FORCED_TRICK_AUDIO_WINDOW_S of that, it skips its own redundant play.
        # App-side force_trick MUST NOT set this — the app plays no audio.
        self._forced_trick_at: float = 0.0
        FORCED_TRICK_AUDIO_WINDOW_S = 5.0  # noqa: shadow ref via self below
        self._forced_trick_audio_window_s = FORCED_TRICK_AUDIO_WINDOW_S
        # Dog identity attached to most recent force_trick (from app payload).
        # Used by _get_dog_name so TTS substitutes the correct name even when
        # ArUco hasn't yet identified the dog in the current session.
        self._forced_dog_id: Optional[str] = None
        self._forced_dog_name: Optional[str] = None

        # Demo mode: force specific dog identity (None = ArUco/auto)
        self._forced_dog: Optional[str] = None
        # KNOWN_DOGS now fetched dynamically from DogProfileManager (includes app-added dogs)

        # Bark tracking for 'speak' trick
        self.bark_count = 0
        self.bark_timestamps: List[float] = []
        self.listening_for_barks = False
        self._listening_started_at: float = 0.0  # When bark listening started (for stale event filtering)

        # Global session cooldown - prevents rapid-fire automatic sessions
        # Guide button can reset this to allow manual triggering
        self._last_session_end: float = 0.0

        # Tool hold (run_trick, 2026-11-06): while held the run loop idles so a
        # synchronous agent tool can own cue/pose/reward without the autonomous
        # engine racing it. start() must NOT reset this flag.
        self._held: bool = False
        self._hold_reason: Optional[str] = None
        self.global_session_cooldown_sec = 30.0  # 30 seconds between automatic sessions (was 180s — too long)

        logger.info("Coaching Engine initialized")

    def _load_dog_names(self) -> dict:
        """Load dog name mappings dynamically from dog profile manager"""
        names = {}
        try:
            from core.dog_profile_manager import get_dog_profile_manager
            pm = get_dog_profile_manager()
            for profile in pm.get_all_profiles():
                if profile.aruco_id is not None:
                    names[profile.aruco_id] = profile.name
                    names[f'aruco_{profile.aruco_id}'] = profile.name
        except Exception as e:
            logger.warning(f"Could not load dog profiles for coaching: {e}")
        logger.info(f"Coach dog names loaded: {names}")
        return names

    def reload_dog_names(self):
        """Reload dog names from profiles (called when profiles update)"""
        self.dog_names = self._load_dog_names()

    def start(self) -> bool:
        """Start coaching engine"""
        if self.running:
            logger.warning("[COACH] Engine already running")
            return True

        try:
            logger.info("[COACH] === Starting coach mode ===")

            # Step 1: Mode FSM transitions to COACH
            self.state.set_mode(SystemMode.COACH, "Coaching engine started")
            logger.info("[COACH] Step 1: Mode set to COACH")

            # Step 2: Audio announcement handled by main_treatbot._announce_mode()
            # Do NOT play here — causes double announcement with mode change handler
            logger.info("[COACH] Step 2: Skipping announcement (handled by mode change handler)")

            # Step 3: Now initialize detection and engine
            logger.info("[COACH] Step 3: Initializing detection pipeline")

            # Disable AGC for bark detection (raw energy levels needed)
            set_agc(False)
            logger.info("[COACH] AGC disabled for coaching mode (bark detection)")

            # Reset FSM state on start (fixes mode re-entry)
            self.fsm_state = CoachState.WAITING_FOR_DOG
            self.current_session = None
            self.dogs_in_view.clear()
            self.bark_count = 0
            self.bark_timestamps.clear()
            self.listening_for_barks = False
            if self._forced_trick:
                logger.info(f"[COACH] Discarding stale forced trick on re-entry: {self._forced_trick}")
            self._forced_trick = None
            self._forced_trick_at = 0.0
            self._forced_dog_id = None
            self._forced_dog_name = None
            logger.info("[COACH] State reset to WAITING_FOR_DOG")

            # Spec store session (dual-write; one session per coach activation)
            self.wimz = get_wimz_store()
            self.wimz_session_id = self.wimz.start_session(
                'coach', 'autonomous',
                model_versions={'detection': self.wimz.model_id_for('dogdetector_14'),
                                'pose': self.wimz.model_id_for('dogpose_14')})
            self._last_attempt_id = None

            # Subscribe to vision events (use string, not class)
            self.bus.subscribe('vision', self._on_vision_event)
            # Subscribe to audio events for bark detection (speak trick)
            self.bus.subscribe('audio', self._on_audio_event)

            # Start engine thread
            self.running = True
            self.engine_thread = threading.Thread(
                target=self._run_loop,
                daemon=True,
                name="CoachingEngine"
            )
            self.engine_thread.start()
            logger.info("[COACH] Step 3: Detection pipeline active, scanning for dogs")

            publish_system_event('coaching_started', {
                'tricks_available': self.TRICKS
            }, 'coaching_engine')

            logger.info("[COACH] === Coach mode fully started ===")
            return True

        except Exception as e:
            logger.error(f"[COACH] Failed to start coaching engine: {e}")
            return False

    def stop(self):
        """Stop coaching engine"""
        if not self.running:
            return

        logger.info("Stopping coaching engine...")
        self.running = False
        try:    # a spin clip left open would keep the short exposure
            from services.perception.spin_clip import peek_spin_clip
            sc = peek_spin_clip()
            if sc is not None and sc.active:
                sc.end('coach_stopped')
        except Exception as e:
            logger.debug(f"[COACH] spin clip end on stop failed: {e}")
        try:
            from services.ai.spin_facing import peek_spin_facing
            sf = peek_spin_facing()
            if sf is not None and sf.active:
                sf.end_cue('coach_stopped')
        except Exception as e:
            logger.debug(f"[COACH] spin facing end on stop failed: {e}")

        if self.engine_thread and self.engine_thread.is_alive():
            self.engine_thread.join(timeout=2.0)

        # Stop video recording if active (engine stopped mid-session)
        if self._session_video_path:
            try:
                self.video_recorder.stop_recording()
                logger.info(f"Coaching video saved (engine stopped): {self._session_video_path}")
            except Exception as e:
                logger.warning(f"Error stopping video on engine stop: {e}")
            self._session_video_path = None

        # Close the spec store session
        if getattr(self, 'wimz_session_id', None):
            self.wimz.end_session(self.wimz_session_id)
            self.wimz_session_id = None

        # Re-enable AGC when leaving coaching mode
        set_agc(True)
        logger.info("AGC re-enabled (leaving coaching mode)")

        publish_system_event('coaching_stopped', {
            'sessions_today': self.sessions_today,
            'successes_today': self.successes_today
        }, 'coaching_engine')

        logger.info("Coaching engine stopped")

    def _on_vision_event(self, event):
        """Handle vision events for dog detection"""
        if event.subtype == 'dog_detected':
            dog_id = event.data.get('dog_id')
            dog_name = event.data.get('dog_name')  # ArUco-identified name
            if not dog_id:
                return

            now = time.time()
            if dog_id not in self.dogs_in_view:
                # New dog - initialize tracking
                # Use forced dog name if set (demo mode), otherwise ArUco name
                if self._forced_dog:
                    resolved_name = self._forced_dog
                else:
                    resolved_name = dog_name if dog_name not in ['unknown', None] else None
                self.dogs_in_view[dog_id] = {
                    'first_seen': now,
                    'last_seen': now,
                    'frames_seen': 1,
                    'frames_total': 1,
                    'name': resolved_name
                }
                display_name = dog_name if dog_name and dog_name not in ['unknown', None] else dog_id
                logger.debug(f"Dog entered view for coaching: {display_name}")
            else:
                # Existing dog - update tracking
                entry = self.dogs_in_view[dog_id]
                entry['last_seen'] = now
                entry['frames_seen'] += 1
                entry['frames_total'] += 1  # Increment both counters together

                # Update name if ArUco identified (can happen anytime) — skip if forced dog is set
                if (not self._forced_dog and
                    dog_name and dog_name not in ['unknown', None] and entry['name'] is None):
                    entry['name'] = dog_name
                    logger.debug(f"Dog {dog_id} identified as {dog_name}")

                    # Announce name if session is active for this dog (late ArUco identification)
                    if (self.current_session and
                        self.current_session.dog_id == dog_id and
                        self.fsm_state in [CoachState.WATCHING, CoachState.RETRY_WATCHING]):
                        self._play_audio(f'{dog_name}.mp3')
                        self.current_session.dog_name = dog_name

        elif event.subtype == 'behavior_detected':
            # Track detected behaviors for coaching response
            watching_states = [CoachState.WATCHING, CoachState.RETRY_WATCHING]
            if self.fsm_state in watching_states and self.current_session:
                behavior = event.data.get('behavior')
                dog_name = event.data.get('dog_name')

                # The pose model's one-frame "spin" is unreliable and never
                # scores; it must not become the behavior reported for a
                # failed cue either. Only a spin confirmed as a full turn counts.
                if behavior == 'spin' and event.data.get('method') != 'turn':
                    behavior = None

                # Match by dog_name if available, otherwise accept any behavior
                if behavior:
                    self.current_session.behavior_detected = behavior
                    logger.info(f"Behavior detected during coaching: {behavior}")

                    # Spec pose event; id becomes training_attempt.response_event_id
                    try:
                        conf = event.data.get('confidence')
                        wimz_dog = self.wimz.get_or_create_dog(
                            legacy_id=self.current_session.dog_id,
                            name=self.current_session.dog_name)
                        ts_ms = int(time.time() * 1000)
                        self.current_session.wimz_response_event_id = self.wimz.log_event(
                            self.wimz_session_id, 'pose', {'pose': behavior},
                            dog_id=wimz_dog, ts_ms=ts_ms, confidence=conf,
                            model_id=self.wimz.model_id_for('dogpose_14'))
                        self.current_session.response_confidence = conf
                        self.current_session.response_ts_ms = ts_ms
                    except Exception as e:
                        logger.debug(f"wimz pose event failed: {e}")

    def _on_audio_event(self, event):
        """Handle audio events for bark detection (speak trick)"""
        if event.subtype == 'bark_detected':
            # Only count barks if we're actively listening (during 'speak' trick)
            if self.listening_for_barks and self.current_session:
                if self.current_session.trick_requested == 'speak':
                    # CRITICAL: Reject stale bark events from before listening started
                    # This prevents race conditions where threaded callbacks from old events
                    # (e.g., audio artifacts during command playback) execute after we start listening
                    if event.timestamp < self._listening_started_at:
                        logger.debug(f"Ignoring stale bark event from {event.timestamp:.3f} "
                                    f"(listening started {self._listening_started_at:.3f})")
                        return

                    # Bark gate already validated this is a real bark (energy-based detection)
                    # The confidence here is emotion classification, not bark detection
                    # So we count any bark the gate detected
                    self.bark_count += 1
                    self.bark_timestamps.append(time.time())
                    logger.debug(f"Bark detected during speak trick, count: {self.bark_count}")

                    # Check for too many barks (immediate fail)
                    if self.bark_count > self.SPEAK_MAX_BARKS:
                        logger.info(f"Too many barks ({self.bark_count}) - speak trick failed")
                        self.current_session.behavior_detected = 'too_many_barks'

    def _get_dog_name(self, dog_id: str) -> str:
        """Get friendly name for dog"""
        # Forced dog override (demo mode) takes priority over everything
        if self._forced_dog:
            return self._forced_dog

        # App-supplied dog name from most recent force_trick payload.
        # Honour when dog_id matches OR when no identifier was paired (best-effort).
        if self._forced_dog_name and (
            self._forced_dog_id is None or self._forced_dog_id == dog_id
        ):
            return self._forced_dog_name

        # First check ArUco-identified name from dogs_in_view tracking
        if dog_id in self.dogs_in_view:
            tracked_name = self.dogs_in_view[dog_id].get('name')
            if tracked_name:
                return tracked_name

        # Then check static mapping
        if dog_id in self.dog_names:
            return self.dog_names[dog_id]

        # Try extracting ArUco ID
        if dog_id.startswith('aruco_'):
            aruco_id = int(dog_id.split('_')[1])
            if aruco_id in self.dog_names:
                return self.dog_names[aruco_id]

        # Fall back to app-selected dog name (for generic tracker IDs like dog_0)
        try:
            from core.state import get_state
            state = get_state()
            if state.current_dog_name:
                return state.current_dog_name
        except Exception:
            pass

        return dog_id

    def _get_or_create_history(self, dog_id: str) -> DogHistory:
        """Get or create dog history"""
        if dog_id not in self.dog_history:
            self.dog_history[dog_id] = DogHistory()
        return self.dog_history[dog_id]

    def _can_coach_dog(self, dog_id: str) -> bool:
        """Check if dog is eligible for coaching.
        Per-dog cooldown removed - only global session cooldown (3 min) applies now."""
        return True

    def _select_trick(self, dog_id: str) -> str:
        """Select next trick in sequential rotation"""
        # Forced trick is one-shot: consume it now so the next session returns
        # to the normal rotation. (_get_dog_name already ran for this session,
        # so clearing the forced dog fields here is safe.) Keep _forced_trick_at
        # — the audio-suppression window is consumed later in the COMMAND state.
        if self._forced_trick:
            trick = self._forced_trick
            self._forced_trick = None
            self._forced_dog_id = None
            self._forced_dog_name = None
            logger.info(f"Using forced trick: {trick} (one-shot — rotation resumes next session)")
            return trick

        history = self._get_or_create_history(dog_id)

        # Sequential rotation: get last trick and pick the next one
        if history.last_tricks:
            last_trick = history.last_tricks[-1]
            try:
                last_idx = self.TRICKS.index(last_trick)
                next_idx = (last_idx + 1) % len(self.TRICKS)
            except ValueError:
                # Last trick not in current list, start from beginning
                next_idx = 0
        else:
            # No history, start from first trick
            next_idx = 0

        trick = self.TRICKS[next_idx]
        # "come" is judged by the dog approaching: a dog already at the robot
        # cannot show it, so take the next trick instead.
        if trick == 'come' and len(self.TRICKS) > 1 and self._come_by_approach() and self._come_judge.close_now():
            skipped = trick
            next_idx = (next_idx + 1) % len(self.TRICKS)
            trick = self.TRICKS[next_idx]
            logger.info(f"[COACH] {skipped} skipped: dog is already close -> {trick}")
        logger.info(f"Sequential rotation: {trick} (index {next_idx}/{len(self.TRICKS)-1})")
        return trick

    def _run_loop(self):
        """Main engine loop"""
        logger.info("Coaching engine loop started")

        while self.running:
            try:
                # Check system mode
                if self.state.get_mode() != SystemMode.COACH:
                    logger.info("Mode changed, stopping coaching engine")
                    break

                # Clean stale dog visibility
                self._cleanup_stale_dogs()

                # Held by an agent tool (run_trick): idle, don't drive the FSM.
                if self._held:
                    time.sleep(0.1)
                    continue

                # frames_total now increments in event handler alongside frames_seen
                # This ensures presence ratio works correctly with detection event timing

                # Run state machine
                self._process_state()

                time.sleep(0.1)

            except Exception as e:
                logger.error(f"Coaching engine error: {e}")
                time.sleep(1.0)

        logger.info("Coaching engine loop ended")

    def _cleanup_stale_dogs(self):
        """Remove dogs not seen recently"""
        cutoff = time.time() - self.stale_timeout_sec

        stale = [
            dog_id for dog_id, info in self.dogs_in_view.items()
            if info['last_seen'] < cutoff
        ]

        for dog_id in stale:
            del self.dogs_in_view[dog_id]

    def _process_state(self):
        """Process current FSM state"""
        if self.fsm_state == CoachState.WAITING_FOR_DOG:
            self._state_waiting_for_dog()

        elif self.fsm_state == CoachState.ATTENTION_CHECK:
            self._state_attention_check()

        elif self.fsm_state == CoachState.GREETING:
            self._state_greeting()

        elif self.fsm_state == CoachState.COMMAND:
            self._state_command()

        elif self.fsm_state == CoachState.WATCHING:
            self._state_watching()

        elif self.fsm_state == CoachState.SUCCESS:
            self._state_success()

        elif self.fsm_state == CoachState.FAILURE:
            self._state_failure()

        # Retry states - give dog second chance
        elif self.fsm_state == CoachState.RETRY_GREETING:
            self._state_retry_greeting()

        elif self.fsm_state == CoachState.RETRY_COMMAND:
            self._state_retry_command()

        elif self.fsm_state == CoachState.RETRY_WATCHING:
            self._state_retry_watching()

        elif self.fsm_state == CoachState.FINAL_FAILURE:
            self._state_final_failure()

        elif self.fsm_state == CoachState.COOLDOWN:
            self._state_cooldown()

    def _state_waiting_for_dog(self):
        """Wait for a dog to be visible and eligible"""
        now = time.time()

        # Check global cooldown
        time_since_last = now - self._last_session_end
        if self._last_session_end > 0 and time_since_last < self.global_session_cooldown_sec:
            # Log every ~5 seconds so user/developer knows WHY it's waiting
            if not hasattr(self, '_last_cooldown_log') or (now - self._last_cooldown_log) > 5.0:
                remaining = self.global_session_cooldown_sec - time_since_last
                logger.debug(f"Session cooldown: {remaining:.0f}s remaining (dog visible but waiting)")
                self._last_cooldown_log = now
            return

        # Collect all eligible dogs that meet presence requirements
        eligible_dogs = []
        for dog_id, info in self.dogs_in_view.items():
            if self._can_coach_dog(dog_id):
                time_elapsed = now - info['first_seen']
                presence_ratio = info['frames_seen'] / max(info['frames_total'], 1)

                # 3 seconds elapsed AND minimum presence ratio
                if time_elapsed >= self.detection_time_sec and presence_ratio >= self.presence_ratio_min:
                    has_aruco_name = info.get('name') is not None
                    eligible_dogs.append((dog_id, info, has_aruco_name, time_elapsed, presence_ratio))

        if not eligible_dogs:
            return

        # Sort to prefer ArUco-identified dogs (those with name field set)
        # ArUco dogs (has_aruco_name=True) sort before generic dogs (has_aruco_name=False)
        eligible_dogs.sort(key=lambda x: (not x[2], -x[3]))  # ArUco first, then longest visible

        # Select the best candidate
        dog_id, info, has_aruco_name, time_elapsed, presence_ratio = eligible_dogs[0]
        display_name = info.get('name') or dog_id
        logger.debug(f"Selected {display_name} for coaching "
                    f"({time_elapsed:.1f}s, {presence_ratio*100:.0f}% presence, "
                    f"ArUco: {has_aruco_name})")

        self._start_session(dog_id)

    def _start_session(self, dog_id: str):
        """Start a coaching session with a dog"""
        dog_name = self._get_dog_name(dog_id)

        # Note: Previously required ArUco identification for dog_0/dog_1 etc.
        # Removed - coach any detected dog, ArUco just gives us the name

        trick = self._select_trick(dog_id)

        self.current_session = DogSession(
            dog_id=dog_id,
            dog_name=dog_name,
            trick_requested=trick
        )

        # C3.1: the dog being coached right now, for the voice fallback chain
        try:
            from core.state import get_state
            get_state().set_coach_dog(dog_id)
        except Exception:
            pass

        self.fsm_state = CoachState.GREETING
        logger.info(f"[COACH] Session started: dog={dog_name}, trick={trick}")

    def _state_attention_check(self):
        """Verify dog is still attentive"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        dog_id = self.current_session.dog_id

        # Check dog is still visible
        if dog_id not in self.dogs_in_view:
            logger.info("Dog left during attention check")
            self.fsm_state = CoachState.WAITING_FOR_DOG
            self.current_session = None
            try:
                from core.state import get_state
                get_state().clear_coach_dog()
            except Exception:
                pass
            return

        # Attention confirmed
        self.fsm_state = CoachState.GREETING

    def _state_greeting(self):
        """Greet the dog by name"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        dog_name = self.current_session.dog_name or 'dog'
        trick = self.current_session.trick_requested or "trick"

        # Send coach_progress event for greeting stage
        self._emit_coach_progress({
            'stage': 'greeting',
            'dog_name': dog_name,
            'trick': trick
        })

        # Start video recording for this coaching session
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = dog_name.lower().replace(' ', '_')
            filename = f"coach_{safe_name}_{trick}_{timestamp}.mp4"
            self._session_video_path = self.video_recorder.start_recording(filename)
            logger.info(f"Started coaching video: {self._session_video_path}")
        except Exception as e:
            logger.warning(f"Could not start video recording: {e}")
            self._session_video_path = None

        # LED attention pattern
        if self.led:
            self.led.set_pattern('attention', duration=2.0)

        # Step 4 (per-session): Play dog name and wait for completion
        dog_id = self.current_session.dog_id if self.current_session else None
        name_played = False

        # Check if we have an ArUco-identified name
        has_aruco_name = (dog_name != 'dog' and dog_name != dog_id and
                          dog_name not in [None, 'unknown', ''])

        if has_aruco_name:
            logger.info(f"[DOG-ID] Marker detected: {dog_id} → {dog_name}")
        else:
            logger.info(f"[DOG-ID] No marker after 3s, using generic greeting")

        # Try custom voice for dog name via play_command (only if identified)
        if has_aruco_name and dog_id and self.audio:
            result = self.audio.play_command(dog_name.lower(), dog_id=dog_id)
            if result.get('success'):
                name_played = True
                if result.get('voice_source') == 'custom':
                    logger.info(f"[COACH] Using custom voice for '{dog_name}'")
                self.audio.wait_for_completion(timeout=5.0)
                logger.info(f"[COACH] Name audio finished for '{dog_name}'")

        if not name_played:
            # Play dog's name audio (app uploads as name.mp3)
            self._play_audio('name.mp3', wait=True, timeout=5.0)

        logger.info(f"[COACH] Greeting audio complete")

        time.sleep(0.5)  # Brief pause between name and command

        logger.info("[COACH] Greeting complete → COMMAND")
        self.fsm_state = CoachState.COMMAND

    def _state_command(self):
        """Give the trick command"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        trick = self.current_session.trick_requested

        # Send coach_progress event for command stage
        self._emit_coach_progress({
            'stage': 'command',
            'trick': trick,
            'dog_name': self.current_session.dog_name
        })

        # Say the trick command using audio file from config (Layer 2)
        trick_rules = self.interpreter.get_trick_rules(trick)
        audio_file = trick_rules.get('audio_command', f'{trick}.mp3')

        # If Xbox controller just played the same trick name as press feedback,
        # skip our redundant play to avoid "sit sit" / "speak speak" doubles.
        force_age = time.time() - self._forced_trick_at if self._forced_trick_at else None
        skip_audio = (
            force_age is not None
            and force_age <= self._forced_trick_audio_window_s
        )

        if skip_audio:
            logger.info(f"[COACH] Skipping command audio for '{trick}' (Xbox already announced {force_age:.1f}s ago)")
            self._forced_trick_at = 0.0  # consume — don't suppress next command
        else:
            # For speak trick: suppress bark detection during audio playback to prevent
            # speaker echo from triggering false bark events
            if trick == 'speak':
                speak_bark_svc = get_bark_detector_service()
                if speak_bark_svc:
                    # Suppress for estimated audio duration. We'll wait after audio
                    # to ensure suppression ends before we start listening.
                    speak_bark_svc.suppress_detection(2.5)
                    logger.debug("Bark detection suppressed for speak command audio")

            # Frame Feed v1: cue burst at the moment the cue sound starts (no-op while off)
            try:
                from services.perception.frame_feed import request_burst as _ff_burst
                _ff_burst('cue', cue=trick)
            except Exception:
                pass
            self._pose_v2_begin(trick, trick_rules)
            self._come_begin(trick)
            self._spin_clip_begin(trick)
            self._play_audio(audio_file, wait=True, timeout=5.0)

        # CRITICAL: Reset behavior tracking AFTER audio finishes
        # If we reset before audio, the dog's pose gets tracked during the 3s audio playback
        # and by the time we enter WATCHING, hold time has already accumulated
        self.interpreter.reset_tracking()

        # Set target behavior so interpreter is "sticky" on what we're looking for.
        # This prevents classifier flicker (e.g., lie↔sit at boundary aspect ratios)
        # from resetting the hold timer during the watching window.
        # Skip sticky target for tricks with alternatives (e.g., 'come' accepts stand OR sit)
        # — sticky mode on one behavior blocks detection of the other.
        trick_rules = self.interpreter.get_trick_rules(trick)
        target_behavior = trick_rules.get('required_behavior')
        alternatives = trick_rules.get('alternative_behaviors', [])
        if target_behavior and trick != 'speak' and not alternatives:
            self.interpreter.set_target_behavior(target_behavior)

        # Start listening for barks if speak trick
        if trick == 'speak':
            # Wait for bark suppression to end + buffer for bark gate grace period.
            # Suppression was 2.5s, audio is ~2s, so ~0.5s suppression remains.
            # Add 0.7s buffer (covers remaining suppression + 150ms grace period + margin).
            # Total wait: 1.2s after audio ends ensures clean slate for dog's bark.
            time.sleep(1.2)
            self.bark_count = 0
            self.bark_timestamps = []
            self._listening_started_at = time.time()  # Record BEFORE enabling (for stale event filtering)
            self.listening_for_barks = True
            self._start_speak_judge()
            logger.debug(f"Listening for barks (speak trick) from {self._listening_started_at:.3f}...")

        self.current_session.command_time = time.time()
        self._pose_v2_watching()

        # Spec cue_issued event; id becomes training_attempt.cue_event_id
        try:
            wimz_dog = self.wimz.get_or_create_dog(
                legacy_id=self.current_session.dog_id,
                name=self.current_session.dog_name)
            self.current_session.wimz_cue_event_id = self.wimz.log_event(
                self.wimz_session_id, 'cue_issued',
                {'trick': trick, 'cue_type': 'voice', 'text': f'{trick}.mp3'},
                dog_id=wimz_dog, label_source='auto_rule')
        except Exception as e:
            logger.debug(f"wimz cue event failed: {e}")

        self.fsm_state = CoachState.WATCHING
        logger.info(f"[COACH] Command issued: {trick} (target={target_behavior}) → WATCHING")

    def _report_attempt(self, result: str, confidence: Optional[float] = None,
                        behavior: Optional[str] = None) -> None:
        """Relay `trick_attempt` row for the cue just resolved (2026-11-08).
        result: success | no_dog | wrong_pose | timeout. Called once per cue
        (first command and the retry are separate cues)."""
        s = self.current_session
        if not s:
            return
        if s.trick_requested == 'come' and getattr(self, '_come_active', False):
            try:
                from services.ai.pose_v2 import peek_pose_v2
                pv = peek_pose_v2()
                if pv is not None:
                    pv.note_extra('come', getattr(self, '_come_last', None) or self._come_judge.verdict())
            except Exception:
                pass
            self._come_judge.end()
        self._pose_v2_end(result, confidence, behavior)
        judged_by = None
        try:
            from services.ai.spin_facing import peek_spin_facing
            sf = peek_spin_facing()
            if sf is not None and sf.active:
                done = sf.end_cue(result, confidence, behavior)
                if done:
                    judged_by = f"{done['decided_by']} (spin_mode {done['mode']}; see spin.json)"
        except Exception as e:
            logger.debug(f"[COACH] spin facing end failed: {e}")
        try:
            from services.perception.spin_clip import peek_spin_clip
            sc = peek_spin_clip()
            if sc is not None and sc.active:
                sc.end(result, confidence, behavior, judged_by=judged_by)
        except Exception as e:
            logger.debug(f"[COACH] spin clip end failed: {e}")
        try:
            from services.cloud.behavior_events import publish_trick_attempt
            publish_trick_attempt('coach', s.trick_requested, result, confidence=confidence,
                                  dog_id=s.dog_id, dog_name=s.dog_name, attempt=s.attempt,
                                  behavior=behavior)
        except Exception as e:
            logger.debug(f"[COACH] trick_attempt publish failed: {e}")

    # ---- "come" judged by approach (services/ai/come_judge.py) ---------
    @property
    def _come_judge(self):
        from services.ai.come_judge import get_come_judge
        return get_come_judge()

    def _come_by_approach(self) -> bool:
        try:
            from services.ai.come_judge import read_mode
            return read_mode() == 'approach'
        except Exception:
            return False

    def _come_begin(self, trick: str) -> None:
        self._come_active = False
        if trick == 'come' and self._come_by_approach():
            self._come_judge.begin()
            self._come_active = True

    def _come_apply(self, trick: str, result) -> None:
        """For "come": the pass comes from the dog approaching, whatever its
        pose. The pose rules' own answer has already been noted."""
        if trick != 'come' or not getattr(self, '_come_active', False):
            return
        v = self._come_judge.verdict() or {'passed': False, 'why': None}
        self._come_last = v
        result.completed = bool(v['passed']) and result.blocked != 'two_dogs'
        result.behavior_detected = 'approach' if result.completed else None
        result.confidence = float(v.get('confidence') or 0.0) if result.completed else 0.0
        if result.completed:
            logger.info(f"[COACH] come: passed by approach ({v['why']} at {v['at_s']} s, baseline {v['baseline']})")

    # ---- pose_v2 picture classifier (services/ai/pose_v2.py) -----------
    def _pose_v2_begin(self, trick: str, trick_rules: Dict[str, Any]) -> None:
        """The cue is about to be spoken: the classifier starts taking notes."""
        try:
            from services.ai.pose_v2 import peek_pose_v2
            pv, s = peek_pose_v2(), self.current_session
            if pv is not None and s is not None and trick != 'speak':
                pv.begin_cue(trick, s.dog_id, s.dog_name, s.attempt, trick_rules.get('required_behavior'))
        except Exception as e:
            logger.debug(f"[COACH] pose_v2 begin failed: {e}")

    def _spin_clip_begin(self, trick: str) -> None:
        """Spin cue: save every camera frame until the answer window ends
        (services/perception/spin_clip.py). Records only; judges nothing."""
        try:
            from services.perception.spin_clip import get_spin_clip
            s = self.current_session
            if s is not None:
                get_spin_clip().begin(trick, s.dog_id, s.dog_name, s.attempt)
        except Exception as e:
            logger.debug(f"[COACH] spin clip begin failed: {e}")
        self._spin_facing_begin(trick)

    # ---- spin judged by facing (services/ai/spin_facing.py) -------------
    def _spin_facing_begin(self, trick: str) -> None:
        """Spin cue: the facing model starts looking (setting spin_mode:
        live = it decides, practice = notes only, off = nothing)."""
        self._spin_mode = None
        if trick != 'spin':
            return
        try:
            from services.ai.spin_facing import peek_spin_facing
            from services.perception.spin_clip import peek_spin_clip
            sf, sc, s = peek_spin_facing(), peek_spin_clip(), self.current_session
            if sf is None or s is None:
                return
            clip = getattr(sc, '_clip', None) if sc is not None else None
            self._spin_mode = sf.begin_cue(s.dog_id, s.dog_name, s.attempt,
                                           clip_dir=clip['dir'] if clip else None)
        except Exception as e:
            logger.debug(f"[COACH] spin facing begin failed: {e}")

    def _spin_apply(self, trick: str, result) -> None:
        """For "spin" with the LIVE setting: pass as soon as the facing rule
        has passed. What the old rule says is noted first, whoever decides."""
        if trick != 'spin':
            return
        try:
            from services.ai.spin_facing import peek_spin_facing
            sf = peek_spin_facing()
            if sf is None or not sf.active:
                return
            sf.note_old_rule(bool(result.completed), result.behavior_detected, result.confidence)
            verdict = sf.live_verdict()
        except Exception:
            verdict = None
        if verdict is None:
            return                       # practice / off / the model is not answering: the old rule decides
        passed, conf = verdict
        result.completed = bool(passed) and result.blocked != 'two_dogs'
        result.behavior_detected = 'spin' if result.completed else None
        result.confidence = conf if result.completed else 0.0
        if result.completed:
            logger.info("[COACH] spin: passed by the facing rule")

    def _spin_live(self) -> bool:
        return getattr(self, '_spin_mode', None) == 'live'

    def _pose_v2_watching(self) -> None:
        try:    # spin clip: the answer window starts now
            from services.perception.spin_clip import get_spin_clip
            s, sc = self.current_session, get_spin_clip()
            if s is not None:
                if not sc.active:
                    sc.begin(s.trick_requested, s.dog_id, s.dog_name, s.attempt)   # the cue sound was skipped
                sc.mark_watching()
        except Exception as e:
            logger.debug(f"[COACH] spin clip watching failed: {e}")
        try:    # spin facing: the answer window starts now
            from services.ai.spin_facing import peek_spin_facing
            s, sf = self.current_session, peek_spin_facing()
            if s is not None and sf is not None and s.trick_requested == 'spin':
                if not sf.active:
                    self._spin_facing_begin('spin')          # the cue sound was skipped
                sf.mark_watching()
        except Exception as e:
            logger.debug(f"[COACH] spin facing watching failed: {e}")
        try:    # "come": the answer window starts now
            s = self.current_session
            if s is not None and s.trick_requested == 'come' and self._come_by_approach():
                j = self._come_judge
                if not getattr(self, '_come_active', False) or time.time() - (j._t_cue or 0) > 8.0:
                    self._come_begin('come')     # the cue sound was skipped
                j.watching()
        except Exception as e:
            logger.debug(f"[COACH] come watching failed: {e}")
        try:
            from services.ai.pose_v2 import peek_pose_v2
            pv, s = peek_pose_v2(), self.current_session
            if pv is not None and s is not None and s.trick_requested != 'speak':
                if pv._cue is None:      # the cue sound was skipped (controller already said it)
                    pv.begin_cue(s.trick_requested, s.dog_id, s.dog_name, s.attempt,
                                 self.interpreter.get_trick_rules(s.trick_requested).get('required_behavior'))
                pv.mark_watching()
        except Exception:
            pass

    def _pose_v2_apply(self, result) -> bool:
        """LIVE setting, sit / lie down only: the classifier's vote replaces
        the rules' `completed`. Returns True when it decided. In PRACTICE (and
        for every other trick) the result is left exactly as the rules made it."""
        try:
            from services.ai.pose_v2 import peek_pose_v2
            pv = peek_pose_v2()
            if pv is not None:      # keep what the rules said, whoever decides
                pv.note_rules(bool(result.completed), result.behavior_detected, result.confidence)
            verdict = pv.live_verdict() if pv is not None else None
        except Exception:
            verdict = None
        if verdict is None:
            return False
        passed, conf = verdict
        result.completed = bool(passed) and not result.blocked
        if result.completed:
            result.behavior_detected = self.interpreter.get_trick_rules(
                self.current_session.trick_requested).get('required_behavior')
            result.confidence = conf
        return True

    def _pose_v2_end(self, result: str, confidence: Optional[float], behavior: Optional[str]) -> None:
        try:
            from services.ai.pose_v2 import peek_pose_v2
            pv = peek_pose_v2()
            if pv is not None:
                pv.end_cue(result, confidence, behavior)
        except Exception as e:
            logger.debug(f"[COACH] pose_v2 end failed: {e}")

    def _failure_result(self, behavior_seen: Optional[str]) -> str:
        """Classify an unsuccessful watch window: the dog did something else
        (wrong_pose), the dog is no longer in view (no_dog), or nothing at all
        happened while it was there (timeout)."""
        if behavior_seen:
            return 'wrong_pose'
        s = self.current_session
        if s and s.dog_id not in self.dogs_in_view:
            return 'no_dog'
        return 'timeout'

    # ---- scoring gates (coaching session 2026-12-27) ----------------------

    BACK_UP_REPEAT_S = 6.0        # "back up" at most this often
    BACK_UP_MAX_EXTRA_S = 10.0    # extra watch time granted while the dog is too close

    def _unscorable_wait(self, trick: str, dog_name: str) -> float:
        """Called every watching tick. While the interpreter cannot score the
        dog (box cut by the frame edge / too large) say "back up" and add the
        time spent that way to the watch window (capped). Returns the extra
        seconds granted so far for this cue."""
        now = time.time()
        key = self.current_session.command_time if self.current_session else None
        st = getattr(self, '_unscorable', None)
        if st is None or st['key'] != key:
            st = self._unscorable = {'key': key, 'extra': 0.0, 'tick': now, 'said': 0.0, 'reason': None}
        dt = min(max(now - st['tick'], 0.0), 0.5)
        st['tick'] = now
        try:
            reason = self.interpreter.blocked_reason()
        except Exception:
            reason = None
        if not reason:
            return st['extra']
        if reason in ('cut', 'too_large'):
            st['extra'] = min(self.BACK_UP_MAX_EXTRA_S, st['extra'] + dt)
        if now - st['said'] >= self.BACK_UP_REPEAT_S:
            st['said'] = now
            if reason == 'two_dogs':
                logger.info(f"[COACH] Not scoring {trick}: two dogs in view, cannot tell which is {dog_name}")
            else:
                logger.info(f"[COACH] Not scoring {trick}: dog {reason.replace('_', ' ')} — asking it to back up")
                self._play_audio('back_up.mp3', wait=False)
            self._emit_coach_progress({'stage': 'two_dogs' if reason == 'two_dogs' else 'back_up',
                                       'trick': trick, 'dog_name': dog_name, 'reason': reason})
        return st['extra']

    def _start_speak_judge(self) -> None:
        """Speak trick: score the microphone with the bark classifier for the
        listening window (services/media/speak_judge.py)."""
        self._finish_speak_judge('abandoned')
        try:
            from services.media.speak_judge import SpeakJudge
            judge = SpeakJudge()
            if judge.start():
                self._speak_judge = judge
            else:
                logger.warning("[COACH] speak judge unavailable — falling back to the bark gate")
        except Exception as e:
            logger.warning(f"[COACH] speak judge failed to start: {e}")

    def _speak_verdict(self, min_barks: int):
        """(spoke, confidence). With the judge: a classifier-accepted bark
        that began after listening started; confidence is its bark score.
        Without it (no mic / no model): the old gate count, confidence 0.5."""
        judge = getattr(self, '_speak_judge', None)
        if judge is not None and judge.available:
            best = judge.best_bark(self._listening_started_at)
            return (True, round(float(best['bark']), 3)) if best else (False, 0.0)
        return (self.bark_count >= min_barks, 0.5)

    def _finish_speak_judge(self, result: str) -> None:
        judge, self._speak_judge = getattr(self, '_speak_judge', None), None
        if judge is None:
            return
        try:
            summary = judge.summary()
            path = judge.finish(result)
            if result != 'abandoned':
                logger.info(f"[COACH] speak {result}: {summary} clip={path}")
        except Exception as e:
            logger.debug(f"[COACH] speak judge finish: {e}")

    def _state_watching(self):
        """Watch for behavior response using BehaviorInterpreter (Layer 1)"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        watch_elapsed = time.time() - self.current_session.command_time
        expected_trick = self.current_session.trick_requested
        dog_name = self.current_session.dog_name or 'unknown'

        # Get trick-specific timeout from config (Layer 2)
        trick_rules = self.interpreter.get_trick_rules(expected_trick)
        detection_window = trick_rules.get('detection_window_sec', self.watch_duration)

        # Special handling for speak trick (bark-based)
        if expected_trick == 'speak':
            speak_rules = trick_rules
            min_barks = speak_rules.get('min_barks', self.SPEAK_MIN_BARKS)
            max_barks = speak_rules.get('max_barks', self.SPEAK_MAX_BARKS)
            speak_timeout = speak_rules.get('detection_window_sec', self.SPEAK_TIMEOUT)

            # Check for too many barks (fail immediately)
            if self.bark_count > max_barks:
                self.listening_for_barks = False
                self.fsm_state = CoachState.FAILURE
                logger.info(f"Speak failed - too many barks ({self.bark_count})")
                self._finish_speak_judge('too_many_barks')
                self._report_attempt('wrong_pose', behavior='too_many_barks')
                return

            # A real bark after the cue (classifier score, not the energy gate)
            spoke, speak_conf = self._speak_verdict(min_barks)
            if spoke:
                self.listening_for_barks = False
                self.current_session.success = True
                self.current_session.behavior_detected = 'bark'
                self.fsm_state = CoachState.SUCCESS
                logger.info(f"Success! Dog spoke (bark score {speak_conf:.2f}, gate events {self.bark_count})")
                self._finish_speak_judge('success')
                self._report_attempt('success', confidence=speak_conf, behavior='bark')
                return

            # Check timeout (no barks or not enough)
            if watch_elapsed >= speak_timeout:
                self.listening_for_barks = False
                self.fsm_state = CoachState.FAILURE
                logger.info(f"Speak timeout - no bark heard (gate events {self.bark_count})")
                self._finish_speak_judge('timeout')
                self._report_attempt(self._failure_result(None))
                return

            return  # Keep watching for barks

        # Standard pose-based tricks - use BehaviorInterpreter (Layer 1)
        result = self.interpreter.check_trick(expected_trick, dog_id=dog_name)

        # Send periodic coach_progress during watching (~every 500ms)
        # Throttle by checking if half-second boundary crossed
        if int(watch_elapsed * 2) != int((watch_elapsed - 0.1) * 2):
            self._emit_coach_progress({
                'stage': 'watching',
                'trick': expected_trick,
                'dog_name': dog_name,
                'confidence': result.confidence if result else 0.0,
                'hold_duration': result.hold_duration if result else 0.0,
                'elapsed': round(watch_elapsed, 1)
            })

        # Dog against the lens / cut by the frame edge: ask it to back up and
        # give it the time that took. Two dogs and no way to tell them apart:
        # nothing is scored.
        detection_window += self._unscorable_wait(expected_trick, dog_name)
        self._pose_v2_apply(result)      # changes nothing unless the LIVE setting is on (sit / lie down)
        self._come_apply(expected_trick, result)
        self._spin_apply(expected_trick, result)

        if result.completed:
            self.current_session.success = True
            self.current_session.behavior_detected = result.behavior_detected
            self.fsm_state = CoachState.SUCCESS
            watch_elapsed = time.time() - self.current_session.command_time
            logger.info(f"SUCCESS! {dog_name} performed {expected_trick} "
                       f"(behavior={result.behavior_detected}, "
                       f"held={result.hold_duration:.1f}s, conf={result.confidence:.2f}, "
                       f"watch_time={watch_elapsed:.1f}s)")
            self._report_attempt('success', confidence=result.confidence, behavior=result.behavior_detected)
            return

        # Log progress for debugging
        if result.behavior_detected:
            logger.debug(f"Watching {expected_trick}: {result.reason}")

        # Check timeout
        if watch_elapsed >= detection_window:
            self.fsm_state = CoachState.FAILURE
            if result.behavior_detected:
                logger.info(f"Timeout - {result.reason}")
            else:
                logger.info(f"Timeout - no behavior detected for {expected_trick}")
            seen = result.behavior_detected or self.current_session.behavior_detected
            if expected_trick == 'come' and getattr(self, '_come_active', False):
                seen = None              # no approach: timeout or no_dog, never "wrong pose"
            if expected_trick == 'spin' and self._spin_live() and seen == 'spin':
                seen = None              # the old rule's spin: the facing rule decides
            self._report_attempt(self._failure_result(seen),
                                 confidence=result.confidence if seen else None, behavior=seen)

    def _state_success(self):
        """Handle successful trick"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        trick = self.current_session.trick_requested
        dog_name = self.current_session.dog_name
        behavior = self.current_session.behavior_detected

        # Send coach_reward event for success
        try:
            relay = get_relay_client()
            if relay and relay.connected:
                relay.send_event('coach_reward', {
                    'behavior': trick,
                    'dog_name': dog_name,
                    'success': True
                })
        except Exception:
            pass

        # LED celebration
        if self.led:
            self.led.celebration_sequence(3.0)

        # Play celebration audio
        self._play_audio('good.mp3')
        time.sleep(1.5)

        # Dispense treat
        self._dispense_treat()

        # Log success
        self._log_session(success=True)

        self.fsm_state = CoachState.COOLDOWN

    def _state_failure(self):
        """Handle failed trick attempt - give second chance on first failure"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        if (self.current_session.attempt == 1 and self.current_session.trick_requested == 'come'
                and self._come_by_approach() and self._come_judge.close_now()):
            # "come" is judged by the dog approaching: a dog already at the
            # robot cannot pass a second cue, so do not ask it. The session
            # ends as not passed, without the "no" sound.
            dog_name = self.current_session.dog_name or 'dog'
            logger.info(f"[COACH] come retry skipped: {dog_name} is already close")
            self._emit_coach_progress({'stage': 'retry_skipped', 'trick': 'come',
                                       'dog_name': dog_name, 'reason': 'already_close'})
            self._log_session(success=False)
            self.fsm_state = CoachState.COOLDOWN
            return

        if self.current_session.attempt == 1:
            # First failure - give dog another chance
            dog_name = self.current_session.dog_name or 'dog'
            logger.info(f"First attempt failed - giving {dog_name} another chance")
            self.current_session.attempt = 2
            self.current_session.behavior_detected = None
            self.fsm_state = CoachState.RETRY_GREETING
        else:
            # Second failure - final failure, no treat
            self.fsm_state = CoachState.FINAL_FAILURE

    def _state_retry_greeting(self):
        """Re-greet dog for second attempt"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        dog_name = self.current_session.dog_name or 'dog'
        logger.debug(f"Retry greeting: {dog_name}")

        # LED attention pattern
        if self.led:
            self.led.set_pattern('attention', duration=2.0)

        # Say dog's name again - try custom voice first, then default files
        dog_id = self.current_session.dog_id if self.current_session else None
        name_played = False

        if dog_id and self.audio:
            result = self.audio.play_command(dog_name.lower(), dog_id=dog_id)
            if result.get('success'):
                name_played = True
                self.audio.wait_for_completion(timeout=5.0)

        if not name_played:
            # Use 'name' command for dog's name audio (app uploads as name.mp3)
            self._play_audio('name.mp3', wait=True, timeout=5.0)

        time.sleep(0.5)  # Brief pause between name and command

        self.fsm_state = CoachState.RETRY_COMMAND

    def _state_retry_command(self):
        """Give trick command again for second attempt"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        trick = self.current_session.trick_requested
        logger.debug(f"Retry command: {trick}")

        # Say the trick command again - wait for completion
        trick_rules = self.interpreter.get_trick_rules(trick)
        audio_file = trick_rules.get('audio_command', f'{trick}.mp3')
        # Frame Feed v1: cue burst at the moment the cue sound starts (no-op while off)
        try:
            from services.perception.frame_feed import request_burst as _ff_burst
            _ff_burst('cue', cue=trick)
        except Exception:
            pass
        self._pose_v2_begin(trick, trick_rules)
        self._come_begin(trick)
        self._spin_clip_begin(trick)
        self._play_audio(audio_file, wait=True, timeout=5.0)

        # Reset behavior tracking AFTER audio finishes
        self.interpreter.reset_tracking()

        # Set target behavior for sticky detection (same as _state_command)
        target_behavior = trick_rules.get('required_behavior')
        if target_behavior and trick != 'speak':
            self.interpreter.set_target_behavior(target_behavior)

        # Reset bark tracking for speak trick retry
        if trick == 'speak':
            # Wait briefly to let any audio playback residue die down
            time.sleep(0.3)
            self.bark_count = 0
            self.bark_timestamps = []
            self._listening_started_at = time.time()  # Record BEFORE enabling (for stale event filtering)
            self.listening_for_barks = True
            self._start_speak_judge()
            logger.debug(f"Listening for barks (speak trick retry) from {self._listening_started_at:.3f}...")

        self.current_session.command_time = time.time()
        self._pose_v2_watching()
        self.fsm_state = CoachState.RETRY_WATCHING

    def _state_retry_watching(self):
        """Watch for behavior on second attempt (same logic as WATCHING)"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        watch_elapsed = time.time() - self.current_session.command_time
        expected_trick = self.current_session.trick_requested
        dog_name = self.current_session.dog_name or 'unknown'

        # Get trick-specific timeout from config
        trick_rules = self.interpreter.get_trick_rules(expected_trick)
        detection_window = trick_rules.get('detection_window_sec', self.watch_duration)

        # Special handling for speak trick (bark-based)
        if expected_trick == 'speak':
            speak_rules = trick_rules
            min_barks = speak_rules.get('min_barks', self.SPEAK_MIN_BARKS)
            max_barks = speak_rules.get('max_barks', self.SPEAK_MAX_BARKS)
            speak_timeout = speak_rules.get('detection_window_sec', self.SPEAK_TIMEOUT)

            # Check for too many barks (fail immediately)
            if self.bark_count > max_barks:
                self.listening_for_barks = False
                self.fsm_state = CoachState.FINAL_FAILURE
                logger.info(f"Retry speak failed - too many barks ({self.bark_count})")
                self._finish_speak_judge('too_many_barks')
                self._report_attempt('wrong_pose', behavior='too_many_barks')
                return

            # A real bark after the cue (classifier score, not the energy gate)
            spoke, speak_conf = self._speak_verdict(min_barks)
            if spoke:
                self.listening_for_barks = False
                self.current_session.success = True
                self.current_session.behavior_detected = 'bark'
                self.fsm_state = CoachState.SUCCESS
                logger.info(f"Success on retry! Dog spoke (bark score {speak_conf:.2f}, gate events {self.bark_count})")
                self._finish_speak_judge('success')
                self._report_attempt('success', confidence=speak_conf, behavior='bark')
                return

            # Check timeout
            if watch_elapsed >= speak_timeout:
                self.listening_for_barks = False
                self.fsm_state = CoachState.FINAL_FAILURE
                logger.info(f"Retry speak timeout - no bark heard (gate events {self.bark_count})")
                self._finish_speak_judge('timeout')
                self._report_attempt(self._failure_result(None))
                return

            return  # Keep watching for barks

        # Standard pose-based tricks - use BehaviorInterpreter
        result = self.interpreter.check_trick(expected_trick, dog_id=dog_name)

        detection_window += self._unscorable_wait(expected_trick, dog_name)
        self._pose_v2_apply(result)      # changes nothing unless the LIVE setting is on (sit / lie down)
        self._come_apply(expected_trick, result)
        self._spin_apply(expected_trick, result)

        if result.completed:
            self.current_session.success = True
            self.current_session.behavior_detected = result.behavior_detected
            self.fsm_state = CoachState.SUCCESS
            logger.info(f"Success on retry! {dog_name} performed {expected_trick}")
            self._report_attempt('success', confidence=result.confidence, behavior=result.behavior_detected)
            return

        # Check timeout - go to final failure
        if watch_elapsed >= detection_window:
            self.fsm_state = CoachState.FINAL_FAILURE
            logger.info(f"Retry timeout - {expected_trick} not performed")
            seen = result.behavior_detected or self.current_session.behavior_detected
            if expected_trick == 'come' and getattr(self, '_come_active', False):
                seen = None              # no approach: timeout or no_dog, never "wrong pose"
            if expected_trick == 'spin' and self._spin_live() and seen == 'spin':
                seen = None              # the old rule's spin: the facing rule decides
            self._report_attempt(self._failure_result(seen),
                                 confidence=result.confidence if seen else None, behavior=seen)

    def _state_final_failure(self):
        """Handle final failure after retry - no treat"""
        if not self.current_session:
            self.fsm_state = CoachState.WAITING_FOR_DOG
            return

        # Play "no" on final failure
        self._play_audio('no.mp3')
        time.sleep(1.5)

        dog_name = self.current_session.dog_name or 'dog'
        logger.info(f"Final failure - no treat for {dog_name}")

        # Log failure
        self._log_session(success=False)

        self.fsm_state = CoachState.COOLDOWN

    def _state_cooldown(self):
        """Brief pause before returning to waiting"""
        # Stop video recording if active
        if self._session_video_path:
            try:
                result = self.video_recorder.stop_recording()
                logger.info(f"Coaching video saved: {self._session_video_path}")
                # Link the clip to the attempt row written in _log_session
                media_id = result.get('media_id') if isinstance(result, dict) else None
                if media_id and getattr(self, '_last_attempt_id', None):
                    self.wimz.attach_media_to_attempt(self._last_attempt_id, media_id)
                    self._last_attempt_id = None
            except Exception as e:
                logger.warning(f"Error stopping video: {e}")
            self._session_video_path = None

        if self.current_session:
            # Update dog history
            dog_id = self.current_session.dog_id
            history = self._get_or_create_history(dog_id)
            history.last_session_time = time.time()

            # Track trick rotation
            trick = self.current_session.trick_requested
            if trick:
                history.last_tricks.append(trick)
                # Keep only last 3
                if len(history.last_tricks) > 3:
                    history.last_tricks = history.last_tricks[-3:]

            self.current_session = None
            # C3.1: Clear session dog in state
            try:
                from core.state import get_state
                get_state().clear_coach_dog()
            except Exception:
                pass

        # CRITICAL: Clear dogs_in_view to prevent immediate re-detection
        # Without this, the same dog (possibly with different ID) would
        # immediately start a new session since it already has 3+ seconds of presence
        self.dogs_in_view.clear()
        logger.info("Cleared dogs_in_view - dogs must be re-detected")

        # Set post-session grace period timestamp
        self._last_session_end = time.time()

        time.sleep(2.0)
        self.fsm_state = CoachState.WAITING_FOR_DOG
        logger.info("Returning to WAITING_FOR_DOG state")

    def hold(self, reason: str = 'tool') -> None:
        """Pause the autonomous loop (state machine not advanced) for a tool."""
        self._held = True
        self._hold_reason = reason
        logger.info(f"[COACH] held ({reason})")

    def release(self) -> None:
        """Resume after a tool; arm the post-session grace so no autonomous
        session fires the instant the tool hands back."""
        if not self._held:
            return
        self._held = False
        self._hold_reason = None
        self._last_session_end = time.time()
        logger.info("[COACH] released")

    @property
    def held(self) -> bool:
        return self._held

    def _play_audio(self, filename: str, wait: bool = False, timeout: float = 5.0):
        """Play audio file using resolve_voice_file for ALL path resolution."""
        try:
            if not self.audio:
                logger.warning(f"_play_audio({filename}): audio service not available")
                return

            from services.media.voice_lookup import resolve_voice_file

            # Strip extension to get command name
            command = filename.replace('.mp3', '').replace('.wav', '')

            # resolve_voice_file handles the entire fallback chain
            dog_id = self.current_session.dog_id if self.current_session else None
            path = resolve_voice_file(command, dog_id_override=dog_id)

            if path:
                self.audio.play_file(path)
                if wait:
                    self.audio.wait_for_completion(timeout=timeout)
            else:
                logger.warning(f"Audio file not found via resolve_voice_file: {command}")

        except Exception as e:
            logger.error(f"Audio playback error for '{filename}': {e}")

    def _dispense_treat(self):
        """Dispense a treat"""
        self._last_dispense_result = None
        try:
            if self.dispenser:
                dog_id = self.current_session.dog_id if self.current_session else None
                trick = self.current_session.trick_requested if self.current_session else 'unknown'
                behavior = self.current_session.behavior_detected if self.current_session else 'unknown'
                logger.debug(f"Dispensing treat: dog={dog_id}, trick={trick}, behavior={behavior}")
                self._last_dispense_result = self.dispenser.dispense_treat(
                    dog_id=dog_id,
                    dog_name=self.current_session.dog_name if self.current_session else None,
                    reason='coaching_reward',
                    wimz_session_id=getattr(self, 'wimz_session_id', None)
                )
                logger.debug("Treat dispensed successfully")

        except Exception as e:
            logger.error(f"Treat dispense error: {e}")

    def _log_session(self, success: bool):
        """Log coaching session to database"""
        if not self.current_session:
            return

        self.sessions_today += 1
        if success:
            self.successes_today += 1

        # Update dog history
        dog_id = self.current_session.dog_id
        history = self._get_or_create_history(dog_id)
        history.total_sessions += 1
        if success:
            history.successful_sessions += 1

        # Phase 4: legacy coaching_sessions writer retired — the
        # training_attempt row below is the single record of an attempt.

        # Spec training_attempt — THE closed-loop row (spec §6). media_id is
        # attached in _state_cooldown when the clip finishes writing.
        try:
            s = self.current_session
            cue_ts_ms = int((s.command_time or time.time()) * 1000)
            latency_ms = None
            if s.response_ts_ms and s.command_time:
                latency_ms = s.response_ts_ms - cue_ts_ms
            dispense_id = None
            reward_dispensed = 0
            if success and self.dispenser:
                dispense_id = getattr(self.dispenser, 'last_wimz_dispense_id', None)
                reward_dispensed = getattr(self.dispenser, 'last_dispense_confirmed', 0)
                # Beam truth: count confirmed (or sensor_fault-assumed) treats only
                res = getattr(self, '_last_dispense_result', None)
                if getattr(res, 'confirmed', None) is not None:
                    reward_dispensed = 1 if res.confirmed else 0
            wimz_dog = self.wimz.get_or_create_dog(legacy_id=dog_id, name=s.dog_name)
            self._last_attempt_id = self.wimz.log_training_attempt(
                self.wimz_session_id,
                trick_label=s.trick_requested,
                dog_id=wimz_dog,
                cue_ts_ms=cue_ts_ms,
                cue_event_id=s.wimz_cue_event_id,
                cue_type='voice',
                detected_response=s.behavior_detected,
                response_ts_ms=s.response_ts_ms,
                response_event_id=s.wimz_response_event_id,
                latency_ms=latency_ms,
                success=1 if success else 0,
                confidence=s.response_confidence,
                reward_dispensed=reward_dispensed,
                dispense_id=dispense_id,
                model_versions={'pose': self.wimz.model_id_for('dogpose_14')})
        except Exception as e:
            logger.error(f"wimz training_attempt failed: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Get coaching engine status"""
        current = None
        if self.current_session:
            current = {
                'dog_id': self.current_session.dog_id,
                'dog_name': self.current_session.dog_name,
                'trick': self.current_session.trick_requested
            }

        # Calculate remaining global cooldown
        global_cooldown_remaining = 0
        if self._last_session_end > 0:
            elapsed = time.time() - self._last_session_end
            global_cooldown_remaining = max(0, self.global_session_cooldown_sec - elapsed)

        return {
            'running': self.running,
            'fsm_state': self.fsm_state.value,
            'current_session': current,
            'dogs_in_view': list(self.dogs_in_view.keys()),
            'sessions_today': self.sessions_today,
            'successes_today': self.successes_today,
            'success_rate': self.successes_today / self.sessions_today if self.sessions_today > 0 else 0,
            'global_cooldown_remaining': global_cooldown_remaining,
            'forced_dog': self._forced_dog
        }

    def reset_cooldowns(self, dog_id: str = None) -> Dict[str, Any]:
        """Reset cooldowns for testing - either specific dog or all dogs"""
        if dog_id:
            if dog_id in self.dog_history:
                self.dog_history[dog_id].last_session_time = 0.0
                logger.info(f"Cooldown reset for {dog_id}")
                return {'reset': [dog_id]}
            else:
                return {'reset': [], 'error': f'Dog {dog_id} not found'}
        else:
            for history in self.dog_history.values():
                history.last_session_time = 0.0
            reset_dogs = list(self.dog_history.keys())
            logger.info(f"Cooldowns reset for all dogs: {reset_dogs}")
            return {'reset': reset_dogs}

    def reset_session_cooldown(self) -> Dict[str, Any]:
        """FULL RESET - Cancel current session and start fresh.
        Called by Guide button to manually trigger new coaching sessions.

        This is a HARD RESET that:
        - Cancels any in-progress session
        - Clears FSM state back to WAITING_FOR_DOG
        - Resets all tracking (barks, behaviors)
        - Clears cooldowns
        - Fast-tracks visible dogs for immediate eligibility
        """
        # Stop any video recording in progress
        if self._session_video_path:
            try:
                self.video_recorder.stop_recording()
                logger.info(f"Video stopped due to reset: {self._session_video_path}")
            except Exception as e:
                logger.warning(f"Error stopping video on reset: {e}")
            self._session_video_path = None

        # Cancel current session completely
        self.current_session = None

        # Reset FSM to waiting state
        self.fsm_state = CoachState.WAITING_FOR_DOG

        # Reset bark tracking
        self.bark_count = 0
        self.bark_timestamps = []
        self.listening_for_barks = False

        # Reset behavior interpreter tracking
        if self.interpreter:
            self.interpreter.reset_tracking()

        # Clear cooldown
        self._last_session_end = 0.0

        # Fast-track any visible dogs to be immediately eligible
        now = time.time()
        for dog_id, info in self.dogs_in_view.items():
            # Set first_seen to 4 seconds ago so detection_time_sec (3s) is already met
            info['first_seen'] = now - 4.0
            # Update last_seen to NOW so dog isn't immediately cleaned up as stale
            info['last_seen'] = now
            # RESET presence counters to guarantee 100% ratio
            info['frames_seen'] = 10
            info['frames_total'] = 10

        dogs_count = len(self.dogs_in_view)
        logger.info(f"FULL RESET - Session cancelled, {dogs_count} dogs ready for new session")
        return {'reset': True, 'dogs_ready': dogs_count, 'message': 'Full reset - ready for new session'}

    def _emit_coach_progress(self, payload: Dict[str, Any]) -> None:
        """Send a coach_progress event to BOTH the app surfaces.

        Bus first (api/ws broadcasts system events to /ws/local — the ONLY
        path that exists in AP mode), then relay for cloud sessions. Never
        raises into the coaching loop.
        """
        try:
            publish_system_event('coach_progress', payload, 'coaching_engine')
        except Exception:
            pass
        try:
            relay = get_relay_client()
            if relay and relay.connected:
                relay.send_event('coach_progress', payload)
        except Exception:
            pass

    def set_forced_trick(self, trick: str = None, dog_id: str = None,
                         dog_name: str = None, audio_pre_played: bool = False,
                         replace: bool = False) -> Dict[str, Any]:
        """Force a specific trick (None to clear).

        Args:
            trick: trick name (None to clear)
            dog_id: optional dog identifier from caller (app payload)
            dog_name: optional dog display name from caller (used by TTS)
            audio_pre_played: True only when the caller (e.g. Xbox) already played the
                trick mp3 as press feedback. When True, the coach engine will skip its
                own redundant TTS in the next session's COMMAND state. App-initiated
                force_trick MUST pass False so the engine speaks the trick aloud.
            replace: cancel-and-replace — hard-cancel any in-progress session
                (reset_session_cooldown: FSM back to WAITING_FOR_DOG, cooldowns
                cleared, visible dogs fast-tracked) so the forced trick starts
                within a beat instead of waiting for the current trick to finish.
        """
        if trick and trick not in self.TRICKS:
            return {'error': f'Invalid trick: {trick}', 'valid_tricks': self.TRICKS}

        replaced = False
        if replace and trick:
            replaced = self.current_session is not None
            self.reset_session_cooldown()

        self._forced_trick = trick
        if trick:
            self._forced_trick_at = time.time() if audio_pre_played else 0.0
            self._forced_dog_id = dog_id or None
            self._forced_dog_name = dog_name or None
            logger.info(f"Forced trick set: {trick} (dog={dog_name or dog_id or 'unspecified'}, "
                       f"audio_pre_played={audio_pre_played}, replace={replace})")
            if replace:
                msg = (f"Current session cancelled — '{trick}' starts next (dogs fast-tracked)"
                       if replaced else
                       f"No session in progress — '{trick}' starts next (dogs fast-tracked)")
                return {'forced_trick': trick, 'replaced': replaced, 'message': msg}
            return {'forced_trick': trick, 'message': f"Next session will use '{trick}'"}
        else:
            self._forced_trick_at = 0.0
            self._forced_dog_id = None
            self._forced_dog_name = None
            logger.info("Forced trick cleared")
            return {'forced_trick': None, 'message': "Random trick selection restored"}

    def _get_known_dogs(self) -> List[str]:
        """Get list of known dogs from DogProfileManager (includes app-added dogs)"""
        try:
            from core.dog_profile_manager import get_dog_profile_manager
            manager = get_dog_profile_manager()
            profiles = manager.get_all_profiles()
            return [p.name.lower() for p in profiles]
        except Exception as e:
            logger.warning(f"Could not get dogs from profile manager: {e}")
            return []

    def set_forced_dog(self, dog_name: str = None) -> Dict[str, Any]:
        """Force a specific dog identity for demos (None to clear)"""
        known_dogs = self._get_known_dogs()
        if dog_name and dog_name.lower() not in [d.lower() for d in known_dogs]:
            return {'error': f'Invalid dog: {dog_name}', 'valid_dogs': known_dogs}

        self._forced_dog = dog_name.lower() if dog_name else None

        # Apply override to all currently tracked dogs in coaching engine
        if dog_name:
            for dog_id, info in self.dogs_in_view.items():
                info['name'] = dog_name
        else:
            for dog_id, info in self.dogs_in_view.items():
                info['name'] = None

        # Also override the dog tracker's display name (video overlay bounding boxes)
        try:
            from services.perception.detector import get_detector_service
            detector = get_detector_service()
            if detector and detector.ai and detector.ai.dog_tracker:
                detector.ai.dog_tracker.forced_display_name = dog_name
        except Exception as e:
            logger.warning(f"[COACH] Could not set dog tracker override: {e}")

        if dog_name:
            logger.info(f"[COACH] Forced dog set: {dog_name}")
            return {'forced_dog': dog_name, 'message': f"All dogs identified as '{dog_name}'"}
        else:
            logger.info("[COACH] Forced dog cleared — ArUco identification restored")
            return {'forced_dog': None, 'message': "Dog identification restored to automatic"}

    def cycle_dog(self) -> Dict[str, Any]:
        """Cycle forced dog: None -> dog1 -> dog2 -> ... -> None
        Dogs are fetched dynamically from DogProfileManager (includes app-added dogs)"""
        known_dogs = self._get_known_dogs()

        if not known_dogs:
            return {'error': 'No dogs configured', 'forced_dog': None}

        if self._forced_dog is None:
            next_dog = known_dogs[0]
        else:
            try:
                idx = [d.lower() for d in known_dogs].index(self._forced_dog.lower())
                next_idx = idx + 1
                next_dog = known_dogs[next_idx] if next_idx < len(known_dogs) else None
            except ValueError:
                next_dog = known_dogs[0]

        result = self.set_forced_dog(next_dog)

        # Restart session so greeting replays with correct name
        self.reset_session_cooldown()

        # Add list of all available dogs to response
        result['available_dogs'] = known_dogs

        return result

    def cleanup(self):
        """Clean up resources"""
        self.stop()


# Singleton instance
_coaching_instance = None
_coaching_lock = threading.Lock()


def get_coaching_engine() -> CoachingEngine:
    """Get or create coaching engine instance (singleton)"""
    global _coaching_instance
    if _coaching_instance is None:
        with _coaching_lock:
            if _coaching_instance is None:
                _coaching_instance = CoachingEngine()
    return _coaching_instance


def main():
    """Test coaching engine"""
    import signal

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    engine = CoachingEngine()

    def signal_handler(sig, frame):
        print("\nShutting down...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    print("\n=== COACHING ENGINE TEST ===")
    print("Press Ctrl+C to exit\n")

    engine.start()

    while engine.running:
        status = engine.get_status()
        print(f"\rState: {status['fsm_state']} | Sessions: {status['sessions_today']} | Successes: {status['successes_today']}", end='')
        time.sleep(1)


if __name__ == "__main__":
    main()
