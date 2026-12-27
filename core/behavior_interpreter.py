#!/usr/bin/env python3
"""
Behavior Interpreter - Layer 1
==============================
Simple wrapper that checks if behavior detections meet trick requirements.

This is the SINGLE location for:
- Trick rule definitions (from YAML config)
- Confidence thresholds per behavior
- Hold duration tracking

Other modules (coaching_engine, mission_engine) call this - they don't
implement their own detection logic.
"""

import time
import logging
import threading
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TrickCheckResult:
    """Result of checking if a trick was completed"""
    completed: bool
    behavior_detected: Optional[str] = None
    hold_duration: float = 0.0
    confidence: float = 0.0
    reason: str = ""
    # Why the dog cannot be scored right now, or None: 'cut' (box cut by the
    # frame edge), 'too_large' (dog against the lens), 'two_dogs' (two dogs in
    # view and no way to tell which one is the session dog).
    blocked: Optional[str] = None


# Scoring gates (coaching session 2026-12-27: sit scored on a standing dog
# against the lens, laydown scored with two dogs in view).
FRAME_EDGE_MARGIN_FRAC = 0.02     # box this close to a frame edge is cut by it
MAX_BOX_AREA_FRAC = 0.60          # box covering more of the frame is too large to judge
BLOCK_RESET_FRAMES = 2            # this many unjudgeable frames in a row drop the hold
# "come" ends with the dog right at the robot: a box cut by the frame edge or
# filling the frame is what success looks like, so the framing rule is off.
FRAMING_EXEMPT_TRICKS = ('come',)
BLOCK_RECENT_S = 1.0              # check_trick reports "blocked" this long after the last such frame
MIN_CONFIRM_FRAMES = 3            # behavior events of the pose needed before success (spin exempt)


def framing_problem(bbox, frame_w, frame_h) -> Optional[str]:
    """'cut' / 'too_large' when the pose of this box cannot be judged, else None."""
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        w, h = float(frame_w), float(frame_h)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    if ((x2 - x1) * (y2 - y1)) / (w * h) > MAX_BOX_AREA_FRAC:
        return 'too_large'
    m = FRAME_EDGE_MARGIN_FRAC
    if x1 <= m * w or y1 <= m * h or x2 >= (1 - m) * w or y2 >= (1 - m) * h:
        return 'cut'
    return None


class BehaviorInterpreter:
    """
    Simple behavior interpreter - checks if detections meet trick requirements.

    Tracks recent detections to calculate hold duration.
    All config comes from trick_rules.yaml (Layer 2).
    """

    BEHAVIORS = ['stand', 'sit', 'lie', 'spin']  # cross removed - unreliable
    # Transient behaviors must accumulate multiple consecutive classifier frames
    # before being committed. Static poses (sit/lie/stand) are accepted on first
    # detection, but a single 'spin' misfire (e.g. dog running forward into a
    # wall) would otherwise instantly engage the 2-second spin latch and
    # short-circuit a false reward.
    TRANSIENT_BEHAVIORS = {'spin'}

    def __init__(self, config_path: str = None):
        """Initialize behavior interpreter"""
        self._lock = threading.Lock()

        # Simple state: last detection per source
        self._last_behavior: Optional[str] = None
        self._last_confidence: float = 0.0
        self._behavior_start_time: float = 0.0
        self._last_update_time: float = 0.0
        self._last_dog_name: Optional[str] = None  # who the current behavior belongs to
        self._reset_timestamp: float = 0.0  # Track when reset was called (for stale event filtering)

        # Behavior debouncing: require consecutive different-behavior detections
        # before switching. Prevents single-frame flickers from resetting hold timer.
        # Reduced from 3 to 2 — at 4-10 FPS with 0.5s cooldown, 3 frames took too
        # long and prevented trick confirmation when aspect ratio flickered.
        self._pending_behavior: Optional[str] = None
        self._pending_confidence: float = 0.0
        self._pending_count: int = 0
        self._debounce_threshold: int = 2  # Need 2 consecutive frames to switch (was 3)

        # Scoring gates
        self._confirm_count: int = 0            # behavior events of the current pose
        self._block_reason: Optional[str] = None
        self._block_time: float = 0.0
        self._block_streak: int = 0
        self._watch_trick: Optional[str] = None   # the trick check_trick() was last asked about
        self.min_confirm_frames: int = MIN_CONFIRM_FRAMES

        # Target behavior: when set, the interpreter becomes "sticky" on the target.
        # Once the target behavior is detected, it requires a much higher debounce
        # threshold to switch away. This prevents classifier flicker (e.g., lie↔sit
        # at boundary aspect ratios) from resetting the hold timer.
        self._target_behavior: Optional[str] = None
        self._target_debounce_threshold: int = 5  # Higher threshold to switch AWAY from target

        # Default confidence thresholds (MUST be defined before _load_trick_rules)
        self.confidence_thresholds = {
            'stand': 0.60,
            'sit': 0.65,
            'lie': 0.70,    # Improved with better aspect ratio detection
            'spin': 0.70,
            # 'cross' removed - unreliable detection
        }

        # Load config (may override confidence_thresholds above)
        self.config_path = config_path or '/home/morgan/dogbot/configs/trick_rules.yaml'
        self.trick_rules = self._load_trick_rules()

        # Subscribe to behavior events
        self._setup_event_subscription()

        logger.info(f"BehaviorInterpreter initialized with {len(self.trick_rules)} tricks")

    def _load_trick_rules(self) -> Dict[str, Any]:
        """Load trick rules from YAML config"""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    config = yaml.safe_load(f)
                    logger.info(f"Loaded trick rules from {self.config_path}")

                    # Store config sections for other modules
                    self.coaching_config = config.get('coaching', {})
                    self.audio_config = config.get('audio', {})
                    self.detection_config = config.get('detection', {})
                    self.rewards_config = config.get('rewards', {})

                    # Apply confidence overrides from config
                    if self.detection_config:
                        overrides = self.detection_config.get('confidence_overrides', {})
                        for behavior, threshold in overrides.items():
                            self.confidence_thresholds[behavior] = threshold

                    return config.get('tricks', {})
        except Exception as e:
            logger.warning(f"Failed to load trick rules: {e}, using defaults")

        # Defaults
        self.coaching_config = {}
        self.audio_config = {}
        self.detection_config = {}
        self.rewards_config = {}

        return {
            'sit': {'required_behavior': 'sit', 'hold_duration_sec': 1.0, 'detection_window_sec': 10, 'alternative_behaviors': [], 'confidence_threshold': 0.65, 'audio_command': 'sit.mp3'},
            'laydown': {'required_behavior': 'lie', 'hold_duration_sec': 1.0, 'detection_window_sec': 10, 'alternative_behaviors': [], 'confidence_threshold': 0.70, 'audio_command': 'laydown.mp3'},
            'come': {'required_behavior': 'stand', 'hold_duration_sec': 1.5, 'detection_window_sec': 10, 'alternative_behaviors': ['sit'], 'confidence_threshold': 0.60, 'audio_command': 'come.mp3'},
            'spin': {'required_behavior': 'spin', 'hold_duration_sec': 0.3, 'detection_window_sec': 15, 'alternative_behaviors': [], 'confidence_threshold': 0.70, 'audio_command': 'spin.mp3'},
            'speak': {'required_behavior': 'bark', 'hold_duration_sec': 0, 'detection_window_sec': 10, 'alternative_behaviors': [], 'confidence_threshold': 0.60, 'audio_command': 'speak.mp3', 'min_barks': 1, 'max_barks': 3},
        }

    def _setup_event_subscription(self):
        """Subscribe to behavior events from AI controller"""
        try:
            from core.bus import get_bus
            bus = get_bus()
            bus.subscribe('vision', self._on_vision_event)
        except Exception as e:
            logger.warning(f"Failed to subscribe to events: {e}")

    def _on_vision_event(self, event):
        """Handle vision events - track behavior detections"""
        if event.subtype == 'behavior_detected':
            behavior = event.data.get('behavior')
            confidence = event.data.get('confidence', 0.0)

            if behavior:
                # Pass event timestamp to filter out stale threaded callbacks
                d = event.data
                self._update_detection(behavior, confidence, event.timestamp,
                                       dog_name=d.get('dog_name'), bbox=d.get('bbox'),
                                       frame_size=(d.get('frame_w'), d.get('frame_h')),
                                       dogs_in_frame=d.get('dogs_in_frame') or 1,
                                       method=d.get('method'))

    def _update_detection(self, behavior: str, confidence: float, event_timestamp: float = None,
                          dog_name: Optional[str] = None, bbox=None, frame_size=(None, None),
                          dogs_in_frame: int = 1, method: Optional[str] = None):
        """Update current detection state

        Args:
            behavior: Detected behavior name
            confidence: Detection confidence
            event_timestamp: When the event was published (for stale event filtering)
        """
        with self._lock:
            now = time.time()

            # CRITICAL: Reject stale events from before the last reset
            # This prevents race conditions where threaded callbacks from old events
            # execute after reset_tracking() was called
            if event_timestamp is not None and event_timestamp < self._reset_timestamp:
                logger.debug(f"Ignoring stale event: {behavior} @ {event_timestamp:.3f} < reset @ {self._reset_timestamp:.3f}")
                return  # Ignore stale event - it was published before reset

            # Scoring gates: a frame whose pose cannot be judged, or that may
            # belong to another dog, never counts. Two in a row drop the hold.
            # A full turn was judged over several seconds of movement; the box
            # being cut on one frame of it says nothing, so only the two-dog
            # rule applies to it.
            full_turn = behavior == 'spin' and method == 'turn'
            # The pose model's single-frame "spin" class is unreliable (0.77-
            # 0.98 on dogs sitting or standing still, 2026-12-27): it never
            # scores. Only a spin confirmed by movement does.
            if behavior == 'spin' and not full_turn:
                return
            block = None
            if int(dogs_in_frame or 1) >= 2 and not dog_name:
                block = 'two_dogs'
            elif bbox is not None and not full_turn and self._watch_trick not in FRAMING_EXEMPT_TRICKS:
                block = framing_problem(bbox, frame_size[0], frame_size[1])
            if block:
                self._block_reason = block
                self._block_time = now
                self._block_streak += 1
                if self._block_streak >= BLOCK_RESET_FRAMES and self._last_behavior is not None:
                    logger.debug(f"Hold dropped: {self._block_streak} unjudgeable frames ({block})")
                    self._last_behavior = None
                    self._behavior_start_time = 0.0
                    self._last_confidence = 0.0
                    self._confirm_count = 0
                    self._pending_behavior = None
                    self._pending_count = 0
                return
            self._block_streak = 0

            threshold = self.confidence_thresholds.get(behavior, 0.7)

            if confidence >= threshold:
                if dog_name:
                    self._last_dog_name = str(dog_name).lower()
                # SPIN LATCH: Once spin is detected, don't let sit/stand/lie overwrite it
                # for a short window (spin is instant, dog often lands in sit afterward).
                # 2.0 -> 1.0 s (2026-10-03): a false spin cost two seconds of sit.
                if self._last_behavior == 'spin':
                    spin_age = now - self._behavior_start_time
                    if spin_age < 1.0 and behavior in ['sit', 'stand', 'lie']:
                        # Keep the spin, ignore the follow-up pose
                        logger.debug(f"Spin latch: ignoring {behavior} after spin ({spin_age:.1f}s ago)")
                        return

                if behavior != self._last_behavior:
                    if full_turn or (self._last_behavior is None and behavior not in self.TRANSIENT_BEHAVIORS):
                        # First detection after reset — accept immediately.
                        # A full turn is accepted at once too: it is already a
                        # judgement over time, and with spin's 3 s cooldown two
                        # consecutive spin events can never arrive (which is
                        # why a debounced spin was never recognised).
                        self._last_behavior = behavior
                        self._behavior_start_time = now
                        self._last_confidence = confidence
                        self._confirm_count = 1
                        self._pending_behavior = None
                        self._pending_count = 0
                        logger.debug(f"Behavior: None -> {behavior} (conf={confidence:.2f}) @ {now:.3f}")
                    else:
                        # DEBOUNCE: Require multiple consecutive different-behavior
                        # detections before switching. Prevents single-frame flickers
                        # (e.g., one "stand" during sustained "lie") from resetting
                        # the hold timer.
                        if behavior == self._pending_behavior:
                            self._pending_count += 1
                            self._pending_confidence = max(self._pending_confidence, confidence)
                        else:
                            self._pending_behavior = behavior
                            self._pending_confidence = confidence
                            self._pending_count = 1

                        # Use higher debounce threshold when switching AWAY from target
                        # This makes the interpreter "sticky" on the target behavior,
                        # preventing classifier flicker from resetting hold timer
                        effective_threshold = self._debounce_threshold
                        if (self._target_behavior and
                                self._last_behavior == self._target_behavior and
                                behavior != self._target_behavior):
                            effective_threshold = self._target_debounce_threshold

                        if self._pending_count >= effective_threshold:
                            # Confirmed behavior change
                            prev = self._last_behavior
                            self._last_behavior = behavior
                            self._behavior_start_time = now
                            self._last_confidence = self._pending_confidence
                            self._confirm_count = 1
                            self._pending_behavior = None
                            self._pending_count = 0
                            logger.debug(f"Behavior: {prev} -> {behavior} (conf={confidence:.2f}) @ {now:.3f}")
                        else:
                            # Not enough consecutive frames yet — keep current behavior
                            # but still update the timestamp so detection isn't stale
                            self._last_update_time = now
                            return
                else:
                    # Same behavior - update confidence (keep max) and clear pending
                    self._last_confidence = max(self._last_confidence, confidence)
                    self._confirm_count += 1
                    self._pending_behavior = None
                    self._pending_count = 0

                self._last_update_time = now

    def set_target_behavior(self, behavior: Optional[str]):
        """Set the target behavior for sticky detection.

        When set, the interpreter requires a much higher debounce threshold
        to switch AWAY from the target behavior. This prevents classifier
        flicker (e.g., lie↔sit at boundary aspect ratios) from resetting
        the hold timer during coaching/mission watching.

        Args:
            behavior: Target behavior name (e.g., 'lie', 'sit', 'stand') or None to clear
        """
        with self._lock:
            old = self._target_behavior
            self._target_behavior = behavior
            if behavior:
                logger.info(f"Target behavior set: {behavior} (sticky debounce={self._target_debounce_threshold})")
            elif old:
                logger.info(f"Target behavior cleared (was: {old})")

    def reset_tracking(self):
        """
        Reset behavior tracking state.

        Call this when starting a new coaching session to prevent false
        positives from accumulated hold time before the session started.
        Also records timestamp to filter out stale threaded events.
        Clears target behavior.
        """
        with self._lock:
            old_behavior = self._last_behavior
            old_hold = time.time() - self._behavior_start_time if self._behavior_start_time > 0 else 0
            self._last_behavior = None
            self._last_dog_name = None
            self._behavior_start_time = 0.0
            self._last_confidence = 0.0
            self._last_update_time = 0.0
            self._pending_behavior = None
            self._pending_count = 0
            self._pending_confidence = 0.0
            self._confirm_count = 0
            self._block_reason = None
            self._block_time = 0.0
            self._block_streak = 0
            self._target_behavior = None
            self._reset_timestamp = time.time()  # Events before this are stale
        # A turn that began before the cue must not count toward a spin
        # (peek only: never build the detector from here)
        try:
            import sys
            det = getattr(sys.modules.get('services.perception.detector'), '_detector_instance', None)
            tracker = getattr(getattr(det, 'ai', None), 'turn_tracker', None)
            if tracker is not None:
                tracker.reset()
        except Exception:
            pass
        with self._lock:
            logger.debug(f"Reset tracking (was: {old_behavior}, held: {old_hold:.1f}s) @ {self._reset_timestamp:.3f}")

    def check_trick(self, trick_name: str, dog_id: str = None) -> TrickCheckResult:
        """
        Check if current detection meets trick requirements.

        Args:
            trick_name: Name of trick ('sit', 'laydown', 'come', etc.)
            dog_id: Dog name the session is coaching. When both the session
                    and the detection carry a name and they differ, the
                    behavior is another dog's and does not count.

        Returns:
            TrickCheckResult with completion status
        """
        rules = self.trick_rules.get(trick_name, {})
        if not rules:
            return TrickCheckResult(completed=False, reason=f"Unknown trick: {trick_name}")

        required = rules.get('required_behavior', trick_name)
        alternatives = rules.get('alternative_behaviors', [])
        hold_required = rules.get('hold_duration_sec', 1.0)
        conf_threshold = rules.get('confidence_threshold', 0.65)
        self._watch_trick = trick_name

        with self._lock:
            # The dog cannot be scored right now (cut box, too close, two dogs)
            blocked = None
            if self._block_reason and time.time() - self._block_time <= BLOCK_RECENT_S:
                blocked = self._block_reason
                if not self._last_behavior:
                    return TrickCheckResult(completed=False, blocked=blocked,
                                            reason=f"Cannot judge the pose: {blocked}")

            # Check if detection is stale (>2 sec old)
            if time.time() - self._last_update_time > 2.0:
                return TrickCheckResult(completed=False, reason="No recent detection")

            if not self._last_behavior:
                return TrickCheckResult(completed=False, reason="No behavior detected")

            # Identity gate (only when both sides know who they're talking about)
            if dog_id and self._last_dog_name and str(dog_id).lower() != self._last_dog_name:
                return TrickCheckResult(
                    completed=False,
                    behavior_detected=self._last_behavior,
                    confidence=self._last_confidence,
                    reason=f"Behavior belongs to {self._last_dog_name}, coaching {dog_id}"
                )

            # Check behavior matches
            valid = [required] + alternatives
            if self._last_behavior.lower() not in [b.lower() for b in valid]:
                return TrickCheckResult(
                    completed=False,
                    behavior_detected=self._last_behavior,
                    confidence=self._last_confidence,
                    reason=f"Wrong behavior: {self._last_behavior}"
                )

            # Check confidence
            if self._last_confidence < conf_threshold:
                return TrickCheckResult(
                    completed=False,
                    behavior_detected=self._last_behavior,
                    confidence=self._last_confidence,
                    reason=f"Low confidence: {self._last_confidence:.2f}"
                )

            # Check hold duration
            hold_duration = time.time() - self._behavior_start_time
            if hold_duration < hold_required:
                return TrickCheckResult(
                    completed=False,
                    behavior_detected=self._last_behavior,
                    confidence=self._last_confidence,
                    hold_duration=hold_duration,
                    reason=f"Hold: {hold_duration:.1f}s / {hold_required}s"
                )

            # Several frames must agree (spin is a movement, judged elsewhere)
            if self._last_behavior != 'spin' and self._confirm_count < self.min_confirm_frames:
                return TrickCheckResult(
                    completed=False,
                    behavior_detected=self._last_behavior,
                    confidence=self._last_confidence,
                    hold_duration=hold_duration,
                    reason=f"Frames: {self._confirm_count} / {self.min_confirm_frames}"
                )

            # Success!
            logger.debug(f"Trick completed: {trick_name} -> {self._last_behavior} "
                        f"(hold={hold_duration:.2f}s >= {hold_required}s, conf={self._last_confidence:.2f})")
            return TrickCheckResult(
                completed=True,
                behavior_detected=self._last_behavior,
                confidence=self._last_confidence,
                hold_duration=hold_duration,
                reason="Trick completed"
            )

    def blocked_reason(self) -> Optional[str]:
        """'cut' / 'too_large' / 'two_dogs' while the dog in view cannot be
        scored (seen within the last second), else None."""
        with self._lock:
            if self._block_reason and time.time() - self._block_time <= BLOCK_RECENT_S:
                return self._block_reason
            return None

    def get_trick_rules(self, trick_name: str) -> Dict[str, Any]:
        """Get rules for a specific trick"""
        return self.trick_rules.get(trick_name, {})

    def get_all_tricks(self) -> List[str]:
        """Get list of all defined tricks"""
        return list(self.trick_rules.keys())

    def get_confidence_thresholds(self) -> Dict[str, float]:
        """Get all current confidence thresholds"""
        return dict(self.confidence_thresholds)

    def get_confidence_threshold(self, behavior: str) -> float:
        """Get confidence threshold for a specific behavior"""
        return self.confidence_thresholds.get(behavior, 0.7)

    def set_confidence_threshold(self, behavior: str, value: float):
        """Set confidence threshold for a behavior at runtime"""
        if behavior not in self.confidence_thresholds:
            raise ValueError(f"Unknown behavior: {behavior}. Valid: {list(self.confidence_thresholds.keys())}")
        self.confidence_thresholds[behavior] = value

    def get_status(self) -> Dict[str, Any]:
        """Get current interpreter status (for logging/debug)"""
        with self._lock:
            hold = time.time() - self._behavior_start_time if self._last_behavior else 0
            return {
                'current_behavior': self._last_behavior,
                'confidence': self._last_confidence,
                'hold_duration': hold,
                'last_update': self._last_update_time,
                'target_behavior': self._target_behavior,
                'tricks_defined': list(self.trick_rules.keys()),
                'thresholds': self.confidence_thresholds,
            }


# Singleton
_interpreter_instance = None
_interpreter_lock = threading.Lock()


def get_behavior_interpreter() -> BehaviorInterpreter:
    """Get the global behavior interpreter instance"""
    global _interpreter_instance
    if _interpreter_instance is None:
        with _interpreter_lock:
            if _interpreter_instance is None:
                _interpreter_instance = BehaviorInterpreter()
    return _interpreter_instance
