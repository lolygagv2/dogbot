"""
Bark detection service for TreatBot
Uses 3-stage bark detection: BarkGate (signal processing) -> Emotion -> Analytics

Updated to use new core/audio/bark_detector.py system which:
- Stage 1: BarkGate - Signal processing detection (works with AGC OFF)
- Stage 2: Emotion classification (spectral analysis, works with AGC OFF)
- Stage 3: Per-dog analytics
"""

import threading
import time
import logging
import numpy as np
from typing import Dict, Optional, Any
from datetime import datetime, timedelta
from scipy.signal import butter, sosfilt

# Core components
from core.bus import get_bus, AudioEvent, RewardEvent, VisionEvent, publish_audio_event, publish_reward_event
from core.state import get_state, SystemMode

# New 3-stage bark detection system
from core.audio.bark_detector import BarkDetector, BarkEvent
from core.audio.bark_gate import BarkGateConfig

# Audio buffer for capturing audio
from audio.bark_buffer_arecord import BarkAudioBufferArecord as BarkAudioBuffer

# AGC control
from services.media.usb_audio import set_agc

logger = logging.getLogger(__name__)


def _check_summary(rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The bark check's record, cut down to what travels with the bark event."""
    if not rec:
        return None
    keys = ('is_bark', 'bark_score_mean', 'bark_score_max', 'top_other_label', 'top_other_score',
            'own_noise', 'mode', 'peak_db', 'clip', 'check_mode')
    return {k: rec.get(k) for k in keys}


class BarkDetectorService:
    """
    Service that continuously monitors for dog barks and classifies emotions

    Uses 3-stage detection:
    - Stage 1: BarkGate (signal processing, no ML) - determines IF it's a bark
    - Stage 2: Emotion classifier (TFLite) - determines WHAT KIND of bark
    - Stage 3: Analytics - per-dog tracking

    Features:
    - Real-time audio capture and buffering
    - Reliable bark detection via energy thresholds (AGC OFF)
    - Bark emotion classification
    - Reward triggering for specific emotions
    - Cooldown management
    - Event publishing
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize bark detector service

        Args:
            config: Bark detection configuration from robot_config.yaml
        """
        self.config = config
        self.bus = get_bus()
        self.state = get_state()

        # Service state
        self.enabled = config.get('enabled', True)
        self.is_running = False

        # Consumer-friendly settings
        self.bark_threshold = config.get('bark_threshold_db', 70)  # Adjustable volume threshold
        self.quiet_reward_time = config.get('quiet_reward_seconds', 30)  # Reward quiet periods
        self.last_bark_time = None
        self.consumer_mode = config.get('consumer_friendly', True)
        self.detection_thread = None

        # Initialize components - using new 3-stage system
        self.bark_detector = None  # BarkDetector (3-stage)
        self.audio_buffer = None

        # Detection parameters
        self.confidence_threshold = config.get('confidence_threshold', 0.70)
        self.reward_emotions = config.get('reward_emotions', ['alert', 'attention'])
        self.check_interval = config.get('check_interval', 0.5)
        self.cooldown_period = config.get('cooldown_period', 5.0)

        # Cooldown tracking
        self.last_reward_time = None
        self.last_detection_time = None

        # Vision-audio fusion: track visible dogs for bark attribution
        self._visible_dogs = {}  # dog_id -> {time, name}
        self._visible_dogs_lock = threading.Lock()
        self._dog_visibility_timeout = 1.0  # 1 second visibility window

        # Last known dog - used for bark attribution when no dog currently visible
        self._last_known_dog_id = None
        self._last_known_dog_name = None
        self._last_known_dog_time = 0

        # Speaker echo suppression: ignore audio while robot speaker is playing
        # This prevents the robot's own voice commands from being detected as barks
        self._speaker_suppress_until = 0.0

        # Statistics
        self.stats = {
            'total_barks': 0,
            'rewarded_barks': 0,
            'emotions_detected': {},
            'session_start': datetime.now()
        }

        logger.info(f"BarkDetectorService initialized (enabled={self.enabled})")

    def _bandpass_filter(self, audio: np.ndarray, sample_rate: int = 44100,
                         low_freq: float = 400, high_freq: float = 2500) -> np.ndarray:
        """
        Filter audio to dog bark frequency range (400-2500Hz).

        This filters out:
        - Low frequency sounds (< 400Hz): HVAC, traffic rumble, footsteps, male voice fundamentals
        - High frequency sounds (> 2500Hz): Electronic noise, speech sibilants, claps

        Dog barks have fundamental frequencies typically 400-1200Hz with harmonics.
        This narrower filter (vs 500-3500Hz) better isolates barks from other sounds.

        Human speech fundamentals (85-255Hz) are below our cutoff, and most speech
        energy is spread across 300-3000Hz, so this filter reduces speech sensitivity.

        Args:
            audio: Audio samples as numpy array
            sample_rate: Sample rate of audio (default 44100Hz)
            low_freq: Low cutoff frequency (default 400Hz)
            high_freq: High cutoff frequency (default 2500Hz)

        Returns:
            Filtered audio samples
        """
        nyquist = sample_rate / 2
        low = low_freq / nyquist
        high = min(high_freq / nyquist, 0.99)  # Can't exceed Nyquist
        sos = butter(4, [low, high], btype='band', output='sos')
        return sosfilt(sos, audio)

    def suppress_detection(self, duration_seconds: float):
        """
        Suppress bark detection for a duration (speaker echo suppression).

        Called when the robot plays audio through its speaker to prevent
        the mic from picking up the speaker output and classifying it as a bark.

        Args:
            duration_seconds: How long to suppress detection
        """
        # Every caller of this is WIM-Z making sound through its speaker, so
        # the sound-alert listener (which runs in idle too) pauses with it.
        try:
            from services.perception.sound_alerts import note_own_sound
            note_own_sound(duration_seconds, 'speaker')
        except Exception:
            pass
        suppress_until = time.time() + duration_seconds
        # Only extend suppression, never shorten it
        if suppress_until > self._speaker_suppress_until:
            self._speaker_suppress_until = suppress_until
            logger.info(f"Bark detection suppressed for {duration_seconds:.1f}s (speaker echo)")

    def is_suppressed(self) -> bool:
        """Check if detection is currently suppressed for speaker echo."""
        return time.time() < self._speaker_suppress_until

    def initialize(self) -> bool:
        """
        Initialize bark detection components

        Returns:
            True if initialization successful
        """
        if not self.enabled:
            logger.info("Bark detection disabled in config")
            return False

        try:
            # Initialize 3-stage bark detector with emotion classification enabled
            # TUNED 2026-04-11: TV speech hits 0.12-0.16, real barks 0.24+
            # Raised base/far to 0.18 to eliminate TV false positives
            gate_config = BarkGateConfig(
                base_threshold=0.18,      # TV speech floor is 0.12-0.16
                thresh_close=0.35,        # Loud bark
                thresh_mid=0.20,          # Medium bark
                thresh_far=0.18,          # Quiet bark — matches base
                min_bark_duration_ms=150, # Barks are typically 100-500ms (raised from 100 to filter clicks)
                max_bark_duration_ms=1500,# Cap duration (barks rarely exceed 1.5s)
                grace_period_ms=150,      # Wait for bark tail
                bark_cooldown_ms=1000     # Slower cooldown to prevent rapid false triggers (was 800)
            )

            self.bark_detector = BarkDetector(
                config=gate_config,
                enable_emotion=True  # Enable Stage 2 emotion classification
            )

            # Initialize audio buffer
            # Note: USB device records at 44100Hz, need 1.0s minimum for arecord
            self.audio_buffer = BarkAudioBuffer(
                sample_rate=44100,  # USB device native rate
                chunk_duration=1.0,  # 1 second chunks (arecord minimum)
                device=self.config.get('device'),  # Optional override; None = auto-detect
                gain=self.config.get('audio_gain', 30.0)  # Amplification for quiet mic
            )

            logger.info("Bark detection components initialized (3-stage system)")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize bark detection: {e}")
            import traceback
            traceback.print_exc()
            self.enabled = False
            return False

    def start(self):
        """Start bark detection service"""
        try:    # history of the robot's own noise, for the bark check's notes
            from core.audio import own_noise
            own_noise.start()
        except Exception as e:
            logger.debug(f"own_noise not started: {e}")
        if not self.enabled:
            logger.warning("Cannot start - bark detection disabled")
            return

        if self.is_running:
            logger.warning("Bark detection already running")
            return

        try:
            # Disable AGC for reliable bark detection (raw energy levels)
            set_agc(False)
            logger.info("AGC disabled for bark detection")

            # Start the 3-stage bark detector
            self.bark_detector.start()

            # Start audio capture
            self.audio_buffer.start()

            # Start detection thread
            self.is_running = True
            self.detection_thread = threading.Thread(
                target=self._detection_loop,
                daemon=True,
                name="BarkDetector"
            )
            self.detection_thread.start()

            # Subscribe to vision events for dog visibility tracking
            self.bus.subscribe(VisionEvent, self._on_vision_event)

            # Publish service started event
            publish_audio_event('service_started', {
                'service': 'bark_detector',
                'timestamp': datetime.now().isoformat()
            })

            logger.info("Bark detection service started (3-stage with AGC OFF)")

        except Exception as e:
            logger.error(f"Failed to start bark detection: {e}")
            self.is_running = False

    def stop(self):
        """Stop bark detection service"""
        if not self.is_running:
            return

        logger.info("Stopping bark detection service...")
        self.is_running = False

        # Stop the 3-stage bark detector
        if self.bark_detector:
            self.bark_detector.stop()

        # Stop audio capture
        if self.audio_buffer:
            self.audio_buffer.stop()

        # Wait for thread to finish
        if self.detection_thread:
            self.detection_thread.join(timeout=2.0)

        # Re-enable AGC when stopping bark detection
        set_agc(True)
        logger.info("AGC re-enabled")

        # Publish service stopped event
        publish_audio_event('service_stopped', {
            'service': 'bark_detector',
            'timestamp': datetime.now().isoformat()
        })

        logger.info("Bark detection service stopped")

    def _on_vision_event(self, event):
        """Track visible dogs from vision events for bark attribution"""
        if event.subtype == 'dog_detected':
            dog_id = event.data.get('dog_id')  # Format: "aruco_315" or "aruco_832"
            dog_name = event.data.get('dog_name')  # "Elsa" or "Bezik"
            if dog_id:
                now = time.time()
                with self._visible_dogs_lock:
                    self._visible_dogs[dog_id] = {
                        'time': now,
                        'name': dog_name
                    }
                # Update last known dog for bark attribution when no dog visible
                self._last_known_dog_id = dog_id
                self._last_known_dog_name = dog_name
                self._last_known_dog_time = now

    def _get_visible_dogs(self):
        """Get dogs visible within the timeout window"""
        now = time.time()
        with self._visible_dogs_lock:
            # Filter to dogs seen recently
            visible = {
                dog_id: info for dog_id, info in self._visible_dogs.items()
                if now - info['time'] < self._dog_visibility_timeout
            }
            return visible

    def _detection_loop(self):
        """Main detection loop running in background thread"""
        logger.info("Bark detection loop started (3-stage system)")
        detection_count = 0

        while self.is_running:
            try:
                # Get audio chunk from buffer
                audio_chunk = self.audio_buffer.get_audio_chunk(timeout=self.check_interval)

                if audio_chunk is not None:
                    detection_count += 1

                    # Speaker echo suppression: skip processing while robot speaker is active
                    if self.is_suppressed():
                        continue

                    # Mode-aware bark detection: only process in active modes
                    current_mode = self.state.get_mode()
                    if current_mode not in [SystemMode.SILENT_GUARDIAN, SystemMode.COACH, SystemMode.MISSION]:
                        # Skip bark detection in IDLE, MANUAL, etc.
                        continue

                    # Filter to dog bark frequency range (400-4000Hz) before energy calculation
                    # This filters out non-bark sounds like HVAC, footsteps, electronic noise
                    filtered_audio = self._bandpass_filter(audio_chunk, sample_rate=44100)

                    # Calculate audio energy (RMS) on filtered audio
                    audio_energy = np.sqrt(np.mean(filtered_audio**2))

                    # Log energy periodically for debugging
                    if detection_count % 30 == 0:
                        logger.debug(f"Audio energy: {audio_energy:.4f}")

                    # Get visible dogs for bark attribution
                    visible_dogs = self._get_visible_dogs()
                    dog_id = None
                    dog_name = None

                    # Attribution: only attribute if exactly 1 dog visible
                    if len(visible_dogs) == 1:
                        dog_id, dog_info = next(iter(visible_dogs.items()))
                        dog_name = dog_info.get('name', 'unknown')

                    # Resample audio for emotion classifier (44100Hz -> 22050Hz)
                    from scipy import signal
                    audio_resampled = signal.resample(
                        audio_chunk,
                        int(len(audio_chunk) * 22050 / 44100)
                    )

                    # Process through 3-stage bark detector
                    # Stage 1: BarkGate determines IF it's a bark (energy thresholds)
                    # Stage 2: If bark, classify emotion
                    # Stage 3: Track per-dog analytics
                    bark_event = self.bark_detector.process_audio(
                        audio_data=audio_resampled,
                        energy=audio_energy,
                        dog_id=dog_id,
                        dog_name=dog_name,
                        # for the bark check's notes only (core/audio/bark_check.py)
                        raw_audio=self.audio_buffer.raw_for(audio_chunk) if hasattr(self.audio_buffer, 'raw_for') else None,
                        raw_rate=44100,
                        context={'mode': current_mode.value, 'gain': getattr(self.audio_buffer, 'gain', None)}
                    )

                    if bark_event:
                        # Bark detected! Build result dict for handler
                        # Use peak energy from bark gate (not current chunk energy,
                        # which has already dropped to ambient by grace period end)
                        peak = bark_event.peak_energy or audio_energy
                        loudness_db = 20 * np.log10(max(peak, 1e-10))

                        result = {
                            'emotion': bark_event.emotion or 'unknown',
                            'confidence': bark_event.emotion_confidence,
                            'distance': bark_event.distance,
                            'peak_energy': bark_event.peak_energy,
                            'duration_ms': bark_event.duration_ms,
                            'all_probabilities': {},  # Not available from BarkEvent
                            'bark_check': bark_event.check,
                        }

                        self._handle_bark_detected(result, loudness_db, bark_event)

                # Brief pause
                time.sleep(0.05)

            except Exception as e:
                logger.error(f"Error in detection loop: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1.0)

        logger.info("Bark detection loop ended")

    def _handle_bark_detected(self, result: Dict, loudness_db: float = None, bark_event: BarkEvent = None):
        """
        Handle detected bark

        Args:
            result: Classification result dict with emotion, confidence, distance, etc.
            loudness_db: Loudness in decibels
            bark_event: Optional BarkEvent from 3-stage detector
        """
        emotion = result.get('emotion', 'unknown')
        confidence = result.get('confidence', 0.0)
        distance = result.get('distance', 'unknown')

        # Frame Feed v1: bark burst (no-op while frame_feed_enabled is false)
        try:
            from services.perception.frame_feed import request_burst as _ff_burst
            _ff_burst('bark')
        except Exception:
            pass

        # Update statistics
        self.stats['total_barks'] += 1
        self.stats['emotions_detected'][emotion] = \
            self.stats['emotions_detected'].get(emotion, 0) + 1

        # Get dog info from bark_event if available, otherwise from visible dogs
        if bark_event and bark_event.dog_id:
            dog_id = bark_event.dog_id
            dog_name = bark_event.dog_name
        else:
            # Get currently visible dogs for bark attribution
            visible_dogs = self._get_visible_dogs()

            # Attribution logic:
            # - If exactly 1 dog visible, use that dog
            # - If no dogs visible but we have a recent last known dog, use that
            # - If multiple dogs visible (ambiguous), set to None
            if len(visible_dogs) == 1:
                dog_id, dog_info = next(iter(visible_dogs.items()))
                dog_name = dog_info.get('name', 'unknown')
            elif len(visible_dogs) == 0:
                # Fall back to last known dog (within 30 seconds)
                # Dog may have moved out of frame temporarily
                if self._last_known_dog_id and (time.time() - self._last_known_dog_time) < 30:
                    dog_id = self._last_known_dog_id
                    dog_name = self._last_known_dog_name
                    logger.debug(f"Bark attributed to last known dog: {dog_name} ({dog_id})")
                else:
                    dog_id = None
                    dog_name = None
            else:
                # Multiple dogs visible - can't determine which barked
                dog_id = None
                dog_name = None

        # Final fallback: app's currently-selected dog (from select_dog).
        # Catches the common case where dogs bark out of camera frame —
        # vision-based attribution above always wins when ArUco is visible.
        if dog_id is None:
            try:
                from core.state import get_state
                state = get_state()
                fallback_id = state.get_active_dog_id(aruco_ttl=5.0)
                if fallback_id:
                    dog_id = fallback_id
                    if state.current_dog_id == fallback_id and state.current_dog_name:
                        dog_name = state.current_dog_name
                    else:
                        from core.store import get_store
                        dogs = get_store().get_dog_stats(fallback_id)
                        dog_name = dogs[0]['name'] if dogs else None
                    logger.debug(f"Bark attributed via select_dog fallback: {dog_name} ({dog_id})")
            except Exception as e:
                logger.debug(f"Selected-dog fallback failed: {e}")

        visible_dogs = self._get_visible_dogs()
        visible_ids = list(visible_dogs.keys())

        # Refactor Phase 3: the legacy `barks` table (24h-pruned, UTC/local
        # skew) is retired — wimz.db `event` rows are the single bark record.
        # In SILENT_GUARDIAN mode SG writes the row itself with FSM context
        # (gate/escalation/sg_state); every other mode logs here, into the
        # ambient session, so barks outside SG stop vanishing.
        try:
            from core.state import get_state, SystemMode
            if get_state().get_mode() != SystemMode.SILENT_GUARDIAN:
                from modes.silent_guardian import get_silent_guardian_mode  # lazy: SG imports this module
                bark_type, bark_label = get_silent_guardian_mode() \
                    .classify_bark_type(emotion, confidence)
                from core.data import get_wimz_store
                wimz = get_wimz_store()
                wimz_dog = None
                if (dog_id and dog_id != 'unknown') or dog_name:
                    wimz_dog = wimz.get_or_create_dog(
                        legacy_id=dog_id if dog_id and dog_id != 'unknown' else None,
                        name=dog_name)
                wimz.log_event(
                    None, 'bark', {
                        'db': loudness_db,
                        'duration_ms': result.get('duration_ms', 0),
                        'class': 'bark',
                        'emotion': emotion,
                        'gate': 'detector',
                        'bark_type': bark_type,
                        'bark_label': bark_label,
                    },
                    dog_id=wimz_dog,
                    confidence=confidence,
                    model_id=wimz.model_id_for('dog_bark_classifier'))
        except Exception as e:
            logger.warning(f"Failed to store bark: {e}")

        # Track bark frequency for mission triggers
        try:
            from core.bark_frequency_tracker import get_bark_frequency_tracker
            tracker = get_bark_frequency_tracker()
            freq_result = tracker.record_bark(dog_id or 'unknown')
            if freq_result['threshold_exceeded']:
                logger.info(f"Bark threshold exceeded for {dog_id or 'unknown'}: "
                           f"{freq_result['bark_count']}/{freq_result['threshold']} in {freq_result['window_seconds']}s")
        except Exception as e:
            logger.warning(f"Failed to track bark frequency: {e}")

        # Log detection with dog attribution
        if dog_name:
            logger.info(f"Bark detected: {dog_name} barked - {distance} {emotion} "
                       f"(conf: {confidence:.2f}, loudness: {loudness_db:.1f}dB)")
        else:
            logger.info(f"Bark detected: {distance} {emotion} "
                       f"(conf: {confidence:.2f}, loudness: {loudness_db:.1f}dB)")

        # Bark-type stamp (app contract 2026-09-01): the SG reporting group
        # (distress/demand/alarm/aggressive/play/unclassified) rides on every
        # live bark event so the app can label bark rows in live + history
        # feeds. Lazy import — silent_guardian imports this module at top.
        try:
            from modes.silent_guardian import get_silent_guardian_mode
            bark_type, bark_label = get_silent_guardian_mode() \
                .classify_bark_type(emotion, confidence)
        except Exception as e:
            logger.debug(f"Bark-type stamp unavailable: {e}")
            bark_type, bark_label = 'unclassified', 'unclassified'

        # Publish bark detected event with dog attribution and distance
        publish_audio_event('bark_detected', {
            'emotion': emotion,
            'confidence': confidence,
            'bark_type': bark_type,
            'bark_label': bark_label,
            'distance': distance,  # 'close', 'mid', 'far' from BarkGate
            'loudness_db': loudness_db,
            'peak_energy': result.get('peak_energy', 0.0),
            'duration_ms': result.get('duration_ms', 0),
            'all_probabilities': result.get('all_probabilities', {}),
            'timestamp': datetime.now().isoformat(),
            'visible_dogs': visible_ids,
            'dog_id': dog_id,
            'dog_name': dog_name,
            # Real-bark check record (practice: for notes and bark_episode only)
            'bark_check': _check_summary(result.get('bark_check')),
        })

        # Check if this emotion triggers a reward
        if emotion in self.reward_emotions:
            self._check_and_trigger_reward(emotion, confidence)

        self.last_detection_time = datetime.now()

    def _check_and_trigger_reward(self, emotion: str, confidence: float):
        """
        Check cooldown and trigger reward if appropriate

        Args:
            emotion: Detected emotion
            confidence: Detection confidence
        """
        current_time = datetime.now()

        # Check cooldown
        if self.last_reward_time:
            time_since_reward = (current_time - self.last_reward_time).total_seconds()
            if time_since_reward < self.cooldown_period:
                remaining = self.cooldown_period - time_since_reward
                logger.debug(f"Cooldown active: {remaining:.1f}s remaining")
                return

        # DISABLED 2026-07-25 (Morgan's ruling): there is NO standalone bark
        # reward in the product — bark-earned rewards exist only as coach
        # mode's explicit 'speak' trick, scored in-sequence by the coaching
        # engine. This legacy path fired celebration LEDs and published
        # reward/'trigger' events from any qualifying bark in ANY mode
        # (observed live: coach said "no" for sit, this path celebrated the
        # dog 2s later; phantom reward events also reached the relay's
        # activity history). No dispenser subscribes to it, so no treats ever
        # dropped from it — but the feedback signal was wrong. The code below
        # is intentionally unreachable; delete it if it's still dead in 2027.
        logger.debug(f"Standalone bark reward suppressed ({emotion} bark)")
        return

        # Trigger reward
        logger.info(f"Triggering reward for {emotion} bark")

        # Update statistics
        self.stats['rewarded_barks'] += 1
        self.last_reward_time = current_time

        # Publish reward event
        publish_reward_event('trigger', {
            'source': 'bark_detection',
            'reason': f'{emotion}_bark',
            'confidence': confidence,
            'timestamp': current_time.isoformat()
        })

        # Also publish specific bark reward event
        publish_audio_event('bark_rewarded', {
            'emotion': emotion,
            'confidence': confidence,
            'timestamp': current_time.isoformat()
        })

    def get_status(self) -> Dict:
        """
        Get service status and statistics

        Returns:
            Dictionary with service status
        """
        status = {
            'enabled': self.enabled,
            'running': self.is_running,
            'confidence_threshold': self.confidence_threshold,
            'reward_emotions': self.reward_emotions,
            'cooldown_period': self.cooldown_period,
            'statistics': self.stats.copy()
        }

        if self.last_detection_time:
            status['last_detection'] = self.last_detection_time.isoformat()

        if self.last_reward_time:
            status['last_reward'] = self.last_reward_time.isoformat()
            time_since = (datetime.now() - self.last_reward_time).total_seconds()
            status['cooldown_remaining'] = max(0, self.cooldown_period - time_since)

        return status

    def set_enabled(self, enabled: bool):
        """
        Enable or disable bark detection

        Args:
            enabled: True to enable, False to disable
        """
        if enabled and not self.enabled:
            self.enabled = True
            if self.initialize():
                self.start()
        elif not enabled and self.enabled:
            self.enabled = False
            self.stop()

    def set_confidence_threshold(self, threshold: float):
        """
        Update confidence threshold

        Args:
            threshold: New confidence threshold (0.0 to 1.0)
        """
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        logger.info(f"Confidence threshold set to {self.confidence_threshold}")

    def set_reward_emotions(self, emotions: list):
        """
        Update list of emotions that trigger rewards

        Args:
            emotions: List of emotion names
        """
        self.reward_emotions = emotions
        logger.info(f"Reward emotions updated: {emotions}")

    def reset_statistics(self):
        """Reset detection statistics"""
        self.stats = {
            'total_barks': 0,
            'rewarded_barks': 0,
            'emotions_detected': {},
            'session_start': datetime.now()
        }
        logger.info("Statistics reset")


# Singleton instance
_bark_detector_instance = None


def get_bark_detector_service(config: Optional[Dict] = None) -> BarkDetectorService:
    """
    Get or create bark detector service instance

    Args:
        config: Optional configuration override

    Returns:
        BarkDetectorService singleton instance
    """
    global _bark_detector_instance

    if _bark_detector_instance is None:
        # Load config if not provided
        if config is None:
            import yaml
            with open('/home/morgan/dogbot/config/robot_config.yaml', 'r') as f:
                full_config = yaml.safe_load(f)
                config = full_config.get('bark_detection', {})

        _bark_detector_instance = BarkDetectorService(config)
        _bark_detector_instance.initialize()

    return _bark_detector_instance


def peek_bark_detector_service() -> Optional[BarkDetectorService]:
    # Returns the singleton only if it already exists. Used by usb_audio to
    # suppress bark detection during speaker playback without forcing the
    # bark detector to initialize early just because audio played.
    return _bark_detector_instance