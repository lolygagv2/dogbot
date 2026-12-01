#!/usr/bin/env python3
"""
Dog Tracking System with ArUco Persistence Rules
Handles identification and tracking of multiple dogs using ArUco markers
with smart persistence and fallback rules.

Identification Priority:
1. ARUCO marker (100% certain)
2. Persistence from a recent marker read (same box / very close)
3. No match (show "Unknown Dog")

Coat colour never names a dog: dogs in one home can look alike (Elsa and
Bezik are both white), and a colour guess was once shipped as a marker read.
"""

import logging
import time
from typing import Dict, List, Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Import profile manager for color-based identification
try:
    from core.dog_profile_manager import (
        get_dog_profile_manager,
        IdentificationMethod,
        IdentificationResult
    )
    HAS_PROFILE_MANAGER = True
except ImportError:
    HAS_PROFILE_MANAGER = False
    IdentificationMethod = None

class DogTracker:
    """Smart dog tracking with ArUco persistence rules"""

    # id_methods that mean "we positively know who this is"
    CONFIRMED_METHODS = ('aruco',)

    def __init__(self, config: dict):
        """Initialize dog tracker with config"""
        # Rule 1: Confined list of valid dog IDs
        self.valid_dog_ids = {dog['marker_id']: dog['id'] for dog in config.get('dogs', [])}
        self.dog_names = {v: k for k, v in self.valid_dog_ids.items()}  # Reverse mapping

        # Rule 4: Default dog (first in config, or none)
        first_dog = config.get('dogs', [{}])[0] if config.get('dogs') else {}
        self.default_dog_id = first_dog.get('marker_id', None)
        self.default_dog_name = first_dog.get('id', 'Dog')

        # Rule 6: Maximum dogs on screen
        self.max_dogs = config.get('max_dogs_on_screen', 2)

        # Rule 2: Persistence tracking (reduced from 30s to 15s for faster switching)
        self.persistence_time = config.get('persistence_seconds', 15)
        self.last_known_positions = {}  # {dog_id: {'time': timestamp, 'bbox': [x1,y1,x2,y2], 'confidence': float}}

        # Faster clearing when dog leaves frame
        self.frames_without_detection = {}  # {dog_id: frame_count}

        # Grace period: wait for ArUco identification before falling back to default
        # Reduced to 0 - coaching engine now handles late ArUco identification separately
        # ArUco runs in parallel; sessions start based on presence, not identity
        self.aruco_grace_period = config.get('aruco_grace_period', 0.0)  # seconds (was 10.0)
        self.unidentified_dogs = {}  # {detection_idx: first_seen_time}

        # Demo override: force all dogs to display as this name (None = normal)
        self.forced_display_name: Optional[str] = None

        # Tracking state
        self.frame_count = 0
        self.active_dogs = set()

        # Unknown marker notification (rate-limited to avoid spam)
        self._last_unknown_notify = {}  # {marker_id: timestamp}
        self._unknown_notify_cooldown = 60.0  # seconds between notifications per marker

        # Profile manager for color-based identification
        self._profile_manager = None
        self._last_frame = None  # Cache for color extraction
        if HAS_PROFILE_MANAGER:
            try:
                self._profile_manager = get_dog_profile_manager()
            except Exception as e:
                logger.warning("Could not load profile manager: %s", e)

    def update_valid_ids(self, dog_list: List[dict]):
        """Update the list of valid dog IDs (Rule 1 - user configurable)"""
        self.valid_dog_ids = {dog['marker_id']: dog['id'] for dog in dog_list}
        self.dog_names = {v: k for k, v in self.valid_dog_ids.items()}

    def _note_marker_read(self, dog_name: str):
        """A marker mapped to this dog was read in THIS frame. The only feed
        for the relay's id_method "qr" (ROBOT-STATE v2 A2): persistence and any
        other inference must never reach it."""
        try:
            from core.state import get_state
            get_state().update_aruco_dog(dog_name)
        except Exception as e:
            logger.debug(f"marker read not recorded: {e}")

    def _notify_unknown_markers(self, unknown_markers: list, current_time: float):
        """Publish event for unregistered ArUco markers so app can prompt to add profile"""
        from core.bus import publish_vision_event
        for marker_id, x, y in unknown_markers:
            last = self._last_unknown_notify.get(marker_id, 0)
            if current_time - last < self._unknown_notify_cooldown:
                continue
            self._last_unknown_notify[marker_id] = current_time
            logger.info(f"UNKNOWN_DOG: ArUco marker {marker_id} detected but no profile exists")
            publish_vision_event('unknown_dog_detected', {
                'aruco_id': marker_id,
                'position': [x, y],
                'timestamp': current_time
            }, 'dog_tracker')

    def set_frame(self, frame):
        """Set current frame for color extraction (call before process_frame)"""
        self._last_frame = frame

    def process_frame(self, detections: List, aruco_markers: List[Tuple[int, float, float]], frame=None) -> Dict:
        """
        Process a frame with detections and ArUco markers

        Args:
            detections: List of AI detection boxes
            aruco_markers: List of (marker_id, cx, cy) tuples
            frame: Optional camera frame for color-based identification

        Returns:
            Dict mapping detection indices to dog identities
        """
        # Store frame for color extraction
        if frame is not None:
            self._last_frame = frame
        self.frame_count += 1
        current_time = time.time()
        assignments = {}  # {detection_idx: dog_name}

        # Rule 1: Filter out invalid ArUco IDs — notify app about unknown markers
        valid_markers = [(id, x, y) for id, x, y in aruco_markers if id in self.valid_dog_ids]
        unknown_markers = [(id, x, y) for id, x, y in aruco_markers if id not in self.valid_dog_ids and id >= 0]
        if unknown_markers:
            self._notify_unknown_markers(unknown_markers, current_time)

        # Clean up old persistence data
        self._cleanup_old_tracking(current_time)

        # Track which detection indices are still in view
        current_detections = set()

        # Process each detection box
        for idx, detection in enumerate(detections):
            if idx >= self.max_dogs:  # Rule 6: Max dogs limit
                break

            bbox = self._get_bbox(detection)
            if not bbox:
                continue

            current_detections.add(idx)

            # Try to find ArUco marker in this bbox
            dog_id = self._find_marker_in_bbox(bbox, valid_markers)

            if dog_id is not None:  # tag id 0 is a valid marker
                # Direct ArUco detection - highest confidence
                dog_name = self.valid_dog_ids[dog_id]
                assignments[idx] = dog_name
                self._note_marker_read(dog_name)
                # Rule 2: Update persistence tracking
                id_method = "aruco" if HAS_PROFILE_MANAGER else "aruco"
                self._update_tracking(dog_id, bbox, current_time, confidence=1.0, id_method=id_method)
                # Clear from unidentified tracking (ArUco found!)
                if idx in self.unidentified_dogs:
                    del self.unidentified_dogs[idx]
                self._drop_generic_entries_for(bbox, idx)

            else:
                # No marker found in the box by the tracker's own map - ask the
                # profile manager, but accept only ITS marker match (never colour)
                id_result = None
                if self._profile_manager and self._last_frame is not None:
                    id_result = self._profile_manager.identify_dog(
                        bbox=bbox,
                        frame=self._last_frame,
                        aruco_markers=aruco_markers
                    )

                    if id_result and id_result.method.value == "aruco":
                        dog_name = id_result.dog_name.lower()
                        assignments[idx] = dog_name
                        self._note_marker_read(dog_name)
                        # Find marker_id for this dog if we have it
                        marker_id = self.dog_names.get(dog_name, hash(dog_name) % 10000)
                        self._update_tracking(
                            marker_id, bbox, current_time,
                            confidence=id_result.confidence,
                            id_method=id_result.method.value
                        )
                        if idx in self.unidentified_dogs:
                            del self.unidentified_dogs[idx]
                        self._drop_generic_entries_for(bbox, idx)
                        continue  # Skip fallback rules

                # Fallback to persistence rules
                dog_name = self._apply_persistence_rules(bbox, valid_markers, len(detections), current_time)

                if dog_name:
                    # Check if this is the default name (bezik)
                    if dog_name == self.default_dog_name:
                        # Apply grace period - only use default after waiting
                        if idx not in self.unidentified_dogs:
                            # First time seeing this unidentified dog
                            self.unidentified_dogs[idx] = current_time

                        time_waiting = current_time - self.unidentified_dogs[idx]
                        if time_waiting < self.aruco_grace_period:
                            # Still within grace period - don't assign default yet
                            # Return None to let coaching engine wait
                            pass
                        else:
                            # Grace period expired - use default
                            assignments[idx] = dog_name
                    else:
                        # Not the default - it's a real identification
                        assignments[idx] = dog_name
                        # Clear from unidentified
                        if idx in self.unidentified_dogs:
                            del self.unidentified_dogs[idx]
                        self._drop_generic_entries_for(bbox, idx)
                else:
                    # Before creating a generic entry, check if there's an existing
                    # tracked dog with overlapping bbox (prevents duplicate boxes)
                    existing_dog = self._find_overlapping_tracked_dog(bbox, current_time)
                    if existing_dog is not None:
                        # Reuse existing identity (ArUco-identified dog still in persistence window)
                        dog_name = self.valid_dog_ids.get(existing_dog)
                        if dog_name and not dog_name.startswith("dog_"):
                            assignments[idx] = dog_name
                            # Update tracking to refresh timestamp
                            self._update_tracking(
                                existing_dog, bbox, current_time,
                                confidence=0.7, id_method="persistence"
                            )
                            self._drop_generic_entries_for(bbox, idx)
                            continue  # Skip generic fallback

                    # No existing identity - store as generic
                    generic_id = f"dog_{idx}"
                    assignments[idx] = generic_id
                    # Store in tracking with generic marker ID (negative to avoid collision with real ArUco)
                    self._update_tracking(
                        -(idx + 1000),  # Negative ID for unidentified dogs
                        bbox,
                        current_time,
                        confidence=0.5,
                        id_method="unknown"
                    )
                    # Store the generic name mapping
                    self.valid_dog_ids[-(idx + 1000)] = generic_id

        # Clean up unidentified dogs that are no longer in view
        expired_unidentified = [idx for idx in self.unidentified_dogs if idx not in current_detections]
        for idx in expired_unidentified:
            del self.unidentified_dogs[idx]

        return assignments

    def _find_marker_in_bbox(self, bbox: List[float], markers: List[Tuple]) -> Optional[int]:
        """Find ArUco marker inside bounding box"""
        x1, y1, x2, y2 = bbox
        for marker_id, cx, cy in markers:
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return marker_id
        return None

    def _apply_persistence_rules(self, bbox: List[float], valid_markers: List,
                                  total_detections: int, current_time: float) -> Optional[str]:
        """Apply persistence rules to identify dog without direct marker detection

        Uses conservative identification to prevent wrong dog labels:
        - Only use proximity if ArUco was seen in same bbox recently
        - Don't default to specific dog names - return None for unknown
        - Let caller display "Dog" for unidentified detections
        """

        # Rule 0: Single dog + single marker = same dog (collar might be outside bbox)
        # This is the most reliable fallback - ArUco visible means we know which dog
        if total_detections == 1 and len(valid_markers) == 1:
            marker_id = valid_markers[0][0]
            dog_name = self.valid_dog_ids.get(marker_id)
            if dog_name:
                self._note_marker_read(dog_name)
                # Update tracking for this dog
                self._update_tracking(marker_id, bbox, current_time, confidence=0.9)
                return dog_name

        # Rule 3: Proximity matching - ONLY if very close to recent ArUco detection
        # Reduced threshold from 200px to 80px to prevent false matches
        closest_dog = self._find_closest_tracked_dog(bbox, current_time, max_distance=80)
        if closest_dog is not None:
            # Additional check: only if last ID was ArUco (not persistence)
            tracking = self.last_known_positions.get(closest_dog)
            if tracking and tracking.get('id_method') == 'aruco':
                return self.valid_dog_ids.get(closest_dog)

        # Rule 5: Mutual exclusion - DISABLED
        # This rule was too aggressive and labeled wrong dogs

        # Don't use default dog name for unknown detections
        # Return None and let the caller display "Dog" generically
        return None

    def _find_closest_tracked_dog(self, bbox: List[float], current_time: float, max_distance: float = 200) -> Optional[int]:
        """Find closest dog from persistence tracking (Rule 3)

        Args:
            bbox: Current bounding box
            current_time: Current timestamp
            max_distance: Maximum pixel distance to consider a match (default 200, reduced to 80 for stricter matching)
        """
        best_match = None
        best_distance = float('inf')

        for dog_id, tracking in self.last_known_positions.items():
            # Check if tracking is still valid (within persistence time)
            if current_time - tracking['time'] > self.persistence_time:
                continue

            # Calculate bbox center distance
            old_bbox = tracking['bbox']
            distance = self._bbox_distance(bbox, old_bbox)

            # Weight by time decay (more recent = better)
            time_factor = 1.0 - (current_time - tracking['time']) / self.persistence_time
            weighted_distance = distance / (time_factor + 0.1)

            if weighted_distance < best_distance and weighted_distance < max_distance:
                best_distance = weighted_distance
                best_match = dog_id

        return best_match

    def _find_overlapping_tracked_dog(self, bbox: List[float], current_time: float) -> Optional[int]:
        """Find an existing tracked dog whose bbox overlaps significantly with the given bbox.

        Used to prevent creating duplicate generic entries for dogs already identified via ArUco.
        Returns marker_id of the best overlapping dog, or None if no good overlap found.
        """
        best_match = None
        best_iou = 0.3  # Minimum IoU threshold to consider a match

        for dog_id, tracking in self.last_known_positions.items():
            # Only real identities (generic 'Dog' entries are what we're deduping)
            if not self._is_named_entry(dog_id):
                continue
            # Check if tracking is still valid
            if current_time - tracking['time'] > self.persistence_time:
                continue

            old_bbox = tracking['bbox']
            iou = self._bbox_iou(bbox, old_bbox)

            if iou > best_iou:
                best_iou = iou
                best_match = dog_id

        return best_match

    def _bbox_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate Intersection over Union between two bounding boxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def _update_tracking(self, dog_id: int, bbox: List[float], timestamp: float, confidence: float, id_method: str = "persistence"):
        """Update persistence tracking for a dog (Rule 2).
        Preserves behavior data set by update_dog_behavior()."""
        existing = self.last_known_positions.get(dog_id, {})
        # A persistence/IoU re-match refreshes WHERE a confirmed dog is; it must
        # not demote HOW we know who it is. The April dedupe (0bd343f) rewrote
        # 'aruco' -> 'persistence' here, after which every "is this box a known
        # dog?" check skipped the entry and a second "Dog" box was created next
        # to Elsa (2026-10-03). Keep the confirmed method; record the last match.
        requested_method = id_method
        if id_method == "persistence" and existing.get('id_method') in self.CONFIRMED_METHODS:
            id_method = existing['id_method']
        self.last_known_positions[dog_id] = {
            'time': timestamp,
            'bbox': bbox,
            'confidence': confidence,
            'id_method': id_method,
            'last_match': requested_method,   # how THIS frame matched (debug/telemetry)
            # Preserve behavior data from update_dog_behavior()
            'behavior': existing.get('behavior', ''),
            'behavior_confidence': existing.get('behavior_confidence', 0.0),
            'keypoints': existing.get('keypoints', []),
        }
        self.active_dogs.add(dog_id)

    def _drop_generic_entries_for(self, bbox: List[float], idx: int):
        """A box just got a real identity: remove the anonymous 'Dog' entries that
        describe the same animal (same detection index, or overlapping box).
        Previously only the direct-ArUco branch did this, so a dog identified by
        colour, the single-dog rule or IoU reuse kept its 'Dog' twin on screen."""
        doomed = []
        for gid, tracking in self.last_known_positions.items():
            if gid >= 0:
                continue
            if gid == -(idx + 1000):
                doomed.append(gid)
                continue
            gb = tracking.get('bbox')
            if gb and bbox and self._bbox_iou(bbox, gb) > 0.3:
                doomed.append(gid)
        for gid in doomed:
            self.last_known_positions.pop(gid, None)
            self.valid_dog_ids.pop(gid, None)
            self.active_dogs.discard(gid)

    def _is_named_entry(self, dog_id: int) -> bool:
        """True for a tracked entry that carries a real dog identity."""
        if dog_id < 0:
            return False
        name = self.valid_dog_ids.get(dog_id)
        return bool(name) and not name.startswith("dog_")

    def _cleanup_old_tracking(self, current_time: float):
        """Remove expired tracking data"""
        expired = []
        for dog_id, tracking in self.last_known_positions.items():
            if current_time - tracking['time'] > self.persistence_time:
                expired.append(dog_id)

        for dog_id in expired:
            del self.last_known_positions[dog_id]
            self.active_dogs.discard(dog_id)
            if dog_id in self.frames_without_detection:
                del self.frames_without_detection[dog_id]

    def clear_dog_tracking(self, dog_name: str = None):
        """
        Manually clear tracking for a specific dog or all dogs.
        Call this when you want to force re-identification.

        Args:
            dog_name: Name to clear, or None to clear all
        """
        if dog_name:
            # Find marker ID for this dog name
            marker_id = self.dog_names.get(dog_name)
            if marker_id is not None:
                if marker_id in self.last_known_positions:
                    del self.last_known_positions[marker_id]
                self.active_dogs.discard(marker_id)
                if marker_id in self.frames_without_detection:
                    del self.frames_without_detection[marker_id]
        else:
            # Clear all tracking
            self.last_known_positions.clear()
            self.active_dogs.clear()
            self.frames_without_detection.clear()
            self.unidentified_dogs.clear()

    def _get_bbox(self, detection) -> List[float]:
        """Extract bbox from detection object"""
        # Handle Detection dataclass with x1, y1, x2, y2 attributes
        if hasattr(detection, 'x1') and hasattr(detection, 'y2'):
            return [detection.x1, detection.y1, detection.x2, detection.y2]
        # Handle objects with bbox attribute
        if hasattr(detection, 'bbox'):
            return detection.bbox[:4] if len(detection.bbox) >= 4 else None
        # Handle dict format
        elif isinstance(detection, dict):
            return detection.get('bbox', [])[:4] if len(detection.get('bbox', [])) >= 4 else None
        return None

    def _bbox_distance(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate distance between two bbox centers"""
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)

    def get_status(self) -> Dict:
        """Get current tracking status"""
        return {
            'active_dogs': list(self.active_dogs),
            'tracked_count': len(self.last_known_positions),
            'max_dogs': self.max_dogs,
            'default_dog': self.default_dog_name,
            'frame_count': self.frame_count
        }

    def get_tracked_dogs(self) -> Dict:
        """Get all currently tracked dogs with their data for overlay rendering

        Returns:
            Dict mapping dog_id to dog data:
            {
                'dog_name': {
                    'bbox': [x1, y1, x2, y2],
                    'name': 'bezik',
                    'confidence': 0.85,
                    'id_method': 'aruco',  # aruco, color, persistence, unknown
                    'behavior': '',  # Set by behavior interpreter
                    'keypoints': []  # Set by pose detector
                }
            }
        """
        current_time = time.time()
        result = {}

        # First pass: collect every NAMED dog's box (any id_method) so an
        # anonymous 'Dog' box on the same animal is suppressed below.
        aruco_bboxes = []
        for marker_id, tracking in self.last_known_positions.items():
            if not self._is_named_entry(marker_id):
                continue
            if current_time - tracking['time'] > self.persistence_time:
                continue
            aruco_bboxes.append(tracking.get('bbox', []))

        for marker_id, tracking in self.last_known_positions.items():
            # Only include dogs with recent tracking (within persistence time)
            if current_time - tracking['time'] > self.persistence_time:
                continue

            dog_name = self.valid_dog_ids.get(marker_id, f"dog_{marker_id}")
            id_method = tracking.get('id_method', 'persistence')
            bbox = tracking.get('bbox', [])

            # Skip generic entries that overlap with ArUco-identified dogs (prevents duplicate boxes)
            if marker_id < 0 and bbox and aruco_bboxes:
                overlaps = any(self._bbox_iou(bbox, ab) > 0.3 for ab in aruco_bboxes if ab)
                if overlaps:
                    continue

            # Display "Dog" for unidentified dogs instead of internal IDs
            # Demo override: force all dogs to display as chosen name
            if self.forced_display_name:
                display_name = self.forced_display_name
            elif id_method == "unknown" or dog_name.startswith("dog_"):
                display_name = "Dog"
            else:
                display_name = dog_name

            # Blank the behavior label once stage 3 has gone silent for >2s —
            # the latched last label otherwise displays forever (the overlay
            # showed a stale "sit 98%" through whole failed coach sessions
            # while classification was producing nothing; 2026-07-25).
            behavior = tracking.get('behavior', '')
            behavior_conf = tracking.get('behavior_confidence', 0.0)
            if behavior and (current_time - tracking.get('behavior_time', 0)) > 2.0:
                behavior = ''
                behavior_conf = 0.0

            result[dog_name] = {
                'bbox': bbox,
                'name': display_name,
                'confidence': behavior_conf,
                'id_method': id_method,
                'behavior': behavior,
                'keypoints': tracking.get('keypoints', [])
            }

        return result

    def update_dog_behavior(self, dog_name: str, behavior: str, confidence: float,
                            keypoints: list = None, detection_idx: int = None,
                            bbox: list = None):
        """Update behavior and keypoints for a tracked dog.

        Handles both ArUco-identified dogs (by name) and unidentified dogs (by index).

        Args:
            dog_name: Dog name (e.g., "elsa") or None for unidentified
            behavior: Detected behavior (sit, lie, stand, spin)
            confidence: Behavior confidence
            keypoints: Optional pose keypoints
            detection_idx: Detection index for unidentified dogs
        """
        marker_id = None

        # The box currently DRAWN for this detection is what must get the label.
        # If an anonymous entry exists for this detection index, that is the
        # visible box — label it. Only then fall back to the (possibly stale)
        # cached name: the detector's identity cache can still say "elsa" after
        # the tracker moved the box to an unnamed entry, and the write went to
        # an expired 315 entry while the visible "Dog" box stayed blank
        # (2026-10-03).
        if detection_idx is not None and -(detection_idx + 1000) in self.last_known_positions:
            marker_id = -(detection_idx + 1000)

        if marker_id is None and dog_name:
            marker_id = self.dog_names.get(dog_name)

        if marker_id is None and detection_idx is not None:
            marker_id = -(detection_idx + 1000)

        # Label EVERY entry that describes this animal, not just one. The
        # anonymous entry for the index and a named entry for the same dog can
        # coexist for a few frames (identity arriving/expiring), and
        # get_tracked_dogs() hides whichever anonymous box overlaps a named one
        # -> the label landed on the hidden entry and the drawn box blinked
        # "sit 97%" on/off every few frames (2026-10-24, Morgan's sit tests).
        # Overlap with the detection's own bbox also covers index flips
        # between frames when two detections swap order.
        targets = set()
        if marker_id is not None and marker_id in self.last_known_positions:
            targets.add(marker_id)
        if dog_name:
            named = self.dog_names.get(dog_name)
            if named is not None and named in self.last_known_positions:
                targets.add(named)
        if detection_idx is not None and -(detection_idx + 1000) in self.last_known_positions:
            targets.add(-(detection_idx + 1000))
        ref_bbox = bbox
        if not ref_bbox and marker_id is not None and marker_id in self.last_known_positions:
            ref_bbox = self.last_known_positions[marker_id].get('bbox')
        if ref_bbox:
            for gid, tracking in self.last_known_positions.items():
                gb = tracking.get('bbox')
                if gb and self._bbox_iou(ref_bbox, gb) > 0.3:
                    targets.add(gid)

        now = time.time()
        for gid in targets:
            entry = self.last_known_positions.get(gid)
            if entry is None:
                continue
            entry['behavior'] = behavior
            entry['behavior_confidence'] = confidence
            entry['behavior_time'] = now
            if keypoints:
                entry['keypoints'] = keypoints
