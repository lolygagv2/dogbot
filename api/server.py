#!/usr/bin/env python3
"""
FastAPI server for TreatBot REST endpoints
Provides monitoring and control interface
"""

import sys
import os
import asyncio
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
import uvicorn
import logging
import threading
import cv2
import io
import time
import socket

# TreatBot imports
from config.settings import SystemSettings
from core.state import get_state, SystemMode
from core.store import get_store
from services.reward.dispenser import get_dispenser_service
from services.motion.motor import get_motor_service
from services.motion.pan_tilt import get_pantilt_service
from services.media.usb_audio import get_usb_audio_service
from orchestrators.sequence_engine import get_sequence_engine
from orchestrators.reward_logic import get_reward_logic
from orchestrators.mode_fsm import get_mode_fsm
from orchestrators.mission_engine import get_mission_engine
from orchestrators.coaching_engine import get_coaching_engine
from core.behavior_interpreter import get_behavior_interpreter
from core.weekly_summary import get_weekly_summary
from core.mission_scheduler import get_mission_scheduler
from orchestrators.program_engine import get_program_engine
from core.hardware.audio_controller import AudioController
from core.hardware.led_controller import LEDController, LEDMode
from config.settings import AudioFiles
import lgpio

# AI Detection imports
try:
    from core.ai_controller_3stage_fixed import AI3StageControllerFixed
    from services.perception.detector import get_detector_service
    from services.perception.bark_detector import get_bark_detector_service
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False

# Direct GPIO control for blue LED to avoid conflicts
_gpio_handle = None
_gpio_lock = threading.Lock()
_blue_led_state = False
BLUE_LED_PIN = 25

def get_gpio_handle():
    global _gpio_handle
    with _gpio_lock:
        if _gpio_handle is None:
            chip = None
            try:
                chip = lgpio.gpiochip_open(0)
                lgpio.gpio_claim_output(chip, BLUE_LED_PIN)
                _gpio_handle = chip
                logger.debug("Direct GPIO control initialized for blue LED")
            except Exception as e:
                logger.debug(f"GPIO init deferred: {e}")
                if chip is not None:
                    try:
                        lgpio.gpiochip_close(chip)
                    except Exception:
                        pass
                _gpio_handle = None
        return _gpio_handle

def blue_led_direct_control(state):
    """Direct GPIO control for blue LED. Retries handle if previously failed."""
    global _blue_led_state
    try:
        handle = get_gpio_handle()
        if handle is not None:
            lgpio.gpio_write(handle, BLUE_LED_PIN, 1 if state else 0)
            _blue_led_state = state
            logger.debug(f"Blue LED {'ON' if state else 'OFF'} via direct GPIO")
            return True
        return False
    except Exception as e:
        # Handle may have gone stale — reset and retry once
        global _gpio_handle
        _gpio_handle = None
        try:
            handle = get_gpio_handle()
            if handle is not None:
                lgpio.gpio_write(handle, BLUE_LED_PIN, 1 if state else 0)
                _blue_led_state = state
                return True
        except Exception:
            pass
        logger.error(f"Direct GPIO error: {e}")
        return False
        return False

# LED controller singleton — always uses main LED service
_led_controller = None

def get_led_controller():
    """Get LED controller from main LED service (single instance, no duplicates)"""
    global _led_controller
    if _led_controller is None:
        try:
            from services.media.led import get_led_service
            led_service = get_led_service()
            if led_service.led_initialized and led_service.led:
                _led_controller = led_service.led
            elif not led_service.led_initialized:
                # Try init (SPI-based, should always work)
                led_service.initialize()
                if led_service.led:
                    _led_controller = led_service.led
        except Exception as e:
            logger.warning(f"LED controller not available: {e}")
    return _led_controller

# Models
class ModeRequest(BaseModel):
    mode: str
    duration: Optional[float] = None

class MissionRequest(BaseModel):
    mission_name: str
    parameters: Optional[Dict[str, Any]] = None

class TreatRequest(BaseModel):
    dog_id: Optional[str] = None
    reason: str = "manual"
    count: int = 1

class SequenceRequest(BaseModel):
    sequence_name: str
    context: Optional[Dict[str, Any]] = None
    interrupt: bool = False

class MotorControlRequest(BaseModel):
    """Motor control for iPhone app"""
    left_speed: int  # -100 to 100
    right_speed: int  # -100 to 100
    duration: Optional[float] = None  # seconds, None = continuous

class PanTiltRequest(BaseModel):
    """Camera pan/tilt control"""
    pan: Optional[int] = None  # -90 to 270 degrees with extended PWM
    tilt: Optional[int] = None  # 0-180 degrees
    speed: Optional[int] = 5  # movement speed
    smooth: Optional[bool] = True  # use smooth movement (default preserves prior server-side hardcoded behavior)

class JoystickRequest(BaseModel):
    """Virtual joystick input from app"""
    x: float  # -1.0 to 1.0 (left/right)
    y: float  # -1.0 to 1.0 (forward/back)

class EmergencyStopRequest(BaseModel):
    """Emergency stop all motors"""
    reason: str = "emergency_stop"

# USB Audio models
class AudioPlayRequest(BaseModel):
    filepath: str

class AudioVolumeRequest(BaseModel):
    volume: int  # 0-100

class AudioNumberRequest(BaseModel):
    number: int

class AudioSoundRequest(BaseModel):
    sound_name: str

# LED control models
class LEDColorRequest(BaseModel):
    color: str  # Color name or hex

class LEDBrightnessRequest(BaseModel):
    brightness: float  # 0.1 to 1.0

class LEDModeRequest(BaseModel):
    mode: str  # LEDMode values

class LEDAnimationRequest(BaseModel):
    animation: str  # spinning_dot, pulse_color, rainbow_cycle
    color: Optional[str] = "blue"
    delay: Optional[float] = 0.05
    steps: Optional[int] = 20

class LEDCustomColorRequest(BaseModel):
    red: int    # 0-255
    green: int  # 0-255
    blue: int   # 0-255

# ============== API CONTRACT MODELS ==============
# These models match the API_CONTRACT.md specification

class MotorSpeedRequest(BaseModel):
    """Motor speed per API contract: -1.0 to 1.0 for each wheel"""
    left: float   # -1.0 (full reverse) to 1.0 (full forward)
    right: float  # -1.0 (full reverse) to 1.0 (full forward)

class ServoAngleRequest(BaseModel):
    """Servo angle per API contract"""
    angle: float  # Pan: -90 to +90, Tilt: -45 to +45

class LEDPatternRequest(BaseModel):
    """LED pattern per API contract"""
    pattern: str  # breathing, rainbow, celebration, searching, alert, idle

class LEDRGBRequest(BaseModel):
    """LED RGB color per API contract"""
    r: int  # 0-255
    g: int  # 0-255
    b: int  # 0-255

class AudioFileRequest(BaseModel):
    """Audio play per API contract"""
    file: str

class AudioLevelRequest(BaseModel):
    """Audio volume per API contract"""
    level: int  # 0-100

# FastAPI app
app = FastAPI(
    title="WIM-Z Robot API",
    description="REST API and WebSocket server for WIM-Z robot control",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for web dashboard
app.mount("/static", StaticFiles(directory="api/static"), name="static")

# Mount photos directory for viewing captures
app.mount("/photos", StaticFiles(directory="/home/morgan/dogbot/captures"), name="photos")
app.mount("/enhanced", StaticFiles(directory="/home/morgan/dogbot/captures/enhanced"), name="enhanced")

# Global camera instance for video streaming
_camera = None
_camera_lock = threading.Lock()

# Global AI detection instance
_ai_controller = None
_ai_lock = threading.Lock()
ai_detection_enabled = False  # Control flag for AI overlays

def get_camera():
    """Get or initialize camera instance"""
    global _camera
    with _camera_lock:
        from core.vision.usb_camera import usb_camera_selected, usb_camera_from_config
        use_usb = usb_camera_selected()
        if _camera is None and (CAMERA_AVAILABLE or use_usb):
            try:
                _camera = usb_camera_from_config() if use_usb else Picamera2()
                _camera.configure(_camera.create_preview_configuration(main={"size": (640, 480)}))
                _camera.start()
                logger.info("Camera initialized for streaming")
            except Exception as e:
                logger.error(f"Failed to initialize camera: {e}")
                _camera = None
        return _camera

def cleanup_camera():
    """Clean up camera resources"""
    global _camera
    with _camera_lock:
        if _camera:
            try:
                _camera.stop()
                _camera.close()
                logger.info("Camera cleaned up")
            except Exception as e:
                logger.error(f"Error cleaning up camera: {e}")
            _camera = None

def get_ai_controller():
    """Get AI controller from detector service (shared instance)"""
    global _ai_controller
    with _ai_lock:
        if _ai_controller is None and AI_AVAILABLE:
            try:
                # Use the shared detector service's AI controller instead of creating new one
                detector = get_detector_service()
                if detector and detector.ai_initialized:
                    _ai_controller = detector.ai
                    logger.info("Using shared AI Controller from detector service")
                else:
                    logger.warning("Detector service AI not available")
            except Exception as e:
                logger.error(f"Failed to get AI controller from detector service: {e}")
                _ai_controller = None
        return _ai_controller

def cleanup_ai():
    """Clean up AI controller resources - just release our reference"""
    global _ai_controller
    with _ai_lock:
        if _ai_controller:
            # Just release our reference - detector service owns the actual AI controller
            logger.info("Released reference to shared AI controller")
            _ai_controller = None

def draw_detection_overlays(frame, detections, poses=None, behaviors=None):
    """Draw AI detection overlays on frame"""
    if not detections:
        return frame

    annotated = frame.copy()

    # Draw detections
    for i, det in enumerate(detections):
        cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
        cv2.putText(annotated, f"Dog {i+1}: {det.confidence:.2f}",
                   (det.x1, det.y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Draw poses if available
    if poses:
        for pose in poses:
            keypoints = pose.keypoints
            det = pose.detection
            scale_x = det.width / 640
            scale_y = det.height / 640

            for kpt_idx, (x, y, conf) in enumerate(keypoints):
                if conf > 0.5:
                    x_px = int(det.x1 + x * scale_x)
                    y_px = int(det.y1 + y * scale_y)
                    cv2.circle(annotated, (x_px, y_px), 3, (0, 0, 255), -1)

    # Draw behaviors if available
    if behaviors:
        for i, behavior in enumerate(behaviors):
            if behavior.behavior:
                y_offset = 30 + (i * 20)
                cv2.putText(annotated, f"Behavior: {behavior.behavior} ({behavior.confidence:.2f})",
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # Add detection count
    cv2.putText(annotated, f"Detections: {len(detections)}", (10, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return annotated

# Logging
logger = logging.getLogger('TreatBotAPI')

# Cleanup handler
# Import WebSocket server
from api.ws import get_websocket_server

# Camera for video streaming
try:
    from picamera2 import Picamera2
    CAMERA_AVAILABLE = True
except ImportError:
    CAMERA_AVAILABLE = False
    logger.warning("Picamera2 not available - video streaming disabled")

import atexit

def cleanup_hardware():
    """Clean up hardware resources on exit"""
    global _led_controller
    if _led_controller:
        logger.info("Cleaning up LED controller...")
        _led_controller.cleanup()
        _led_controller = None
    cleanup_camera()
    cleanup_ai()

atexit.register(cleanup_hardware)

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "WIM-Z Robot API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "dashboard": "/dashboard",
            "video_feed": "/video/feed",
            "websocket": "/ws",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    """Serve the web dashboard"""
    try:
        with open("api/static/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dashboard not found")

@app.get("/video/feed")
async def video_feed():
    """MJPEG video stream endpoint.

    Sources frames from the DetectorService's shared frame buffer instead of
    opening its own Picamera2. The Pi has a single camera which the detector
    already owns; a second Picamera2() here fails ("camera already in use"),
    so the app's MJPEG fallback showed "connecting" forever. The WebRTC video
    track already pulls frames the same way (detector.get_last_frame_*), so
    this keeps a single owner of the camera and works on the local AP.
    """
    detector = get_detector_service()
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector service not available")

    def generate_mjpeg():
        target_interval = 1 / 15  # cap at 15 FPS (detector capture is ~5-15 FPS)
        idle_deadline = time.time() + 10  # bail if no frames ever arrive

        try:
            while True:
                loop_start = time.time()

                frame, _ts = detector.get_last_frame_with_timestamp()
                if frame is None:
                    if time.time() > idle_deadline:
                        logger.warning("MJPEG: no frames from detector for 10s — ending stream")
                        return
                    time.sleep(0.1)
                    continue
                idle_deadline = time.time() + 10

                # Optional AI overlays (off by default; the detector already
                # runs inference, so re-running it here is intentionally gated).
                if ai_detection_enabled:
                    ai = get_ai_controller()
                    if ai is not None:
                        try:
                            detections, poses, behaviors = ai.process_frame(frame)
                            frame = draw_detection_overlays(frame, detections, poses, behaviors)
                        except Exception as e:
                            logger.debug(f"AI processing error (continuing without overlay): {e}")

                ok, buffer = cv2.imencode('.jpg', frame, [
                    cv2.IMWRITE_JPEG_QUALITY, 60,
                    cv2.IMWRITE_JPEG_OPTIMIZE, 1,
                ])
                if not ok:
                    time.sleep(target_interval)
                    continue

                # Yield frame in MJPEG format
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

                # Pace the loop so we don't spin re-encoding identical frames
                elapsed = time.time() - loop_start
                if elapsed < target_interval:
                    time.sleep(target_interval - elapsed)

        except (GeneratorExit, ConnectionError):
            # Client disconnected — stop cleanly so the generator doesn't leak.
            return
        except Exception as e:
            logger.error(f"Video streaming error: {e}")
            return

    return StreamingResponse(generate_mjpeg(),
                           media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/ai/detection/status")
async def get_ai_detection_status():
    """Get AI detection overlay status"""
    global ai_detection_enabled
    return {
        "enabled": ai_detection_enabled,
        "ai_available": AI_AVAILABLE,
        "ai_initialized": _ai_controller is not None
    }

@app.post("/ai/detection/enable")
async def enable_ai_detection():
    """Enable AI detection overlays on video feed"""
    global ai_detection_enabled
    if not AI_AVAILABLE:
        raise HTTPException(status_code=503, detail="AI detection not available")

    ai_detection_enabled = True
    # Initialize AI controller if not already done
    get_ai_controller()

    return {"status": "enabled", "message": "AI detection overlays enabled"}

@app.post("/ai/detection/disable")
async def disable_ai_detection():
    """Disable AI detection overlays on video feed"""
    global ai_detection_enabled
    ai_detection_enabled = False
    return {"status": "disabled", "message": "AI detection overlays disabled"}

@app.get("/ai/detection/latest")
async def get_latest_detection():
    """Get latest AI detection results"""
    global _ai_controller, ai_detection_enabled

    if not AI_AVAILABLE or not ai_detection_enabled:
        return {
            "enabled": ai_detection_enabled,
            "detections": [],
            "poses": [],
            "behaviors": [],
            "timestamp": time.time()
        }

    ai = get_ai_controller()
    if ai is None:
        return {
            "enabled": ai_detection_enabled,
            "detections": [],
            "poses": [],
            "behaviors": [],
            "timestamp": time.time(),
            "error": "AI controller not available"
        }

    # For now, return empty data - this would need integration with the AI processing pipeline
    # In a production system, this would maintain a recent detection cache
    return {
        "enabled": ai_detection_enabled,
        "detections": [],
        "poses": [],
        "behaviors": [],
        "timestamp": time.time(),
        "message": "Live detection data would be available here"
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time communication"""
    ws_server = get_websocket_server()
    await ws_server.handle_websocket(websocket)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    state = get_state()

    # Camera health, so wimz-healthcheck.timer and any operator curl see a
    # blind robot instead of a cheerful "healthy". Best-effort: a detector that
    # isn't up yet reports null rather than failing the whole endpoint.
    camera_ok, camera_error = None, None
    try:
        from services.perception.detector import get_detector_service
        camera = get_detector_service().get_camera_status()
        camera_ok = bool(camera.get("initialized"))
        camera_error = None if camera_ok else (camera.get("error_reason") or "unknown")
    except Exception:
        pass  # detector not up yet — report null rather than failing /health

    from core.version import get_version
    return {
        "status": "healthy",
        "mode": state.get_mode().value,
        "emergency": state.is_emergency(),
        "uptime": state.get_mode_duration(),
        "camera_ok": camera_ok,
        "camera_error": camera_error,
        "sw_version": get_version(),
        "timestamp": state.get_full_state()["timestamp"]
    }

# Mode endpoints
@app.get("/mode")
async def get_mode():
    """Get current system mode"""
    state = get_state()
    mode_fsm = get_mode_fsm()

    return {
        "current_mode": state.get_mode().value,
        "previous_mode": state.previous_mode.value,
        "time_in_mode": state.get_mode_duration(),
        "fsm_status": mode_fsm.get_status()
    }

@app.post("/mode/set")
async def set_mode(request: ModeRequest):
    """Set system mode"""
    try:
        # Sleep is not a mode (ROBOT-STATE v2): use POST /system/sleep and
        # /system/wake. "sleep" here is an invalid mode.
        mode = SystemMode(request.mode)
        mode_fsm = get_mode_fsm()

        from core.state import get_state as _get_state
        with _get_state().mode_context(source='app', reason='local_api'):
            if request.duration:
                success = mode_fsm.set_mode_override(mode, request.duration)
            else:
                success = mode_fsm.force_mode(mode, "API request")

        if success:
            return {"success": True, "mode": mode.value}
        else:
            raise HTTPException(status_code=400, detail="Mode change failed")

    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {request.mode}")

@app.post("/mode/clear_override")
async def clear_mode_override():
    """Clear mode override"""
    mode_fsm = get_mode_fsm()
    mode_fsm.clear_override("API request")
    return {"success": True}

# Coaching endpoints (for testing)
@app.get("/coaching/status")
async def get_coaching_status():
    """Get coaching engine status"""
    engine = get_coaching_engine()
    return engine.get_status()

@app.post("/coaching/reset_cooldowns")
async def reset_coaching_cooldowns(dog_id: str = None):
    """Reset coaching cooldowns for testing"""
    engine = get_coaching_engine()
    result = engine.reset_cooldowns(dog_id)
    return result

@app.post("/coaching/force_trick/{trick}")
async def force_coaching_trick(trick: str, dog_id: str = None, dog_name: str = None,
                               audio_pre_played: bool = False, replace: bool = False):
    """Force a specific trick.

    Query params:
        dog_id: optional dog identifier (from app's resolved selection).
        dog_name: optional display name — used by TTS so prompts say the real name.
        audio_pre_played: caller (e.g. Xbox) already played the trick mp3 as press
            feedback; engine will skip its own TTS for this session. App MUST omit.
        replace: cancel-and-replace — hard-cancel any in-progress session so this
            trick starts immediately instead of after the current one finishes.
    """
    engine = get_coaching_engine()
    result = engine.set_forced_trick(trick, dog_id=dog_id, dog_name=dog_name,
                                     audio_pre_played=audio_pre_played, replace=replace)
    return result

@app.post("/coaching/clear_forced_trick")
async def clear_forced_trick():
    """Clear forced trick - return to random selection"""
    engine = get_coaching_engine()
    result = engine.set_forced_trick(None)
    return result

@app.post("/coaching/reset_session_cooldown")
async def reset_session_cooldown():
    """Reset global session cooldown - allows immediate new session.
    Called by Guide button to manually trigger coaching sessions."""
    engine = get_coaching_engine()
    result = engine.reset_session_cooldown()
    return result

@app.post("/coaching/cycle_dog")
async def cycle_coaching_dog():
    """Cycle forced dog identity: auto -> elsa -> bezik -> auto (for demo recording)"""
    engine = get_coaching_engine()
    return engine.cycle_dog()

@app.post("/coaching/force_dog/{dog_name}")
async def force_coaching_dog(dog_name: str):
    """Force a specific dog identity (e.g., 'elsa', 'bezik')"""
    engine = get_coaching_engine()
    return engine.set_forced_dog(dog_name)

@app.post("/coaching/clear_forced_dog")
async def clear_forced_dog():
    """Clear forced dog - return to ArUco identification"""
    engine = get_coaching_engine()
    return engine.set_forced_dog(None)

# Behavior Interpreter endpoints (Layer 1)
@app.get("/behavior/status")
async def get_behavior_status():
    """Get behavior interpreter status - current detection state"""
    interpreter = get_behavior_interpreter()
    return interpreter.get_status()

@app.get("/behavior/tricks")
async def get_behavior_tricks():
    """Get all defined tricks and their rules (Layer 2 config)"""
    interpreter = get_behavior_interpreter()
    return {
        'tricks': interpreter.trick_rules,
        'confidence_thresholds': interpreter.confidence_thresholds,
    }

# Mission endpoints
@app.get("/missions")
async def list_available_missions():
    """Get list of available mission definitions for app catalog"""
    mission_engine = get_mission_engine()
    missions = mission_engine.get_available_missions()
    # Format for app: id, name, stages
    return [
        {
            "id": m["name"],
            "name": m.get("description") or m["name"],
            "stages": m.get("stages", 0),
            "enabled": m.get("enabled", True),
            "duration_minutes": m.get("duration_minutes", 30)
        }
        for m in missions
    ]

@app.get("/missions/status")
async def get_mission_status():
    """Get current mission status"""
    mission_engine = get_mission_engine()
    return mission_engine.get_mission_status()

@app.post("/missions/start")
async def start_mission(request: MissionRequest):
    """Start a mission"""
    mission_engine = get_mission_engine()

    try:
        success = mission_engine.start_mission(
            request.mission_name,
            dog_id=request.parameters.get('dog_id') if request.parameters else None
        )

        if success:
            return {
                "success": True,
                "message": f"Mission '{request.mission_name}' started successfully",
                "mission_name": request.mission_name
            }
        else:
            return {
                "success": False,
                "message": f"Failed to start mission '{request.mission_name}'",
                "mission_name": request.mission_name
            }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Mission start error: {str(e)}")

@app.post("/missions/stop")
async def stop_mission():
    """Stop the current mission"""
    mission_engine = get_mission_engine()
    success = mission_engine.stop_mission("user_requested")

    return {
        "success": success,
        "message": "Mission stopped" if success else "No mission to stop"
    }

@app.post("/missions/pause")
async def pause_mission():
    """Pause the current mission"""
    mission_engine = get_mission_engine()
    success = mission_engine.pause_mission()

    return {
        "success": success,
        "message": "Mission paused" if success else "No mission to pause"
    }

@app.post("/missions/resume")
async def resume_mission():
    """Resume the current mission"""
    mission_engine = get_mission_engine()
    success = mission_engine.resume_mission()

    return {
        "success": success,
        "message": "Mission resumed" if success else "No mission to resume"
    }

@app.get("/missions/available")
async def get_available_missions():
    """Get list of available missions"""
    mission_engine = get_mission_engine()
    return {
        "missions": mission_engine.get_available_missions()
    }

# Treat endpoints
@app.post("/treat/dispense")
async def dispense_treat(request: TreatRequest):
    """Dispense treats"""
    import asyncio
    try:
        dispenser = get_dispenser_service()

        # Double-tap to cancel: a second press while a dispense is still
        # running aborts the retry ladder and skips the anti-jam procedure,
        # for when the operator already knows the carousel is empty.
        # Only honour it once the first rotation has had time to finish
        # (~2.5 s): an accidental double-tap or a client retry that lands
        # inside the first rotation is not an abort request (2026-10-20
        # journal: Xbox taps cancelled every dispense and flagged "empty").
        if dispenser.is_dispensing:
            import time as _t
            running_for = _t.monotonic() - (dispenser.dispense_started_mono or _t.monotonic())
            if running_for < 2.5:
                return {
                    "success": False,
                    "cancelled": False,
                    "busy": True,
                    "message": f"Dispense already in progress ({running_for:.1f}s) — ignored",
                }
            cancelled = dispenser.cancel_dispense()
            return {
                "success": False,
                "cancelled": cancelled,
                "message": "Dispense cancelled — retry ladder and anti-jam skipped",
            }

        count = max(1, min(10, int(request.count)))
        # Run off the event loop: a dispense blocks for up to ~35s through the
        # retry ladder, and calling it inline froze the whole API — no second
        # tap (or any other request) could even be received until it finished.
        result = None
        if count == 1:
            result = await asyncio.to_thread(
                dispenser.dispense_treat,
                dog_id=request.dog_id,
                reason=request.reason
            )
            # DispenseResult (beam truth) is truthy only when a treat came out
            success = bool(result)
            dispensed = 1 if success else 0
        else:
            dispensed = await asyncio.to_thread(
                dispenser.dispense_multiple,
                count=count,
                dog_id=request.dog_id,
                reason=request.reason
            )
            success = dispensed > 0

        out = {
            "success": success,
            "treats_dispensed": dispensed,
            "requested": count,
            "dog_id": request.dog_id,
            "reason": request.reason
        }
        if not success:
            # Refusal reason in the wire shape the app shows (relay brief
            # 2026-11-09 §5): treat_cap_reached {used, cap, resets_at} |
            # treat_rate | treat_window_closed. Only when the policy said no
            # (an empty/jammed carousel sets empty_or_jammed instead).
            ref = getattr(dispenser, 'last_refusal', None)
            if ref:
                out.update({"refused": True, "code": ref['code'], "used": ref['used'],
                            "cap": ref['cap'], "resets_at": ref['resets_at'],
                            "message": ref['message']})
            elif getattr(dispenser, 'empty_or_jammed', False):
                code = ("dispenser_jammed"
                        if getattr(result, 'dispenser_state', None) == 'jammed'
                        else "dispenser_empty")
                out.update({"refused": False, "code": code,
                            "message": "Carousel empty or jammed"})
                if getattr(result, 'confirmed', None) is False:
                    out["failure_reason"] = code
        if getattr(result, 'confirmed', None) is not None:
            # Beam truth: add-only keys
            out.update({"confirmed": result.confirmed,
                        "treats_counted": result.treats_counted,
                        "dispenser_state": result.dispenser_state})
        return out

    except Exception as e:
        logger.error(f"Treat dispense error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/treat/status")
async def get_treat_status():
    """Get treat dispenser status"""
    dispenser = get_dispenser_service()
    return dispenser.get_status()

@app.get("/treat/beam/status")
async def get_treat_beam_status():
    """Live IR through-beam health: level at rest, suspect flag, miss history.

    No motor movement. Verdicts: ok | flicker | blocked_at_rest | disabled | unavailable.
    """
    dispenser = get_dispenser_service()
    return await asyncio.to_thread(dispenser.get_beam_status)

@app.post("/treat/beam/calibrate")
async def calibrate_treat_beam(rotate: bool = True):
    """Beam alignment check. Samples the receiver at rest, then (rotate=true)
    advances one slot and reports whether/when the treat broke the beam.
    A treat that falls is credited like a manual dispense.

    Verdicts: ok | ok_marginal | rest_only_ok | blocked_at_rest |
              no_break_detected | motor_fault | busy | disabled | unavailable
    """
    try:
        dispenser = get_dispenser_service()
        return await asyncio.to_thread(dispenser.calibrate_beam, rotate)
    except Exception as e:
        logger.error(f"Beam calibrate error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/treat/unjam")
async def treat_unjam():
    """Run anti-jam wiggle sequence on treat dispenser"""
    import asyncio
    try:
        dispenser = get_dispenser_service()
        success = await asyncio.to_thread(dispenser.anti_jam_wiggle)
        return {"success": success,
                "treats_counted": dispenser.last_unjam_count,
                "empty_or_jammed": dispenser.empty_or_jammed,
                "message": "Unjam sequence complete" if success else "Unjam failed"}
    except Exception as e:
        logger.error(f"Treat unjam error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/stop")
async def treat_stop():
    """Emergency stop — immediately halt all dispenser motor activity."""
    try:
        dispenser = get_dispenser_service()
        dispenser.emergency_stop()
        return {"success": True, "message": "Dispenser stopped"}
    except Exception as e:
        logger.error(f"Treat stop error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/refill/start")
async def treat_refill_start():
    """Start continuous refill mode in background. Call /treat/stop to stop."""
    import asyncio
    try:
        dispenser = get_dispenser_service()
        # Run refill loop in background thread
        asyncio.get_event_loop().run_in_executor(None, dispenser.refill_continuous)
        return {"success": True, "message": "Refill started — POST /treat/stop to stop"}
    except Exception as e:
        logger.error(f"Refill start error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/refill/step")
async def treat_refill_step():
    """Advance one slot quickly for refill — no stall check, no treat counter."""
    try:
        dispenser = get_dispenser_service()
        success = dispenser.refill_step()
        return {"success": success}
    except Exception as e:
        logger.error(f"Refill step error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/refill/stop")
async def treat_refill_stop():
    """Stop refill mode — disable motor."""
    try:
        dispenser = get_dispenser_service()
        dispenser.emergency_stop()
        return {"success": True}
    except Exception as e:
        logger.error(f"Refill stop error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/refill")
async def treat_refill(request: Request):
    """Run refill mode — steps through carousel slots slowly for loading treats.
    Optionally set treat count after refill completes.
    Body: {"slots": 56, "count": 44}  (both optional)
    """
    import asyncio
    try:
        body = await request.json()
        dispenser = get_dispenser_service()
        slots = int(body.get('slots', 56))
        count = body.get('count')  # Optional — set treat counter after refill
        advanced = await asyncio.to_thread(dispenser.refill_mode, slots)
        # Only an explicit count sets the counter. Deriving it from the walk
        # (2026-08-30) made every refill rewrite treat_capacity, which then
        # shortened the next refill walk.
        if count is not None:
            dispenser.set_treat_count(int(count))
        return {
            "success": advanced > 0,
            "slots_advanced": advanced,
            "treats_given": dispenser.treats_given,
            "treat_capacity": dispenser.treat_capacity,
            "treats_loaded": dispenser.treats_loaded,
            "treats_remaining": dispenser.treats_remaining
        }
    except Exception as e:
        logger.error(f"Treat refill error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/counter/set")
async def treat_counter_set(request: Request):
    """Set treat counter (when user refills treats)"""
    try:
        body = await request.json()
        count = int(body.get('count', 0))
        capacity = body.get('capacity')  # Optional — user-settable carousel size
        dispenser = get_dispenser_service()
        dispenser.set_treat_count(count, int(capacity) if capacity is not None else None)
        return {"success": True,
                "treats_given": dispenser.treats_given,
                "treat_capacity": dispenser.treat_capacity,
                "treats_loaded": dispenser.treats_loaded,
                "treats_remaining": dispenser.treats_remaining}
    except Exception as e:
        logger.error(f"Treat counter set error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/counter/reset")
async def treat_counter_reset():
    """Reset treat counter to 0"""
    try:
        dispenser = get_dispenser_service()
        dispenser.reset_treat_counter()
        # Reset zeroes treats_given but keeps capacity — report real values.
        return {"success": True,
                "treats_given": dispenser.treats_given,
                "treat_capacity": dispenser.treat_capacity,
                "treats_loaded": dispenser.treats_loaded,
                "treats_remaining": dispenser.treats_remaining}
    except Exception as e:
        logger.error(f"Treat counter reset error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/treat/force_reward")
async def force_reward(dog_id: str = "api_test"):
    """Force a reward for testing"""
    try:
        reward_logic = get_reward_logic()
        success = reward_logic.force_reward(dog_id, "api_test")

        return {
            "success": success,
            "dog_id": dog_id,
            "type": "forced_reward"
        }

    except Exception as e:
        logger.error(f"Force reward error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Dog profile endpoints
@app.post("/dogs/profiles")
async def set_dog_profiles(request: Request):
    """Push dog profiles to robot. Persists to SQLite and updates ArUco detection immediately.
    Body: {"profiles": [{"name": "Bezik", "aruco_id": 832, "color": "black"}, ...]}
    """
    try:
        body = await request.json()
        profiles = body.get('profiles', body.get('dogs', []))
        if not profiles:
            return JSONResponse(status_code=400, content={"error": "No profiles provided"})

        from core.dog_profile_manager import get_dog_profile_manager
        pm = get_dog_profile_manager()
        pm.update_profiles_from_cloud(profiles)

        return {
            "success": True,
            "profiles_loaded": len(profiles),
            "aruco_map": pm.get_aruco_mapping()
        }
    except Exception as e:
        logger.error(f"Set dog profiles error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/dogs/profiles")
async def get_dog_profiles():
    """Get currently loaded dog profiles"""
    try:
        from core.dog_profile_manager import get_dog_profile_manager
        pm = get_dog_profile_manager()
        return pm.get_status()
    except Exception as e:
        logger.error(f"Get dog profiles error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


# Sequence endpoints
@app.post("/sequence/execute")
async def execute_sequence(request: SequenceRequest):
    """Execute a sequence"""
    try:
        sequence_engine = get_sequence_engine()

        sequence_id = sequence_engine.execute_sequence(
            request.sequence_name,
            request.context or {},
            request.interrupt
        )

        if sequence_id:
            return {
                "success": True,
                "sequence_id": sequence_id,
                "sequence_name": request.sequence_name
            }
        else:
            raise HTTPException(status_code=400, detail="Sequence execution failed")

    except Exception as e:
        logger.error(f"Sequence execution error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sequence/status")
async def get_sequence_status():
    """Get sequence engine status"""
    sequence_engine = get_sequence_engine()
    return sequence_engine.get_status()

@app.post("/sequence/stop/{sequence_id}")
async def stop_sequence(sequence_id: str):
    """Stop a specific sequence"""
    sequence_engine = get_sequence_engine()
    success = sequence_engine.stop_sequence(sequence_id)

    return {
        "success": success,
        "sequence_id": sequence_id
    }

@app.post("/sequence/stop_all")
async def stop_all_sequences():
    """Stop all sequences"""
    sequence_engine = get_sequence_engine()
    count = sequence_engine.stop_all_sequences()

    return {
        "success": True,
        "sequences_stopped": count
    }

# Bark Detection endpoints
@app.get("/bark/status")
async def get_bark_detection_status():
    """Get bark detection service status"""
    bark_detector = get_bark_detector_service()
    return bark_detector.get_status()

@app.post("/bark/enable")
async def enable_bark_detection():
    """Enable bark detection"""
    bark_detector = get_bark_detector_service()
    bark_detector.set_enabled(True)
    return {"success": True, "enabled": True}

@app.post("/bark/disable")
async def disable_bark_detection():
    """Disable bark detection"""
    bark_detector = get_bark_detector_service()
    bark_detector.set_enabled(False)
    return {"success": True, "enabled": False}

@app.post("/bark/config")
async def configure_bark_detection(
    confidence_threshold: float = None,
    reward_emotions: list = None,
    audio_gain: float = None
):
    """Configure bark detection parameters"""
    bark_detector = get_bark_detector_service()

    updates = {}
    if confidence_threshold is not None:
        bark_detector.set_confidence_threshold(confidence_threshold)
        updates["confidence_threshold"] = confidence_threshold

    if reward_emotions is not None:
        bark_detector.set_reward_emotions(reward_emotions)
        updates["reward_emotions"] = reward_emotions

    if audio_gain is not None:
        # Would need to restart audio buffer with new gain
        updates["audio_gain"] = audio_gain
        updates["note"] = "Audio gain change requires restart"

    return {
        "success": True,
        "updated": updates
    }

@app.post("/bark/reset_stats")
async def reset_bark_statistics():
    """Reset bark detection statistics"""
    bark_detector = get_bark_detector_service()
    bark_detector.reset_statistics()
    return {"success": True, "message": "Statistics reset"}


@app.post("/sg/config")
async def update_sg_config(config: Dict[str, Any]):
    """Update Silent Guardian config at runtime (no restart needed).

    Accepts:
        bark_threshold (dB) — loudness gate for what counts as a bark
        confidence_minimum — emotion classifier confidence floor (legacy, not gating)
        bark_count_threshold — barks-in-60s needed to start a Level 1 intervention
        fast_escalation_bpm — sustained barks/min that fast-tracks straight to L4
                              (0 disables; app "punishment level" slider writes here)
    """
    from modes.silent_guardian import get_silent_guardian_mode
    sg = get_silent_guardian_mode()
    updated = {}

    if 'bark_threshold' in config:
        new_db = float(config['bark_threshold'])
        sg.config.setdefault('bark_detection', {})['loudness_threshold_db'] = new_db
        updated['loudness_threshold_db'] = new_db

    if 'confidence_minimum' in config:
        new_conf = float(config['confidence_minimum'])
        sg.config.setdefault('bark_detection', {})['confidence_minimum'] = new_conf
        updated['confidence_minimum'] = new_conf

    if 'bark_count_threshold' in config:
        new_count = int(config['bark_count_threshold'])
        sg.config.setdefault('bark_detection', {})['threshold'] = new_count
        updated['bark_count_threshold'] = new_count

    if 'fast_escalation_bpm' in config:
        new_bpm = int(config['fast_escalation_bpm'])
        sg.config.setdefault('bark_detection', {})['fast_escalation_bpm'] = new_bpm
        updated['fast_escalation_bpm'] = new_bpm

    return {"success": True, "updated": updated}


@app.get("/treat/limit")
async def treat_limit_get():
    """Current treat limits (daily cap, per-hour) + relay sync state."""
    from services.reward.treat_policy import get_treat_policy
    from services.cloud.remote_settings import get_remote_settings
    tp = get_treat_policy()
    dispenser = get_dispenser_service()
    return {"success": True, "policy": tp.get_settings(),
            "treats_dispensed_today": getattr(dispenser, 'treats_dispensed_today', None),
            "dispenser_daily_limit": getattr(dispenser, 'daily_limit', None),
            "sync": get_remote_settings().get_treat_sync_status()}


@app.post("/treat/limit")
async def treat_limit_set(request: Request):
    """Set treat limits from anything local (curl, Xbox, dashboard).

    Body: {"daily_cap": int|null, "daily_cap_enabled": bool,
           "max_per_hour": int|null} — send only the fields to change.
    daily_cap_enabled false = unlimited (daily_cap kept for the toggle);
    daily_cap 0 blocks all treats today; max_per_hour 0/null = no hourly
    limit. Applied immediately to the policy + dispenser, persisted, and
    written back to the relay (the only setting a robot may write) so the
    app agrees; sync.pending_local shows the write in flight. This is a
    robot-initiated change — startup/reconnect never writes."""
    from services.cloud.remote_settings import get_remote_settings
    try:
        body = await request.json()
    except Exception:
        body = {}
    keys = {'daily_cap', 'daily_cap_enabled', 'max_per_hour'}
    if not isinstance(body, dict) or not (keys & set(body)):
        return JSONResponse(status_code=400, content={
            "success": False, "error": "send daily_cap, daily_cap_enabled and/or max_per_hour"})
    try:
        res = await asyncio.to_thread(
            get_remote_settings().set_treat_limits,
            daily_cap=body['daily_cap'] if 'daily_cap' in body else ...,
            max_per_hour=body['max_per_hour'] if 'max_per_hour' in body else ...,
            daily_cap_enabled=body['daily_cap_enabled'] if 'daily_cap_enabled' in body else ...,
            source=str(body.get('source') or 'local_api'))
    except (TypeError, ValueError) as e:
        return JSONResponse(status_code=400, content={"success": False, "error": str(e)})
    ok = not res.get('rejected')
    return {"success": ok, **res}


@app.get("/sg/summary")
async def get_sg_summary():
    """Live Silent Guardian session summary (on-demand status pull).

    Same payload shape as the Level-4 escalation sg_summary relay event:
    duration, bark-type breakdown + percentages + timeline, treats, trend,
    current action, owner-friendly headline, panic state. Session-scoped
    numbers only (computed from the in-memory session bark log).
    Cloud path: 'sg_status_pull' command -> this payload via 'sg_summary'
    relay event. LAN/AP path: the app calls this endpoint directly.
    """
    from modes.silent_guardian import get_silent_guardian_mode
    sg = get_silent_guardian_mode()
    if not sg.running:
        return {"success": False, "running": False,
                "error": "Silent Guardian is not running"}
    return {"success": True, "running": True,
            "summary": sg.build_summary_payload(reason='status_pull')}


@app.get("/sg/sessions/recent")
async def get_sg_sessions_recent(since: float = 0.0, limit: int = 20):
    """Catch-up endpoint for the app after being offline.

    Returns Silent Guardian sessions (with their interventions) started after
    the given Unix timestamp. Most recent first. Designed so the app can call
    `?since=<last_seen_session_start>` on resume and replay missed events.

    Args:
        since: Unix timestamp; only sessions started after this are returned
        limit: Max sessions to return (default 20)
    """
    store = get_store()
    # Phase 4: served from wimz.db (legacy silent_guardian_sessions retired
    # for this read; 'id' is now the session UUID string, was an int)
    from core.data.legacy_views import get_sg_sessions_since
    sessions = get_sg_sessions_since(since_ts=since, limit=limit)
    return {
        "sessions": sessions,
        "count": len(sessions),
        "since": since,
        "limit": limit,
    }


# Battery monitoring endpoints
@app.get("/battery/status")
async def get_battery_status():
    """Get battery voltage and status"""
    try:
        from services.power.battery_monitor import get_battery_monitor
        battery = get_battery_monitor()
        return battery.get_status()
    except Exception as e:
        return {"error": str(e), "initialized": False}

@app.get("/battery/voltage")
async def get_battery_voltage():
    """Get current battery voltage"""
    try:
        from services.power.battery_monitor import get_battery_monitor
        battery = get_battery_monitor()
        voltage = battery.get_voltage()
        return {
            "voltage": round(voltage, 2),
            "percentage": battery.get_percentage()
        }
    except Exception as e:
        return {"error": str(e), "voltage": 0.0}

# Telemetry endpoints
@app.get("/telemetry")
async def get_telemetry():
    """Get system telemetry including audio state"""
    state = get_state()
    store = get_store()

    # Get audio state for telemetry
    try:
        usb_audio = get_usb_audio_service()
        audio_status = usb_audio.get_status()
        audio_telemetry = audio_status.get("audio", {"playing": False, "track": None})
    except:
        audio_telemetry = {"playing": False, "track": None}

    from core.version import get_version
    return {
        "system": state.get_status_summary(),
        "hardware": state.hardware.to_dict(),
        "detection": state.detection.to_dict(),
        "audio": audio_telemetry,
        "sw_version": get_version(),
        "recent_events": store.get_recent_events(10),
        "database_stats": store.get_database_stats()
    }

@app.get("/telemetry/hardware")
async def get_hardware_status():
    """Get hardware status"""
    state = get_state()
    return state.hardware.to_dict()

@app.get("/telemetry/detection")
async def get_detection_status():
    """Get detection status"""
    state = get_state()
    return state.detection.to_dict()

# Event endpoints
@app.get("/events/recent")
async def get_recent_events(limit: int = 50, event_type: Optional[str] = None):
    """Get recent events"""
    store = get_store()
    events = store.get_recent_events(limit, event_type)

    return {
        "events": events,
        "count": len(events),
        "limit": limit,
        "event_type": event_type
    }

@app.get("/events/stats")
async def get_event_stats():
    """Get event statistics"""
    store = get_store()
    return store.get_database_stats()


# Dog event endpoints
@app.get("/events/dog")
async def get_dog_events(limit: int = 100, event_type: Optional[str] = None,
                         dog_id: Optional[str] = None, since: Optional[str] = None):
    """Query dog behavior events with optional filters"""
    store = get_store()
    from core.data.legacy_views import get_dog_events as _wimz_dog_events
    events = _wimz_dog_events(limit=limit, event_type=event_type,
                                  dog_id=dog_id, since=since)
    return {"events": events, "count": len(events)}


@app.get("/events/dog/summary")
async def get_dog_events_summary(hours: int = 24):
    """Get summary of dog events over a time period"""
    store = get_store()
    from core.data.legacy_views import get_dog_events_summary
    return get_dog_events_summary(hours=hours)


@app.get("/events/dog/latest")
async def get_dog_events_latest(dog_id: Optional[str] = None):
    """Get latest event of each type"""
    store = get_store()
    from core.data.legacy_views import get_dog_events_latest
    return get_dog_events_latest(dog_id=dog_id)


# Dog endpoints
@app.get("/dogs")
async def get_dogs():
    """Get all dogs"""
    store = get_store()
    dogs = store.get_dog_stats()

    return {
        "dogs": dogs,
        "count": len(dogs)
    }

@app.get("/dogs/{dog_id}")
async def get_dog(dog_id: str):
    """Get specific dog info"""
    store = get_store()
    reward_logic = get_reward_logic()

    dogs = store.get_dog_stats(dog_id)
    if not dogs:
        raise HTTPException(status_code=404, detail="Dog not found")

    dog = dogs[0]

    # Add reward stats
    reward_stats = reward_logic.get_dog_reward_stats(dog_id)

    return {
        "dog": dog,
        "reward_stats": reward_stats
    }

@app.get("/dogs/{dog_id}/rewards")
async def get_dog_rewards(dog_id: str, days: int = 7):
    """Get dog's reward history"""
    store = get_store()
    rewards = store.get_reward_history(dog_id, days)

    return {
        "dog_id": dog_id,
        "rewards": rewards,
        "count": len(rewards),
        "days": days
    }

# Manual Control endpoints
class ManualDriveRequest(BaseModel):
    direction: str
    speed: Optional[int] = 50
    duration: Optional[float] = 1.0

class KeyboardControlRequest(BaseModel):
    key: str

@app.post("/manual/drive")
async def manual_drive(request: ManualDriveRequest):
    """Manual vehicle control (RC car style)"""
    try:
        from services.motion.motor import get_motor_service
        motor_service = get_motor_service()

        success = motor_service.manual_drive(
            direction=request.direction,
            speed=request.speed,
            duration=request.duration
        )

        return {
            "success": success,
            "direction": request.direction,
            "speed": request.speed,
            "duration": request.duration
        }

    except Exception as e:
        logger.error(f"Manual drive error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/manual/keyboard")
async def keyboard_control(request: KeyboardControlRequest):
    """Process keyboard input for manual control"""
    try:
        from services.motion.motor import get_motor_service
        motor_service = get_motor_service()

        success = motor_service.keyboard_control(request.key)

        return {
            "success": success,
            "key": request.key,
            "action": "processed" if success else "ignored"
        }

    except Exception as e:
        logger.error(f"Keyboard control error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/manual/emergency_stop")
async def manual_emergency_stop():
    """Emergency stop for manual control"""
    try:
        from services.motion.motor import get_motor_service
        motor_service = get_motor_service()

        motor_service.emergency_stop()

        return {
            "success": True,
            "message": "Manual control emergency stop"
        }

    except Exception as e:
        logger.error(f"Manual emergency stop error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/manual/status")
async def get_manual_control_status():
    """Get manual control status"""
    try:
        from services.motion.motor import get_motor_service
        motor_service = get_motor_service()

        return motor_service.get_status()

    except Exception as e:
        logger.error(f"Manual status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/manual/mode/{mode}")
async def set_manual_mode(mode: str):
    """Set manual control mode (manual/auto/disabled)"""
    try:
        from services.motion.motor import get_motor_service, MovementMode
        motor_service = get_motor_service()

        mode_map = {
            'manual': MovementMode.MANUAL,
            'auto': MovementMode.AUTO,
            'disabled': MovementMode.DISABLED
        }

        if mode not in mode_map:
            raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")

        success = motor_service.set_movement_mode(mode_map[mode])

        return {
            "success": success,
            "mode": mode
        }

    except Exception as e:
        logger.error(f"Set manual mode error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# iPhone App Motor Control endpoints
@app.post("/motor/control")
async def motor_control(request: MotorControlRequest):
    """Direct motor control - routes to motor command bus"""
    try:
        from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource
        motor_bus = get_motor_bus()
        if motor_bus and motor_bus.running:
            cmd = create_motor_command(request.left_speed, request.right_speed, CommandSource.API)
            success = motor_bus.send_command(cmd)
        else:
            logger.warning("Motor control: motor bus not running")
            success = False

        return {
            "success": success,
            "left_speed": request.left_speed,
            "right_speed": request.right_speed,
            "duration": request.duration
        }
    except Exception as e:
        logger.error(f"Motor control error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/motor/joystick")
async def joystick_control(request: JoystickRequest):
    """Virtual joystick control - routes to motor command bus"""
    try:
        from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource

        # Convert joystick input to motor speeds
        # Forward/back is y, left/right is x
        left_speed = int((request.y + request.x) * 100)
        right_speed = int((request.y - request.x) * 100)

        # Clamp to valid range
        left_speed = max(-100, min(100, left_speed))
        right_speed = max(-100, min(100, right_speed))

        motor_bus = get_motor_bus()
        if motor_bus and motor_bus.running:
            cmd = create_motor_command(left_speed, right_speed, CommandSource.API)
            success = motor_bus.send_command(cmd)
        else:
            success = False

        return {
            "success": success,
            "joystick": {"x": request.x, "y": request.y},
            "motors": {"left": left_speed, "right": right_speed}
        }
    except Exception as e:
        logger.error(f"Joystick control error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/motor/profile")
async def set_motor_profile(request: dict):
    """Set motor speed profile (safe/sport/turbo)"""
    try:
        from config.motor_profiles import get_profile_manager
        profile_mgr = get_profile_manager()

        profile_name = request.get('profile', 'sport').lower()
        success = profile_mgr.set_profile(profile_name)

        if success:
            status = profile_mgr.get_status()
            logger.info(f"Motor profile set to: {profile_name} ({status['max_voltage']}V)")
            return {
                "success": True,
                "profile": profile_name,
                "status": status
            }
        else:
            return {
                "success": False,
                "error": f"Invalid profile: {profile_name}",
                "valid_profiles": ["safe", "sport", "turbo"]
            }
    except Exception as e:
        logger.error(f"Profile change error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/motor/profile")
async def get_motor_profile():
    """Get current motor speed profile status"""
    try:
        from config.motor_profiles import get_profile_manager
        profile_mgr = get_profile_manager()
        status = profile_mgr.get_status()

        return {
            "success": True,
            "status": status,
            "profiles": {
                "safe": "6V - Standard speed, maximum motor life",
                "sport": "7V - 15% faster, good balance",
                "turbo": "8V - 33% faster, moderate wear (Xbox RT trigger)"
            }
        }
    except Exception as e:
        logger.error(f"Profile status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/motor/turbo")
async def toggle_turbo(request: dict):
    """Toggle turbo boost mode"""
    try:
        from config.motor_profiles import get_profile_manager
        profile_mgr = get_profile_manager()

        enable = request.get('enable', False)
        if enable:
            profile_mgr.enable_turbo_boost()
        else:
            profile_mgr.disable_turbo_boost()

        status = profile_mgr.get_status()
        return {
            "success": True,
            "turbo_active": status['turbo_active'],
            "status": status
        }
    except Exception as e:
        logger.error(f"Turbo toggle error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/motor/stop")
async def motor_stop(request: Optional[EmergencyStopRequest] = None):
    """Emergency stop all motors"""
    try:
        from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource
        motor_bus = get_motor_bus()
        if motor_bus and motor_bus.running:
            cmd = create_motor_command(0, 0, CommandSource.EMERGENCY)
            motor_bus.send_command(cmd)

        reason = request.reason if request else "emergency_stop"
        logger.warning(f"Motor emergency stop: {reason}")

        return {
            "success": True,
            "message": f"Motors stopped: {reason}"
        }
    except Exception as e:
        logger.error(f"Motor stop error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Camera Control endpoints
@app.get("/camera/status")
async def get_camera_status():
    """Get camera detection status and diagnostics"""
    try:
        if AI_AVAILABLE:
            detector = get_detector_service()
            camera_status = detector.get_camera_status()
            return {
                "success": True,
                **camera_status,
                "hint": "CSI cameras require a system reboot after plugging in ribbon cable" if not camera_status.get('cameras_detected') else None
            }
        else:
            return {
                "success": False,
                "initialized": False,
                "error_reason": "AI/detector service not available",
                "cameras_detected": 0
            }
    except Exception as e:
        logger.error(f"Camera status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/camera/reinitialize")
async def reinitialize_camera():
    """Attempt to reinitialize the camera (useful after system reboot)"""
    try:
        if not AI_AVAILABLE:
            raise HTTPException(status_code=503, detail="AI/detector service not available")

        detector = get_detector_service()
        result = detector.request_camera_reinitialize()
        return {
            "success": result.get('initialized', False),
            **result,
            "message": "Camera reinitialized successfully" if result.get('initialized') else "Camera reinitialization failed"
        }
    except Exception as e:
        logger.error(f"Camera reinitialize error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/camera/photo")
async def capture_photo_imx500():
    """Capture 4K photo using IMX500 PCIe camera"""
    import subprocess
    from datetime import datetime
    import os
    from core.state import get_state, SystemMode

    state = get_state()
    current_mode = state.get_mode()

    # Check if Xbox controller is active - if so, allow photo even if not in MANUAL mode
    xbox_active = False
    try:
        result = subprocess.run(['pgrep', '-f', 'xbox_hybrid_controller'],
                              capture_output=True, text=True, timeout=0.5)
        xbox_active = (result.returncode == 0)
        logger.debug(f"Xbox check: rc={result.returncode}, active={xbox_active}, pids={result.stdout.strip()}")
    except Exception as e:
        logger.error(f"Xbox check failed: {e}")

    # Allow photo if in MANUAL mode OR Xbox controller is active
    if current_mode != SystemMode.MANUAL and not xbox_active:
        raise HTTPException(
            status_code=400,
            detail=f"Photo capture only available in Manual mode or with Xbox controller (current: {current_mode.value})"
        )

    # If Xbox is active but not in MANUAL mode, force switch to MANUAL
    if xbox_active and current_mode != SystemMode.MANUAL:
        logger.info(f"Xbox controller active, switching from {current_mode.value} to MANUAL for photo")
        state.set_mode(SystemMode.MANUAL, "photo_capture")

        # Wait for detector to release camera (polls every 100ms, max 2 seconds)
        import time
        from services.perception.detector import get_detector_service
        detector = get_detector_service()
        for _ in range(20):  # 20 x 100ms = 2 seconds max
            if detector._camera_paused or not detector.camera_initialized:
                logger.debug("Camera released by detector, proceeding with photo")
                break
            time.sleep(0.1)
        else:
            logger.warning("Camera may still be held by detector, attempting photo anyway")

    try:
        # Create captures directory if needed
        os.makedirs("/home/morgan/dogbot/captures", exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"photo_{timestamp}.jpg"
        filepath = f"/home/morgan/dogbot/captures/{filename}"

        # Use rpicam-still for IMX500 camera - full 4K resolution
        cmd = [
            "rpicam-still",
            "--width", "4056",
            "--height", "3040",
            "--quality", "95",
            "--timeout", "1000",
            "--nopreview",
            "--immediate",
            "-o", filepath
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)

        if result.returncode == 0 and os.path.exists(filepath):
            file_size = os.path.getsize(filepath)
            logger.info(f"4K photo captured: {filepath} ({file_size} bytes)")

            return {
                "success": True,
                "filename": filename,
                "filepath": filepath,
                "resolution": "4056x3040",
                "size_bytes": file_size,
                "method": "rpicam-still",
                "camera": "IMX500 PCIe"
            }
        else:
            error_msg = result.stderr if result.stderr else "Unknown rpicam-still error"
            raise Exception(f"rpicam-still failed: {error_msg}")

    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="Camera capture timeout")
    except Exception as e:
        logger.error(f"Photo capture error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/camera/snapshot")
async def capture_snapshot_from_stream():
    """
    Capture snapshot from AI detection stream (works in ANY mode)
    Grabs the last frame from the detector - instant, no camera conflict
    Resolution: 640x640 (detection resolution)
    """
    import cv2
    from datetime import datetime
    import os
    from services.perception.detector import get_detector_service

    try:
        detector = get_detector_service()

        # Get last frame from detector stream
        frame = detector.get_last_frame()
        frame_age = detector.get_last_frame_age()

        if frame is None:
            raise HTTPException(
                status_code=503,
                detail="No frame available - detector may not be running"
            )

        if frame_age > 5.0:
            logger.warning(f"Frame is {frame_age:.1f}s old - detector may be paused")

        # Create captures directory if needed
        os.makedirs("/home/morgan/dogbot/captures", exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshot_{timestamp}.jpg"
        filepath = f"/home/morgan/dogbot/captures/{filename}"

        # Save the frame
        # Frame is ALREADY BGR — picamera2 'RGB888' is BGR in memory (picamera2/request.py FORMAT_TABLE: RGB888 -> 'BGR'; video_track.py streams it as BGR and looks right). Converting again swapped red/blue: tan dog came out BLUE in every saved photo (2026-10-24).
        frame_bgr = frame
        cv2.imwrite(filepath, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        file_size = os.path.getsize(filepath)
        height, width = frame.shape[:2]

        logger.debug(f"Snapshot captured: {filepath} ({width}x{height}, {file_size} bytes, age={frame_age:.2f}s)")

        return {
            "success": True,
            "filename": filename,
            "filepath": filepath,
            "resolution": f"{width}x{height}",
            "size_bytes": file_size,
            "frame_age_seconds": round(frame_age, 2),
            "method": "stream_snapshot",
            "note": "Captured from AI detection stream"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Snapshot error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class PhotoCaptureRequest(BaseModel):
    with_hud: bool = True


@app.post("/camera/photo_hud")
async def capture_photo_with_hud(request: PhotoCaptureRequest = PhotoCaptureRequest()):
    """
    Capture photo with optional HUD overlay.

    HUD includes:
    - Dog bounding boxes with name labels
    - Current mission/training state
    - Timestamp

    Returns base64-encoded JPEG and saves locally.
    """
    from services.media.photo_capture import get_photo_capture_service
    from services.perception.detector import get_detector_service

    try:
        photo_service = get_photo_capture_service()
        detector = get_detector_service()

        # Off the event loop + hard 5 s cap: a stalled capture must never
        # freeze uvicorn or raise (2026-11-07).
        result = await asyncio.to_thread(
            photo_service.capture_photo_safe,
            with_hud=request.with_hud,
            detector=detector
        )

        if result.get("success"):
            return {
                "success": True,
                "filename": result.get("filename"),
                "filepath": result.get("filepath"),
                "timestamp": result.get("timestamp"),
                "resolution": result.get("resolution"),
                "size_bytes": result.get("size_bytes"),
                "with_hud": result.get("with_hud"),
                "data": result.get("data")  # base64 encoded
            }
        else:
            raise HTTPException(status_code=500, detail=result.get("error"))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Photo HUD capture error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/camera/photos")
async def get_recent_photos(limit: int = 10):
    """Get list of recent photos"""
    from services.media.photo_capture import get_photo_capture_service

    try:
        photo_service = get_photo_capture_service()
        photos = photo_service.get_recent_photos(limit)

        return {
            "success": True,
            "photos": photos,
            "count": len(photos)
        }
    except Exception as e:
        logger.error(f"Get photos error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/camera/photo_opencv")
async def capture_photo_opencv():
    """Capture a high-resolution photo"""
    import cv2
    from datetime import datetime
    import os

    try:
        # Try different camera devices and backends
        # Try /dev/video0 and /dev/video19 which aren't held by PipeWire
        camera_options = [
            (0, cv2.CAP_V4L2),  # video0 with V4L2 backend
            (19, cv2.CAP_V4L2),  # video19 with V4L2 backend
            ("/dev/video0", cv2.CAP_V4L2),  # Direct device path
            ("/dev/video19", cv2.CAP_V4L2),  # Direct device path
            (0, cv2.CAP_ANY),  # Let OpenCV choose
            (1, cv2.CAP_ANY),
            (2, cv2.CAP_ANY)
        ]

        for cam_source, backend in camera_options:
            try:
                logger.info(f"Trying camera: {cam_source} with backend {backend}")
                cap = cv2.VideoCapture(cam_source, backend)

                if not cap.isOpened():
                    continue

                # Check if we actually got the camera
                test_ret, test_frame = cap.read()
                if not test_ret or test_frame is None:
                    cap.release()
                    continue

                # Try to set high resolution (but don't fail if it doesn't work)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

                # Get actual resolution
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                logger.info(f"Camera resolution: {actual_width}x{actual_height}")

                # Warm up camera with a few reads
                for _ in range(3):
                    cap.read()

                # Capture frame
                ret, frame = cap.read()
                cap.release()

                if ret and frame is not None:
                    # Save photo with high quality
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"photo_{timestamp}.jpg"
                    filepath = f"/home/morgan/dogbot/captures/{filename}"

                    # Create captures directory if needed
                    os.makedirs("/home/morgan/dogbot/captures", exist_ok=True)

                    cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    logger.info(f"Photo saved: {filepath}")

                    return {
                        "success": True,
                        "filename": filename,
                        "filepath": filepath,
                        "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                        "camera_source": str(cam_source)
                    }
            except Exception as cam_error:
                logger.warning(f"Camera {cam_source} failed: {cam_error}")
                continue

        raise Exception("No camera available for capture")

    except Exception as e:
        logger.error(f"Photo capture error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Camera Calibration endpoints
@app.post("/debug/spin_clip_test")
async def debug_spin_clip_test(seconds: float = 3.0, exposure_us: Optional[int] = None):
    """Record a short spin clip with nobody asking for a spin: checks the
    every-frame recorder and the short exposure (and that it goes back)."""
    import asyncio
    from services.perception.spin_clip import get_spin_clip
    sc = get_spin_clip()
    if sc.active:
        return {"success": False, "error": "a spin clip is being recorded"}
    if sc.begin('spin', 'test', 'test', 0, test=True, exposure_us=exposure_us) is None:
        return {"success": False, "error": "could not start a clip"}
    await asyncio.sleep(0.5)
    sc.mark_watching()
    await asyncio.sleep(max(0.5, min(float(seconds), 10.0)))
    done = sc.end('test')
    await asyncio.sleep(2.0)
    return {"success": True, "folder": done and done.get('folder'), "exposure": sc.last_exposure}


@app.post("/debug/spin_replay")
async def debug_spin_replay(clip: str, root: str = "/data/eval/spin_v2", out: str = "/data/eval/spin_replay",
                            realtime: bool = True):
    """Run one saved spin clip through the spin judge (services/ai/spin_facing.py)
    and the real chip, as LIVE would. Only while the robot is idle. Judges no
    cue, gives no treat; writes facing.csv and spin.json under `out`."""
    import asyncio
    from pathlib import Path
    from services.ai.spin_facing import get_spin_facing, replay_clip
    from services.perception.detector import get_detector_service
    from core.state import get_state, SystemMode
    if get_state().get_mode() != SystemMode.IDLE:
        return {"success": False, "error": "only while idle"}
    sf, det = get_spin_facing(), get_detector_service()
    d = Path(root) / Path(clip).name
    if not (d / 'frames.csv').is_file():
        return {"success": False, "error": f"no clip {d}"}
    if sf._chip is None or getattr(det, 'ai', None) is None or not det.ai.model_loaded:
        return {"success": False, "error": "chip not available (asleep, or the model is missing)"}
    summary = await asyncio.to_thread(replay_clip, d, sf._chip.infer, Path(out),
                                      det.ai._run_combined_inference if realtime else None, realtime)
    return {"success": True, **summary}


@app.get("/camera/calibration")
async def get_camera_calibration():
    """Get current camera calibration settings"""
    try:
        from services.perception.detector import get_detector_service
        detector = get_detector_service()

        if not detector.camera_initialized or detector.camera is None:
            return {
                "success": False,
                "error": "Camera not initialized",
                "settings": None
            }

        # Get current controls from Picamera2
        try:
            metadata = detector.camera.capture_metadata()
            controls = {
                "awb_mode": metadata.get("AwbMode", "auto"),
                "exposure_time": metadata.get("ExposureTime", 0),
                "analogue_gain": metadata.get("AnalogueGain", 1.0),
                "digital_gain": metadata.get("DigitalGain", 1.0),
                "brightness": metadata.get("Brightness", 0.0),
                "contrast": metadata.get("Contrast", 1.0),
                "saturation": metadata.get("Saturation", 1.0),
                "sharpness": metadata.get("Sharpness", 1.0),
                "colour_gains": metadata.get("ColourGains", [1.0, 1.0]),
                "lux": metadata.get("Lux", 0),
                "colour_temperature": metadata.get("ColourTemperature", 0),
            }
            return {
                "success": True,
                "settings": controls,
                "raw_metadata": metadata
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to read camera metadata: {e}",
                "settings": None
            }

    except Exception as e:
        logger.error(f"Camera calibration read error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/camera/calibrate")
async def set_camera_calibration(request: Request):
    """Set camera calibration settings

    Accepts JSON with any of:
    - awb_mode: "auto", "incandescent", "tungsten", "fluorescent", "indoor", "daylight", "cloudy"
    - brightness: float (-1.0 to 1.0)
    - contrast: float (0.0 to 2.0)
    - saturation: float (0.0 to 2.0)
    - sharpness: float (0.0 to 2.0)
    - exposure_time: int (microseconds, 0 for auto)
    - analogue_gain: float (1.0 to 16.0)
    - save: bool (persist to robot config)
    """
    try:
        from services.perception.detector import get_detector_service
        detector = get_detector_service()

        if not detector.camera_initialized or detector.camera is None:
            raise HTTPException(status_code=400, detail="Camera not initialized")

        body = await request.json()
        controls = {}

        # AWB mode mapping
        awb_modes = {
            "auto": 0, "incandescent": 1, "tungsten": 2, "fluorescent": 3,
            "indoor": 4, "daylight": 5, "cloudy": 6, "custom": 7
        }

        if "awb_mode" in body:
            mode = body["awb_mode"].lower()
            if mode in awb_modes:
                controls["AwbMode"] = awb_modes[mode]
            else:
                raise HTTPException(status_code=400, detail=f"Invalid AWB mode: {mode}")

        # Direct controls
        if "brightness" in body:
            controls["Brightness"] = float(body["brightness"])
        if "contrast" in body:
            controls["Contrast"] = float(body["contrast"])
        if "saturation" in body:
            controls["Saturation"] = float(body["saturation"])
        if "sharpness" in body:
            controls["Sharpness"] = float(body["sharpness"])
        if "exposure_time" in body:
            controls["ExposureTime"] = int(body["exposure_time"])
        if "analogue_gain" in body:
            controls["AnalogueGain"] = float(body["analogue_gain"])
        if "awb_enable" in body:
            controls["AwbEnable"] = bool(body["awb_enable"])
        if "colour_gains" in body:
            cg = body["colour_gains"]
            controls["ColourGains"] = (float(cg[0]), float(cg[1]))

        if not controls:
            raise HTTPException(status_code=400, detail="No valid calibration settings provided")

        # Apply controls
        detector.camera.set_controls(controls)
        logger.info(f"Camera calibration applied: {controls}")

        # Optionally save to robot config
        if body.get("save", False):
            try:
                from config.config_loader import get_config
                import yaml

                config = get_config()
                profile_path = f"/home/morgan/dogbot/config/robot_profiles/{config.robot_id}.yaml"

                with open(profile_path, 'r') as f:
                    profile_data = yaml.safe_load(f)

                # Add/update camera calibration section
                if "camera" not in profile_data:
                    profile_data["camera"] = {}

                # Store human-readable values
                if "awb_mode" in body:
                    profile_data["camera"]["awb_mode"] = body["awb_mode"]
                if "brightness" in body:
                    profile_data["camera"]["brightness"] = body["brightness"]
                if "contrast" in body:
                    profile_data["camera"]["contrast"] = body["contrast"]
                if "saturation" in body:
                    profile_data["camera"]["saturation"] = body["saturation"]
                if "sharpness" in body:
                    profile_data["camera"]["sharpness"] = body["sharpness"]
                if "exposure_time" in body:
                    profile_data["camera"]["exposure_time"] = body["exposure_time"]
                if "analogue_gain" in body:
                    profile_data["camera"]["analogue_gain"] = body["analogue_gain"]
                if "awb_enable" in body:
                    profile_data["camera"]["awb_enable"] = body["awb_enable"]
                if "colour_gains" in body:
                    profile_data["camera"]["colour_gains"] = list(body["colour_gains"])

                with open(profile_path, 'w') as f:
                    yaml.dump(profile_data, f, default_flow_style=False)

                logger.info(f"Camera calibration saved to {profile_path}")
            except Exception as e:
                logger.warning(f"Failed to save calibration: {e}")
                return {
                    "success": True,
                    "applied": controls,
                    "saved": False,
                    "save_error": str(e)
                }

        return {
            "success": True,
            "applied": controls,
            "saved": body.get("save", False)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Camera calibration error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/camera/calibrate/auto")
async def auto_calibrate_camera():
    """Run auto-calibration sequence

    Takes multiple samples and sets optimal AWB/exposure based on current scene.
    """
    try:
        from services.perception.detector import get_detector_service
        detector = get_detector_service()

        if not detector.camera_initialized or detector.camera is None:
            raise HTTPException(status_code=400, detail="Camera not initialized")

        # Reset to auto mode first
        detector.camera.set_controls({
            "AwbEnable": True,
            "AeEnable": True,
        })

        # Wait for auto-adjustment to settle
        import time
        time.sleep(2.0)

        # Capture current auto-selected values
        metadata = detector.camera.capture_metadata()

        result = {
            "success": True,
            "auto_selected": {
                "exposure_time": metadata.get("ExposureTime"),
                "analogue_gain": metadata.get("AnalogueGain"),
                "colour_gains": metadata.get("ColourGains"),
                "colour_temperature": metadata.get("ColourTemperature"),
                "lux": metadata.get("Lux"),
            },
            "message": "Auto-calibration complete. Use /camera/calibration to view current settings."
        }

        logger.info(f"Camera auto-calibration: {result['auto_selected']}")
        return result

    except Exception as e:
        logger.error(f"Camera auto-calibration error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Camera Gimbal Calibration endpoints
@app.get("/camera/gimbal")
async def get_gimbal_calibration():
    """Get current gimbal servo limits and center positions"""
    try:
        pantilt_service = get_pantilt_service()
        return {
            "success": True,
            "settings": {
                "pan_min": pantilt_service.pan_limits[0],
                "pan_max": pantilt_service.pan_limits[1],
                "tilt_min": pantilt_service.tilt_limits[0],
                "tilt_max": pantilt_service.tilt_limits[1],
                "pan_center": pantilt_service.center_pan,
                "tilt_center": pantilt_service.center_tilt,
                "coach_pan_min": pantilt_service.COACH_PAN_LIMITS[0],
                "coach_pan_max": pantilt_service.COACH_PAN_LIMITS[1],
                "coach_tilt_min": pantilt_service.COACH_TILT_LIMITS[0],
                "coach_tilt_max": pantilt_service.COACH_TILT_LIMITS[1],
            },
            "current_position": {
                "pan": pantilt_service.current_pan,
                "tilt": pantilt_service.current_tilt,
            }
        }
    except Exception as e:
        logger.error(f"Gimbal calibration read error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/camera/gimbal/calibrate")
async def set_gimbal_calibration(request: Request):
    """Set gimbal servo limits and center positions

    Accepts JSON with any of:
    - pan_min, pan_max: int (full range limits)
    - tilt_min, tilt_max: int (full range limits)
    - pan_center, tilt_center: int (default center positions)
    - coach_pan_min, coach_pan_max: int (auto-tracking limits)
    - coach_tilt_min, coach_tilt_max: int (auto-tracking limits)
    - save: bool (persist to robot config)
    """
    try:
        pantilt_service = get_pantilt_service()
        body = await request.json()
        applied = {}

        # Apply limits
        if "pan_min" in body or "pan_max" in body:
            pan_min = body.get("pan_min", pantilt_service.pan_limits[0])
            pan_max = body.get("pan_max", pantilt_service.pan_limits[1])
            pantilt_service.pan_limits = (pan_min, pan_max)
            applied["pan_limits"] = pantilt_service.pan_limits

        if "tilt_min" in body or "tilt_max" in body:
            tilt_min = body.get("tilt_min", pantilt_service.tilt_limits[0])
            tilt_max = body.get("tilt_max", pantilt_service.tilt_limits[1])
            pantilt_service.tilt_limits = (tilt_min, tilt_max)
            applied["tilt_limits"] = pantilt_service.tilt_limits

        if "pan_center" in body:
            pantilt_service.center_pan = body["pan_center"]
            applied["pan_center"] = pantilt_service.center_pan

        if "tilt_center" in body:
            pantilt_service.center_tilt = body["tilt_center"]
            applied["tilt_center"] = pantilt_service.center_tilt

        if "coach_pan_min" in body or "coach_pan_max" in body:
            coach_pan_min = body.get("coach_pan_min", pantilt_service.COACH_PAN_LIMITS[0])
            coach_pan_max = body.get("coach_pan_max", pantilt_service.COACH_PAN_LIMITS[1])
            pantilt_service.COACH_PAN_LIMITS = (coach_pan_min, coach_pan_max)
            applied["coach_pan_limits"] = pantilt_service.COACH_PAN_LIMITS

        if "coach_tilt_min" in body or "coach_tilt_max" in body:
            coach_tilt_min = body.get("coach_tilt_min", pantilt_service.COACH_TILT_LIMITS[0])
            coach_tilt_max = body.get("coach_tilt_max", pantilt_service.COACH_TILT_LIMITS[1])
            pantilt_service.COACH_TILT_LIMITS = (coach_tilt_min, coach_tilt_max)
            applied["coach_tilt_limits"] = pantilt_service.COACH_TILT_LIMITS

        if not applied:
            raise HTTPException(status_code=400, detail="No valid gimbal settings provided")

        logger.info(f"Gimbal calibration applied: {applied}")

        # Optionally save to robot config
        if body.get("save", False):
            try:
                from config.config_loader import get_config
                import yaml

                config = get_config()
                profile_path = f"/home/morgan/dogbot/config/robot_profiles/{config.robot_id}.yaml"

                with open(profile_path, 'r') as f:
                    profile_data = yaml.safe_load(f)

                if "camera" not in profile_data:
                    profile_data["camera"] = {}

                # Update gimbal settings
                profile_data["camera"]["pan_min"] = pantilt_service.pan_limits[0]
                profile_data["camera"]["pan_max"] = pantilt_service.pan_limits[1]
                profile_data["camera"]["tilt_min"] = pantilt_service.tilt_limits[0]
                profile_data["camera"]["tilt_max"] = pantilt_service.tilt_limits[1]
                profile_data["camera"]["pan_center"] = pantilt_service.center_pan
                profile_data["camera"]["tilt_center"] = pantilt_service.center_tilt
                profile_data["camera"]["coach_pan_min"] = pantilt_service.COACH_PAN_LIMITS[0]
                profile_data["camera"]["coach_pan_max"] = pantilt_service.COACH_PAN_LIMITS[1]
                profile_data["camera"]["coach_tilt_min"] = pantilt_service.COACH_TILT_LIMITS[0]
                profile_data["camera"]["coach_tilt_max"] = pantilt_service.COACH_TILT_LIMITS[1]

                with open(profile_path, 'w') as f:
                    yaml.dump(profile_data, f, default_flow_style=False)

                logger.info(f"Gimbal calibration saved to {profile_path}")
            except Exception as e:
                logger.warning(f"Failed to save gimbal calibration: {e}")
                return {
                    "success": True,
                    "applied": applied,
                    "saved": False,
                    "save_error": str(e)
                }

        return {
            "success": True,
            "applied": applied,
            "saved": body.get("save", False)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Gimbal calibration error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Camera Pan/Tilt Control endpoints
@app.post("/camera/pantilt")
async def camera_pantilt(request: PanTiltRequest):
    """Control camera pan/tilt servos"""
    try:
        pantilt_service = get_pantilt_service()

        # Initialize if not already done
        if not pantilt_service.servo_initialized:
            if not pantilt_service.initialize():
                raise HTTPException(status_code=500, detail="Failed to initialize servos")

        # Honor the request's `smooth` field. Continuous gestures (joystick) want
        # smoothing to avoid jerky servos; discrete actions (center button) want an
        # immediate snap (smooth=False) so one press lands at the target.
        success = pantilt_service.move_camera(
            pan=request.pan,
            tilt=request.tilt,
            smooth=request.smooth
        )

        if success:
            return {
                "success": True,
                "pan": request.pan,
                "tilt": request.tilt,
                "current_position": {
                    "pan": pantilt_service.current_pan,
                    "tilt": pantilt_service.current_tilt
                }
            }
        else:
            raise HTTPException(status_code=500, detail="Servo movement failed")

    except Exception as e:
        logger.error(f"Pan/tilt control error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/camera/position")
async def get_camera_position():
    """Get current camera pan/tilt position"""
    try:
        pantilt_service = get_pantilt_service()
        position = pantilt_service.get_status().get("current_position")

        return {
            "success": True,
            "position": position
        }
    except Exception as e:
        logger.error(f"Get camera position error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/camera/center")
async def camera_center():
    """Center camera to default position"""
    try:
        pantilt_service = get_pantilt_service()
        pantilt_service.center_camera(reason="api_camera_center")

        return {
            "success": True,
            "message": "Camera centered",
            "position": pantilt_service.get_status().get("current_position")
        }
    except Exception as e:
        logger.error(f"Camera center error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class ManualCameraRequest(BaseModel):
    active: bool = True


@app.post("/camera/manual_control")
async def set_manual_camera_control(request: ManualCameraRequest):
    """Enable/disable manual camera control from app drive screen.

    When active, auto-tracking and scanning are suppressed so the app
    can control the camera via pantilt endpoints without interference.
    """
    try:
        pantilt_service = get_pantilt_service()
        pantilt_service.set_manual_camera(request.active)

        return {
            "success": True,
            "manual_camera_control": request.active,
            "message": f"Manual camera control {'enabled' if request.active else 'disabled'}"
        }
    except Exception as e:
        logger.error(f"Manual camera control error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Video Recording endpoints
# ============================================================================

@app.post("/video/record/highres")
async def record_high_res_video(duration: int = 15, resolution: str = "1080p",
                                 background_tasks: BackgroundTasks = None):
    """Record high-resolution video (pauses AI detection during recording)"""
    from services.media.video_recorder import get_video_recorder
    recorder = get_video_recorder()

    if recorder.recording:
        raise HTTPException(status_code=400, detail="Already recording")

    # Run in background since it blocks for duration seconds
    def _record():
        return recorder.record_high_res(duration=duration, resolution=resolution)

    if background_tasks:
        background_tasks.add_task(_record)
        return {"success": True, "message": f"Recording {resolution} for {duration}s (AI paused)"}

    result = recorder.record_high_res(duration=duration, resolution=resolution)
    if result.get("success"):
        return result
    raise HTTPException(status_code=500, detail=result.get("error", "Recording failed"))


@app.post("/video/record/start")
async def start_video_recording(filename_prefix: str = "recording"):
    """Start video recording with AI overlays"""
    try:
        from services.media.video_recorder import get_video_recorder
        recorder = get_video_recorder()
        result = recorder.start_recording(filename_prefix)

        if result.get("success"):
            return result
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Failed to start recording"))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video recording start error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/video/record/stop")
async def stop_video_recording():
    """Stop video recording and save file"""
    try:
        from services.media.video_recorder import get_video_recorder
        recorder = get_video_recorder()
        result = recorder.stop_recording()

        if result.get("success"):
            return result
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Failed to stop recording"))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video recording stop error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/video/record/status")
async def get_video_status():
    """Get current recording status"""
    try:
        from services.media.video_recorder import get_video_recorder
        recorder = get_video_recorder()
        return recorder.get_status()
    except Exception as e:
        logger.error(f"Video status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/video/recordings")
async def list_video_recordings():
    """List all saved video recordings"""
    try:
        from services.media.video_recorder import get_video_recorder
        recorder = get_video_recorder()
        recordings = recorder.list_recordings()
        return {
            "success": True,
            "recordings": recordings,
            "count": len(recordings)
        }
    except Exception as e:
        logger.error(f"Video list error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/video/download/{filename}")
async def download_video(filename: str):
    """Download a recorded video file"""
    from fastapi.responses import FileResponse
    import re
    # Sanitize filename — only allow safe characters
    if not re.match(r'^[\w\-\.]+\.mp4$', filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    import os
    # Legacy flat recordings dir (pre-spec clips)
    filepath = f"/home/morgan/dogbot/recordings/{filename}"
    if not os.path.exists(filepath):
        # Spec media tree: resolve the uuid7 basename via its media_asset row
        try:
            from core.data import get_wimz_store
            p = get_wimz_store().media_abs_path(filename)
            if p and p.exists():
                filepath = str(p)
        except Exception as e:
            logger.error(f"media_asset lookup failed for {filename}: {e}")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(filepath, media_type="video/mp4", filename=filename)


@app.post("/video/record/toggle")
async def toggle_video_recording(filename_prefix: str = "recording"):
    """Toggle video recording on/off"""
    try:
        from services.media.video_recorder import get_video_recorder
        recorder = get_video_recorder()
        result = recorder.toggle_recording(filename_prefix)
        return result
    except Exception as e:
        logger.error(f"Video toggle error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== WEBRTC STREAMING ENDPOINTS ==============

class WebRTCOfferRequest(BaseModel):
    """WebRTC SDP offer request"""
    session_id: str
    sdp: str

class WebRTCIceRequest(BaseModel):
    """WebRTC ICE candidate request"""
    session_id: str
    candidate: str
    sdpMid: Optional[str] = None
    sdpMLineIndex: Optional[int] = None


@app.get("/webrtc/status")
async def webrtc_status():
    """Get WebRTC service status"""
    try:
        from services.streaming.webrtc import get_webrtc_service
        webrtc = get_webrtc_service()
        return webrtc.get_status()
    except Exception as e:
        logger.error(f"WebRTC status error: {e}")
        return {
            "enabled": False,
            "error": str(e)
        }


@app.get("/debug/latency")
async def debug_latency():
    """Ping-pong latency measurement endpoint.

    The relay server and app can hit this to measure their RTT to the robot.
    Returns server timestamp for round-trip calculation.
    """
    return {
        "pong": True,
        "timestamp": time.time(),
        "device_id": socket.gethostname()
    }


# ---- bark clip listening page (relay brief 2026-12-28, N5) -----------------
# Only when the setting bark_clip_review_enabled is true (default false).
# Reads /data/media/bark_clips; a key press adds one line to labels.csv.

def _bark_review_enabled() -> bool:
    try:
        from core.store import get_store
        return str(get_store().get_setting('bark_clip_review_enabled') or '').lower() in ('true', '1', 'yes')
    except Exception:
        return False


def _bark_clip_dir():
    from core.audio import bark_check
    return bark_check.CLIP_DIR


_BARK_CLIPS_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Bark clips</title>
<style>
body{font:15px system-ui,sans-serif;margin:16px;background:#fafafa;color:#111}
table{border-collapse:collapse;width:100%}td,th{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}
tr.sel{background:#fff3b0}tr.B td.lab{color:#0a7a2f;font-weight:700}tr.N td.lab{color:#b00020;font-weight:700}
tr.U td.lab{color:#666;font-weight:700}button{font-size:15px;padding:2px 10px}#help{margin:0 0 12px}
</style></head><body>
<h2>Bark clips</h2>
<p id="help">Keys: <b>B</b> bark, <b>N</b> not bark, <b>U</b> unsure, arrow keys next / previous (the clip plays). __COUNT__ clips, newest first.</p>
<audio id="player"></audio>
<table><thead><tr><th>time (UTC)</th><th>mode</th><th>own noise</th><th>peak dB</th><th>bark score max</th>
<th>top other</th><th>today's verdict</th><th>play</th><th>your mark</th></tr></thead><tbody id="rows"></tbody></table>
<script>
const clips = __CLIPS__;
let sel = 0;
const rows = document.getElementById('rows'), player = document.getElementById('player');
function esc(v){return v===null||v===undefined?'':String(v).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
clips.forEach((c,i)=>{
  const tr=document.createElement('tr'); tr.id='r'+i; if(c.label) tr.className=c.label;
  tr.innerHTML='<td>'+esc(c.time)+'</td><td>'+esc(c.mode)+'</td><td>'+esc(c.own_noise)+'</td><td>'+esc(c.peak_db)+'</td><td>'+esc(c.bark_score_max)
    +'</td><td>'+esc(c.top_other_label)+'</td><td>'+(c.is_bark?'bark':'not bark')+'</td><td><button data-i="'+i+'">&#9654;</button></td><td class="lab">'+esc(c.label)+'</td>';
  tr.addEventListener('click',()=>{select(i,true);});
  rows.appendChild(tr);
});
function select(i,play){
  if(!clips.length) return;
  sel=Math.max(0,Math.min(clips.length-1,i));
  document.querySelectorAll('tr.sel').forEach(e=>e.classList.remove('sel'));
  const tr=document.getElementById('r'+sel); tr.classList.add('sel'); tr.scrollIntoView({block:'nearest'});
  if(play){player.src='/debug/bark-clips/audio/'+encodeURIComponent(clips[sel].file); player.play().catch(()=>{});}
}
async function mark(label){
  if(!clips.length) return;
  const c=clips[sel];
  const r=await fetch('/debug/bark-clips/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({file:c.file,label:label})});
  if(!r.ok){alert('not saved');return;}
  c.label=label; const tr=document.getElementById('r'+sel); tr.className='sel '+label; tr.querySelector('.lab').textContent=label;
  if(sel<clips.length-1) select(sel+1,true);
}
document.addEventListener('keydown',e=>{
  const k=e.key.toLowerCase();
  if(k==='b'||k==='n'||k==='u'){e.preventDefault();mark(k.toUpperCase());}
  else if(e.key==='ArrowDown'||e.key==='ArrowRight'){e.preventDefault();select(sel+1,true);}
  else if(e.key==='ArrowUp'||e.key==='ArrowLeft'){e.preventDefault();select(sel-1,true);}
});
select(0,false);
</script></body></html>"""


@app.get("/debug/bark-clips")
async def debug_bark_clips():
    """Listening page for the bark check's saved clips: newest first, play, mark B / N / U."""
    import csv as _csv
    import json as _json
    from fastapi.responses import HTMLResponse
    if not _bark_review_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    from core.audio import bark_check
    d = _bark_clip_dir()
    labels = {}
    try:
        with open(d / 'labels.csv', newline='') as f:
            for r in _csv.DictReader(f):
                labels[r['file']] = r['label']          # the newest mark of a clip is shown
    except OSError:
        pass
    clips = []
    for r in reversed(bark_check.read_records(d)):
        name = r.get('clip')
        if not name or not (d / name).is_file():
            continue
        clips.append({'file': name, 'time': str(r.get('time', ''))[:19].replace('T', ' '), 'mode': r.get('mode'),
                      'own_noise': r.get('own_noise'), 'peak_db': r.get('peak_db'),
                      'bark_score_max': r.get('bark_score_max'), 'top_other_label': r.get('top_other_label'),
                      'is_bark': bool(r.get('is_bark')), 'label': labels.get(name, '')})
        if len(clips) >= 1000:
            break
    page = _BARK_CLIPS_PAGE.replace('__COUNT__', str(len(clips))) \
        .replace('__CLIPS__', _json.dumps(clips).replace('</', '<\\/'))
    return HTMLResponse(page)


@app.get("/debug/bark-clips/audio/{name}")
async def debug_bark_clip_audio(name: str):
    import re as _re
    from fastapi.responses import FileResponse
    if not _bark_review_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    f = _bark_clip_dir() / name
    if not _re.fullmatch(r'[0-9A-Za-z_.\-]+\.wav', name) or not f.is_file():
        raise HTTPException(status_code=404, detail="no such clip")
    return FileResponse(str(f), media_type='audio/wav')


@app.post("/debug/bark-clips/label")
async def debug_bark_clip_label(body: Dict[str, Any]):
    """One key press on the listening page = one line in labels.csv (file,label,marked_at)."""
    import csv as _csv
    import re as _re
    from datetime import datetime as _dt, timezone as _tz
    if not _bark_review_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    name, label = str(body.get('file', '')), str(body.get('label', '')).upper()
    d = _bark_clip_dir()
    if label not in ('B', 'N', 'U') or not _re.fullmatch(r'[0-9A-Za-z_.\-]+\.wav', name) or not (d / name).is_file():
        raise HTTPException(status_code=400, detail="file must be a saved clip and label one of B, N, U")
    path = d / 'labels.csv'
    new = not path.exists()
    with open(path, 'a', newline='') as f:
        w = _csv.writer(f)
        if new:
            w.writerow(['file', 'label', 'marked_at'])
        w.writerow([name, label, _dt.now(_tz.utc).strftime('%Y-%m-%dT%H:%M:%SZ')])
    return {"success": True, "file": name, "label": label}


@app.get("/debug/ai-status")
async def debug_ai_status():
    """Get AI pipeline diagnostic status"""
    from services.perception.detector import get_detector_service
    detector = get_detector_service()

    hailo_status = "unknown"
    model_file = "unknown"
    if detector.ai:
        hailo_status = "active" if detector.ai_initialized else "failed"
        model_file = getattr(detector.ai, 'model_path', 'dogpose_14.hef')
        if hasattr(model_file, 'name'):
            model_file = model_file.name

    # Get current thresholds from behavior interpreter
    thresholds = {}
    try:
        interpreter = get_behavior_interpreter()
        thresholds = interpreter.get_confidence_thresholds()
    except Exception:
        pass

    return {
        "pipeline_running": detector.running and not detector._ai_paused,
        "fps": round(detector.current_fps, 1),
        "hailo_status": hailo_status,
        "last_detection": detector._last_detection_info or {"class": None, "confidence": 0, "timestamp": None},
        "current_thresholds": thresholds,
        "frames_processed_total": detector._frames_processed_total,
        "model_file": str(model_file),
        "failure_stats_60s": {
            "pipeline_errors": detector._cat_a_errors,
            "below_threshold": detector._cat_b_misses,
            "classification_fails": detector._cat_c_fails
        }
    }


@app.post("/debug/ai-thresholds")
async def debug_ai_thresholds(request: Request):
    """Hot-update AI confidence thresholds at runtime.
    Body: {"sit": 0.6, "lie": 0.65, ...}"""
    data = await request.json()
    interpreter = get_behavior_interpreter()
    updated = {}

    for behavior, threshold in data.items():
        try:
            old_val = interpreter.get_confidence_threshold(behavior)
            interpreter.set_confidence_threshold(behavior, float(threshold))
            logger.info(f"[AI] Threshold updated: {behavior}_confidence {old_val} → {threshold}")
            updated[behavior] = {"old": old_val, "new": float(threshold)}
        except Exception as e:
            updated[behavior] = {"error": str(e)}

    return {"success": True, "updated": updated}


@app.post("/debug/ptt-test")
async def debug_ptt_test():
    """Play a test tone through the same audio path PTT uses.
    Isolates hardware from network issues."""
    import subprocess
    from pathlib import Path

    logger.info("[PTT] Debug test tone requested")
    test_file = Path("/tmp/wimz_ptt/ptt_test_tone.wav")
    test_file.parent.mkdir(parents=True, exist_ok=True)

    # Generate a short 440Hz beep
    try:
        try:
            subprocess.run(
                ['sox', '-n', str(test_file), 'synth', '0.5', 'sine', '440'],
                capture_output=True, timeout=5, check=True
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            subprocess.run([
                'ffmpeg', '-y', '-f', 'lavfi',
                '-i', 'sine=frequency=440:duration=0.5',
                str(test_file)
            ], capture_output=True, timeout=5, check=True)
    except Exception as e:
        logger.error(f"[PTT] Test tone generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Could not generate test tone: {e}")

    # Play through USBAudio (same path as PTT)
    usb_audio = get_usb_audio_service()
    result = usb_audio.play_file(str(test_file))
    logger.info(f"[PTT] Test tone result: {result}")

    if result.get('success'):
        return {"success": True, "message": "Test tone playing through USB audio (PTT path)"}
    else:
        raise HTTPException(status_code=500, detail=result.get('error', 'Playback failed'))


@app.post("/webrtc/offer")
async def webrtc_offer(request: WebRTCOfferRequest):
    """
    Handle WebRTC SDP offer and return answer

    Client sends offer, server returns answer for peer connection
    """
    try:
        from services.streaming.webrtc import get_webrtc_service
        webrtc = get_webrtc_service()

        answer_sdp = await webrtc.handle_offer(
            session_id=request.session_id,
            sdp=request.sdp
        )

        return {
            "success": True,
            "session_id": request.session_id,
            "sdp": answer_sdp,
            "type": "answer"
        }
    except Exception as e:
        logger.error(f"WebRTC offer error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/webrtc/ice")
async def webrtc_ice(request: WebRTCIceRequest):
    """Add ICE candidate to WebRTC peer connection"""
    try:
        from services.streaming.webrtc import get_webrtc_service
        webrtc = get_webrtc_service()

        await webrtc.add_ice_candidate(
            session_id=request.session_id,
            candidate_dict={
                "candidate": request.candidate,
                "sdpMid": request.sdpMid,
                "sdpMLineIndex": request.sdpMLineIndex
            }
        )

        return {"success": True, "session_id": request.session_id}
    except Exception as e:
        logger.error(f"WebRTC ICE error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/webrtc/close/{session_id}")
async def webrtc_close(session_id: str):
    """Close WebRTC connection for a session"""
    try:
        from services.streaming.webrtc import get_webrtc_service
        webrtc = get_webrtc_service()

        await webrtc.close_connection(session_id)

        return {"success": True, "session_id": session_id, "message": "Connection closed"}
    except Exception as e:
        logger.error(f"WebRTC close error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/webrtc/{session_id}")
async def websocket_webrtc(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for WebRTC signaling

    Handles real-time SDP and ICE candidate exchange
    """
    await websocket.accept()
    logger.info(f"WebRTC WebSocket connected: {session_id}")

    try:
        from services.streaming.webrtc import get_webrtc_service
        webrtc = get_webrtc_service()

        # ICE candidate callback to send candidates to client
        async def send_ice_candidate(candidate):
            await websocket.send_json({
                "type": "ice",
                "session_id": session_id,
                "candidate": {
                    "candidate": candidate.candidate,
                    "sdpMid": candidate.sdpMid,
                    "sdpMLineIndex": candidate.sdpMLineIndex
                }
            })

        # Create peer connection with ICE callback
        await webrtc.create_peer_connection(session_id, on_ice_candidate=send_ice_candidate)

        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "offer":
                # Client sent offer, create answer
                sdp = data.get("sdp")
                answer_sdp = await webrtc.handle_offer(session_id, sdp)

                await websocket.send_json({
                    "type": "answer",
                    "session_id": session_id,
                    "sdp": answer_sdp
                })

            elif msg_type == "ice":
                # Client sent ICE candidate
                candidate_data = data.get("candidate", {})
                await webrtc.add_ice_candidate(session_id, candidate_data)

            elif msg_type == "close":
                # Client requested close
                await webrtc.close_connection(session_id)
                break

            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info(f"WebRTC WebSocket disconnected: {session_id}")
    except Exception as e:
        logger.error(f"WebRTC WebSocket error: {e}")
    finally:
        try:
            await webrtc.close_connection(session_id)
        except:
            pass


# USB Audio Control endpoints
@app.get("/audio/status")
async def get_audio_status():
    """Get USB audio status with current track info"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.get_status()

        # Include audio telemetry for app UI
        return {
            "success": True,
            "status": result.get("status", {}),
            "audio": result.get("audio", {
                "playing": False,
                "track": None,
                "looping": False
            })
        }
    except Exception as e:
        logger.error(f"Audio status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/audio/files")
async def get_audio_files():
    """Get list of available audio files"""
    try:
        # Get all AudioFiles class attributes
        files = {}
        for attr_name in dir(AudioFiles):
            if not attr_name.startswith('_'):
                filepath = getattr(AudioFiles, attr_name)
                if isinstance(filepath, str) and filepath.startswith('/'):
                    files[attr_name.lower()] = {
                        "name": attr_name,
                        "path": filepath,
                        "category": filepath.split('/')[1] if '/' in filepath else "unknown"
                    }

        return {
            "success": True,
            "files": files,
            "count": len(files)
        }
    except Exception as e:
        logger.error(f"Audio files listing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

_audio_controller = None

def get_audio_controller():
    """Get singleton audio controller"""
    global _audio_controller
    if _audio_controller is None:
        _audio_controller = AudioController()
    return _audio_controller

@app.post("/audio/play/file")
async def play_audio_file(request: AudioPlayRequest):
    """Play audio file by path using USB audio service"""
    try:
        usb_audio_service = get_usb_audio_service()
        result = usb_audio_service.play_file(request.filepath)

        return {
            "success": result.get("success", False),
            "filepath": request.filepath,
            "message": result.get("message", f"Playing {request.filepath}" if result.get("success") else "Failed to play file")
        }
    except Exception as e:
        logger.error(f"Audio play file error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/play/number")
async def play_audio_number(request: AudioNumberRequest):
    """Play audio file by number"""
    try:
        audio = get_audio_controller()
        success = audio.play_file_by_number(request.number)

        return {
            "success": success,
            "number": request.number,
            "message": f"Playing file #{request.number}" if success else "Failed to play file"
        }
    except Exception as e:
        logger.error(f"Audio play number error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/play/sound")
async def play_audio_sound(request: AudioSoundRequest):
    """Play audio by sound name (from AudioFiles)"""
    try:
        audio = get_audio_controller()
        success = audio.play_sound(request.sound_name)

        return {
            "success": success,
            "sound_name": request.sound_name,
            "message": f"Playing {request.sound_name}" if success else f"Unknown sound: {request.sound_name}"
        }
    except Exception as e:
        logger.error(f"Audio play sound error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/audio/volume")
async def get_audio_volume():
    """Get current system volume (0-100) -- the real persisted value, so the
    app can display actual state instead of its cached guess."""
    try:
        from services.media.volume_manager import get_volume_manager
        state = get_volume_manager().get_state()
        return {
            "success": True,
            "volume": state["volume"],
            "state_file": state["state_file"],
        }
    except Exception as e:
        logger.error(f"Get audio volume error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/volume")
async def set_audio_volume(request: AudioVolumeRequest):
    """Set USB audio volume (0-100). Persists across reboots via VolumeManager."""
    try:
        if not 0 <= request.volume <= 100:
            raise HTTPException(status_code=400, detail="Volume must be between 0 and 100")

        from services.media.volume_manager import get_volume_manager
        success = get_volume_manager().set_volume(request.volume)

        return {
            "success": success,
            "volume": request.volume,
            "message": f"Volume set to {request.volume}" if success else "Failed to set volume"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audio volume error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/pause")
async def pause_audio():
    """Pause/resume audio playback"""
    try:
        audio = get_audio_controller()
        success = audio.play_pause_toggle()

        return {
            "success": success,
            "message": "Audio pause/resume toggled" if success else "Failed to toggle pause"
        }
    except Exception as e:
        logger.error(f"Audio pause error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/toggle")
async def toggle_audio():
    """Toggle audio playback - play current song if stopped, stop if playing"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.toggle()
        return result
    except Exception as e:
        logger.error(f"Audio toggle error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/loop")
async def set_audio_loop(request: Dict[str, Any]):
    """Set music loop mode: {"mode": "off" | "one" | "all"}.

    'off' = song plays once and stops (legacy), 'one' = repeat current song,
    'all' = auto-advance through the playlist. App Loop button target.
    """
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.set_loop_mode(request.get('mode', ''))
        if not result.get('success'):
            raise HTTPException(status_code=400,
                                detail=result.get('error', 'Invalid loop mode'))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audio loop error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/next")
async def next_audio():
    """Next track in playlist (auto-plays)"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.play_next()

        return {
            "success": result.get("success", False),
            "track": result.get("track_name"),
            "track_index": result.get("track_index"),
            "playing": True if result.get("success") else False,
            "message": f"Playing: {result.get('track_name')}" if result.get("success") else result.get("error", "Failed to play next")
        }
    except Exception as e:
        logger.error(f"Audio next error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/previous")
async def previous_audio():
    """Previous track in playlist (auto-plays)"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.play_previous()

        return {
            "success": result.get("success", False),
            "track": result.get("track_name"),
            "track_index": result.get("track_index"),
            "playing": True if result.get("success") else False,
            "message": f"Playing: {result.get('track_name')}" if result.get("success") else result.get("error", "Failed to play previous")
        }
    except Exception as e:
        logger.error(f"Audio previous error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/audio/playlist")
async def get_audio_playlist():
    """Get current audio playlist"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.get_playlist()
        return result
    except Exception as e:
        logger.error(f"Audio playlist error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/audio/playlist/refresh")
async def refresh_audio_playlist():
    """Refresh audio playlist from songs folder"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.refresh_playlist()
        return result
    except Exception as e:
        logger.error(f"Audio playlist refresh error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/music/list")
async def list_music():
    """List all songs (system + user uploaded)"""
    try:
        usb_audio = get_usb_audio_service()
        return usb_audio.list_songs()
    except Exception as e:
        logger.error(f"Music list error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class SongUploadRequest(BaseModel):
    filename: str  # e.g., "my_song.mp3"
    data: str      # base64-encoded audio data


@app.post("/music/upload")
async def upload_song(request: SongUploadRequest):
    """Upload a song to default songs folder"""
    import base64
    import re

    try:
        # Validate filename (alphanumeric, dashes, underscores, dots only)
        if not re.match(r'^[\w\-. ]+\.(mp3|wav|ogg)$', request.filename, re.IGNORECASE):
            raise HTTPException(status_code=400, detail="Invalid filename. Use alphanumeric with .mp3/.wav/.ogg extension")

        # Save to default songs folder (available to all dogs)
        songs_path = "/home/morgan/dogbot/VOICEMP3/songs/default"
        os.makedirs(songs_path, exist_ok=True)

        filepath = os.path.join(songs_path, request.filename)
        logger.info(f"Saving song to: {filepath}")

        # Decode and save
        audio_data = base64.b64decode(request.data)
        with open(filepath, 'wb') as f:
            f.write(audio_data)

        # Refresh playlist to include new song
        usb_audio = get_usb_audio_service()
        usb_audio.refresh_playlist()

        return {
            "success": True,
            "filename": request.filename,
            "path": f"default/{request.filename}",
            "size_bytes": len(audio_data),
            "message": f"Song '{request.filename}' uploaded"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Song upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/music/user/{filename}")
async def delete_user_song(filename: str):
    """Delete a user-uploaded song"""
    try:
        filepath = os.path.join("/home/morgan/dogbot/VOICEMP3/songs/user", filename)
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail=f"Song not found: {filename}")

        os.remove(filepath)

        # Refresh playlist
        usb_audio = get_usb_audio_service()
        usb_audio.refresh_playlist()

        return {
            "success": True,
            "filename": filename,
            "message": f"Song '{filename}' deleted"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Song delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/music/song/{filename}")
async def delete_song(filename: str, dog_id: Optional[str] = None):
    """Delete a song from default or dog-specific folder

    Args:
        filename: The song filename to delete
        dog_id: Optional dog ID - if provided, looks in /songs/{dog_id}/ first
    """
    try:
        songs_base = "/home/morgan/dogbot/VOICEMP3/songs"
        filepath = None

        # Try dog-specific folder first
        if dog_id:
            dog_path = os.path.join(songs_base, dog_id, filename)
            if os.path.exists(dog_path):
                filepath = dog_path

        # Fall back to default folder
        if not filepath:
            default_path = os.path.join(songs_base, "default", filename)
            if os.path.exists(default_path):
                filepath = default_path

        if not filepath:
            raise HTTPException(status_code=404, detail=f"Song not found: {filename}")

        os.remove(filepath)

        # Refresh playlist to remove from rotation
        usb_audio = get_usb_audio_service()
        usb_audio.refresh_playlist()

        return {
            "success": True,
            "filename": filename,
            "message": f"Song '{filename}' deleted"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Song delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Legacy relay endpoints - USB audio only now (no relay switching needed)
@app.post("/audio/relay/pi")
async def switch_to_pi_audio():
    """Legacy endpoint - USB audio is always active"""
    return {
        "success": True,
        "audio_path": "USB Audio",
        "message": "USB audio is the only audio source"
    }

@app.get("/audio/relay/status")
async def get_relay_status():
    """Get audio status - USB audio only"""
    return {
        "success": True,
        "relay_status": {"mode": "usb_audio", "active": True}
    }

@app.post("/audio/test")
async def test_audio_system():
    """Test USB audio system"""
    try:
        audio = get_audio_controller()
        success = audio.test_relay_switching()

        return {
            "success": success,
            "message": "Audio system test completed" if success else "Audio system test failed"
        }
    except Exception as e:
        logger.error(f"Audio test error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Voice Command endpoints
@app.get("/ VOICEMP3/status")
async def get_voices_status():
    """Get voice manager status"""
    try:
        from services.media.voice_manager import get_voice_manager
        voice_manager = get_voice_manager()
        return voice_manager.get_status()
    except Exception as e:
        logger.error(f"Voice status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ VOICEMP3/{dog_id}")
async def list_dog_voices(dog_id: str):
    """List custom voices for a specific dog"""
    try:
        from services.media.voice_manager import get_voice_manager
        voice_manager = get_voice_manager()
        return voice_manager.list_voices(dog_id)
    except Exception as e:
        logger.error(f"List voices error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/voices")
async def list_all_voices():
    """List all dogs' custom voices"""
    try:
        from services.media.voice_manager import get_voice_manager
        voice_manager = get_voice_manager()
        return voice_manager.get_all_dogs_voices()
    except Exception as e:
        logger.error(f"List all voices error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class VoiceUploadRequest(BaseModel):
    name: str  # Command name (e.g., "sit", "down")
    dog_id: str = "default"  # Dog identifier (defaults to "default" if not provided)
    data: str  # Base64 encoded audio data


@app.post("/voices/upload")
async def upload_voice(request: VoiceUploadRequest):
    """Upload a custom voice recording"""
    try:
        from services.media.voice_manager import get_voice_manager
        voice_manager = get_voice_manager()
        result = voice_manager.save_voice_base64(request.dog_id, request.name, request.data)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Voice upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/voices/{dog_id}/{command}")
async def delete_voice(dog_id: str, command: str):
    """Delete a custom voice recording"""
    try:
        from services.media.voice_manager import get_voice_manager
        voice_manager = get_voice_manager()
        result = voice_manager.delete_voice(dog_id, command)
        if not result.get("success"):
            raise HTTPException(status_code=404, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Voice delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/dogs/{dog_id}")
async def delete_dog_resources(dog_id: str):
    """Delete all robot-side resources for a dog

    Called when a dog is deleted from the system.
    Cleans up:
    - Custom voice recordings (VOICEMP3/talks/dog_{id}/)
    """
    try:
        from services.media.voice_manager import get_voice_manager
        voice_manager = get_voice_manager()
        result = voice_manager.delete_dog_voices(dog_id)
        if not result.get("success"):
            raise HTTPException(status_code=500, detail=result.get("error"))
        logger.info(f"Dog resources deleted: {dog_id} ({result.get('files_deleted', 0)} files)")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dog delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class PlayCommandRequest(BaseModel):
    command: str  # Command name (e.g., "sit", "good_dog")
    dog_id: Optional[str] = None  # Dog ID for custom voice lookup


@app.post("/audio/play_command")
async def play_voice_command(request: PlayCommandRequest):
    """Play a voice command, using custom voice if available"""
    try:
        usb_audio = get_usb_audio_service()
        result = usb_audio.play_command(request.command, dog_id=request.dog_id)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Play command error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Push-to-Talk (PTT) endpoints
@app.get("/ptt/status")
async def get_ptt_status():
    """Get push-to-talk service status"""
    try:
        from services.media.push_to_talk import get_push_to_talk_service
        ptt_service = get_push_to_talk_service()
        return ptt_service.get_status()
    except Exception as e:
        logger.error(f"PTT status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ptt/test/mic")
async def test_ptt_microphone():
    """Test microphone by recording a 1-second clip"""
    try:
        from services.media.push_to_talk import get_push_to_talk_service
        ptt_service = get_push_to_talk_service()
        result = ptt_service.test_microphone(duration=1.0)
        if not result.get("success"):
            raise HTTPException(status_code=500, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"PTT mic test error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ptt/test/speaker")
async def test_ptt_speaker():
    """Test speaker by playing a beep"""
    try:
        from services.media.push_to_talk import get_push_to_talk_service
        ptt_service = get_push_to_talk_service()
        result = ptt_service.test_speaker()
        if not result.get("success"):
            raise HTTPException(status_code=500, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"PTT speaker test error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class PTTRecordRequest(BaseModel):
    duration: float = 5.0  # Recording duration in seconds (max 10)
    format: str = "aac"  # Output format: aac, mp3, opus


@app.post("/ptt/record")
async def ptt_record(request: PTTRecordRequest):
    """Record audio from microphone and return base64 encoded data"""
    try:
        from services.media.push_to_talk import get_push_to_talk_service
        ptt_service = get_push_to_talk_service()
        result = ptt_service.record_audio(duration=request.duration, format=request.format)
        if not result.get("success"):
            raise HTTPException(status_code=500, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"PTT record error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class PTTPlayRequest(BaseModel):
    data: str  # Base64 encoded audio data
    format: str = "aac"  # Audio format: aac, mp3, wav, opus


@app.post("/ptt/play")
async def ptt_play(request: PTTPlayRequest):
    """Play base64 encoded audio through speaker"""
    try:
        from services.media.push_to_talk import get_push_to_talk_service
        ptt_service = get_push_to_talk_service()
        result = ptt_service.play_audio_base64(request.data, request.format)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"PTT play error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class PTTCaptureRequest(BaseModel):
    duration: float = 5.0  # Capture duration in seconds (1-10)


@app.post("/ptt/capture")
async def ptt_capture(request: PTTCaptureRequest):
    """Capture audio from USB mic for tap-to-listen (returns WAV base64)"""
    try:
        if request.duration < 1 or request.duration > 10:
            raise HTTPException(status_code=400, detail="Duration must be 1-10 seconds")

        from services.media.push_to_talk import get_push_to_talk_service
        ptt_service = get_push_to_talk_service()
        result = ptt_service.capture_audio(duration=request.duration)
        if not result.get("success"):
            raise HTTPException(status_code=500, detail=result.get("error"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"PTT capture error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# LED Control endpoints
@app.get("/leds/status")
async def get_led_status():
    """Get LED system status"""
    try:
        # Use LED service instead of dummy controller
        from services.media.led import get_led_service
        led_service = get_led_service()
        if led_service.led_initialized and led_service.led:
            status = led_service.led.get_status()
        else:
            status = {"error": "LED service not initialized"}
        return {
            "success": True,
            "status": status
        }
    except Exception as e:
        logger.error(f"LED status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/leds/colors")
async def get_available_colors():
    """Get list of available LED colors"""
    try:
        # Standard colors available in the system
        colors = {
            'off': (0, 0, 0),
            'red': (255, 0, 0),
            'green': (0, 255, 0),
            'blue': (0, 0, 255),
            'yellow': (255, 255, 0),
            'purple': (128, 0, 128),
            'cyan': (0, 255, 255),
            'white': (255, 255, 255),
            'orange': (255, 165, 0),
            'pink': (255, 192, 203),
            'dim_white': (30, 30, 30),
            'warm_white': (255, 180, 120)
        }

        return {
            "success": True,
            "colors": colors,
            "count": len(colors)
        }
    except Exception as e:
        logger.error(f"LED colors error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/leds/modes")
async def get_led_modes():
    """Get available LED modes"""
    try:
        modes = [mode.value for mode in LEDMode]
        return {
            "success": True,
            "modes": modes,
            "count": len(modes)
        }
    except Exception as e:
        logger.error(f"LED modes error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/color")
async def set_led_color(request: LEDColorRequest):
    """Set LED to solid color"""
    try:
        leds = get_led_controller()
        success = leds.set_solid_color(request.color)

        return {
            "success": success,
            "color": request.color,
            "message": f"LEDs set to {request.color}" if success else f"Failed to set color {request.color}"
        }
    except Exception as e:
        logger.error(f"LED color error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/custom_color")
async def set_led_custom_color(request: LEDCustomColorRequest):
    """Set LED to custom RGB color"""
    try:
        if not all(0 <= val <= 255 for val in [request.red, request.green, request.blue]):
            raise HTTPException(status_code=400, detail="RGB values must be between 0 and 255")

        leds = get_led_controller()
        color_tuple = (request.red, request.green, request.blue)
        success = leds.set_solid_color(color_tuple)

        return {
            "success": success,
            "color": f"rgb({request.red}, {request.green}, {request.blue})",
            "rgb": color_tuple,
            "message": f"LEDs set to custom color" if success else "Failed to set custom color"
        }
    except Exception as e:
        logger.error(f"LED custom color error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/brightness")
async def set_led_brightness(request: LEDBrightnessRequest):
    """Set LED brightness (0.1 to 1.0)"""
    try:
        if not 0.1 <= request.brightness <= 1.0:
            raise HTTPException(status_code=400, detail="Brightness must be between 0.1 and 1.0")

        leds = get_led_controller()
        success = leds.set_neopixel_brightness(request.brightness)

        return {
            "success": success,
            "brightness": request.brightness,
            "message": f"Brightness set to {request.brightness}" if success else "Failed to set brightness"
        }
    except Exception as e:
        logger.error(f"LED brightness error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/mode")
async def set_led_mode(request: LEDModeRequest):
    """Set LED mode (with animations)"""
    try:
        # Validate mode
        valid_modes = [mode.value for mode in LEDMode]
        if request.mode not in valid_modes:
            raise HTTPException(status_code=400, detail=f"Invalid mode. Valid modes: {valid_modes}")

        # Drive the LED *service*, not the raw controller. The service runs a
        # pattern thread that re-sends its frame every 0.3s (a backstop against
        # motor-PWM glitching the strip), so writing pixels directly here was a
        # second writer that the running pattern overwrote within a second —
        # operator LED changes from the Xbox/app never stuck.
        from services.media.led import get_led_service
        led_service = get_led_service()
        led_mode = LEDMode(request.mode)
        # manual_override: hold the operator's choice against automatic mode
        # transitions for 30s.
        led_service.set_mode(led_mode, manual_override=True)

        return {
            "success": True,
            "mode": request.mode,
            "message": f"LED mode set to {request.mode}"
        }
    except Exception as e:
        logger.error(f"LED mode error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/animation")
async def start_led_animation(request: LEDAnimationRequest):
    """Start custom LED animation"""
    try:
        leds = get_led_controller()

        # Map animation names to methods
        animations = {
            'spinning_dot': leds.spinning_dot,
            'pulse_color': leds.pulse_color,
            'rainbow_cycle': leds.rainbow_cycle
        }

        if request.animation not in animations:
            raise HTTPException(status_code=400, detail=f"Invalid animation. Available: {list(animations.keys())}")

        # Start the animation with parameters
        if request.animation == 'spinning_dot':
            leds.start_animation(animations[request.animation], request.color, request.delay)
        elif request.animation == 'pulse_color':
            leds.start_animation(animations[request.animation], request.color, request.steps, request.delay)
        elif request.animation == 'rainbow_cycle':
            leds.start_animation(animations[request.animation], request.delay)

        return {
            "success": True,
            "animation": request.animation,
            "color": request.color,
            "delay": request.delay,
            "steps": request.steps if request.animation == 'pulse_color' else None,
            "message": f"Started {request.animation} animation"
        }
    except Exception as e:
        logger.error(f"LED animation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/stop")
async def stop_led_animation():
    """Stop all LED animations"""
    try:
        leds = get_led_controller()
        leds.stop_animation()

        return {
            "success": True,
            "message": "LED animations stopped"
        }
    except Exception as e:
        logger.error(f"LED stop error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/blue/on")
async def blue_led_on():
    """Turn blue LED on"""
    logger.debug("Blue LED ON API called")
    try:
        leds = get_led_controller()
        success = leds.blue_on()
        logger.debug(f"Blue LED ON result: {success}")

        return {
            "success": success,
            "message": "Blue LED turned on" if success else "Failed to turn blue LED on"
        }
    except Exception as e:
        logger.error(f"Blue LED on error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/blue/off")
async def blue_led_off():
    """Turn blue LED off"""
    try:
        leds = get_led_controller()
        success = leds.blue_off()
        logger.debug(f"Blue LED OFF result: {success}")

        return {
            "success": success,
            "message": "Blue LED turned off" if success else "Failed to turn blue LED off"
        }
    except Exception as e:
        logger.error(f"Blue LED off error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/leds/off")
async def turn_leds_off():
    """Turn all LEDs off"""
    try:
        leds = get_led_controller()
        leds.set_mode(LEDMode.OFF)

        return {
            "success": True,
            "message": "All LEDs turned off"
        }
    except Exception as e:
        logger.error(f"LEDs off error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class MoodLedRequest(BaseModel):
    """Request model for mood LED control"""
    action: str  # on, off, toggle


@app.post("/mood_led")
async def mood_led_control(request: MoodLedRequest):
    """
    Control the blue LED tube (mood light) separately from NeoPixels.
    Actions: on, off, toggle
    """
    try:
        leds = get_led_controller()
        action = request.action.lower()

        if action == "on":
            success = leds.blue_on()
            state = "on"
        elif action == "off":
            success = leds.blue_off()
            state = "off"
        elif action == "toggle":
            # Toggle based on current state
            if leds.blue_is_on:
                success = leds.blue_off()
                state = "off"
            else:
                success = leds.blue_on()
                state = "on"
        else:
            raise HTTPException(status_code=400, detail=f"Invalid action: {action}. Use on/off/toggle")

        return {
            "success": success,
            "state": state,
            "message": f"Mood LED {state}" if success else f"Failed to turn mood LED {action}"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Mood LED control error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Emergency endpoints
@app.post("/emergency/stop")
async def emergency_stop():
    """Trigger emergency stop"""
    state = get_state()
    state.set_emergency("API emergency stop")

    # Also stop manual control
    try:
        from services.motion.motor import get_motor_service
        motor_service = get_motor_service()
        motor_service.emergency_stop()
    except:
        pass

    return {
        "success": True,
        "message": "Emergency stop triggered"
    }

@app.post("/emergency/clear")
async def clear_emergency():
    """Clear emergency state"""
    state = get_state()
    state.clear_emergency()

    return {
        "success": True,
        "message": "Emergency cleared"
    }

# Bark Detection endpoints
@app.get("/bark/status")
async def get_bark_status():
    """Get bark detection status and statistics"""
    try:
        from services.perception.bark_detector import get_bark_detector_service
        bark_detector = get_bark_detector_service()
        return bark_detector.get_status()
    except Exception as e:
        logger.error(f"Failed to get bark detector status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/bark/enable")
async def enable_bark_detection():
    """Enable bark detection"""
    try:
        from services.perception.bark_detector import get_bark_detector_service
        bark_detector = get_bark_detector_service()
        bark_detector.set_enabled(True)
        return {"success": True, "message": "Bark detection enabled"}
    except Exception as e:
        logger.error(f"Failed to enable bark detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/bark/disable")
async def disable_bark_detection():
    """Disable bark detection"""
    try:
        from services.perception.bark_detector import get_bark_detector_service
        bark_detector = get_bark_detector_service()
        bark_detector.set_enabled(False)
        return {"success": True, "message": "Bark detection disabled"}
    except Exception as e:
        logger.error(f"Failed to disable bark detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class BarkThresholdRequest(BaseModel):
    threshold: float  # 0.0 to 1.0

@app.post("/bark/threshold")
async def set_bark_threshold(request: BarkThresholdRequest):
    """Set bark detection confidence threshold"""
    try:
        from services.perception.bark_detector import get_bark_detector_service
        bark_detector = get_bark_detector_service()
        bark_detector.set_confidence_threshold(request.threshold)
        return {"success": True, "threshold": request.threshold}
    except Exception as e:
        logger.error(f"Failed to set bark threshold: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class BarkEmotionsRequest(BaseModel):
    emotions: List[str]  # List of emotion names

@app.post("/bark/reward_emotions")
async def set_reward_emotions(request: BarkEmotionsRequest):
    """Set which bark emotions trigger rewards"""
    try:
        from services.perception.bark_detector import get_bark_detector_service
        bark_detector = get_bark_detector_service()
        bark_detector.set_reward_emotions(request.emotions)
        return {"success": True, "reward_emotions": request.emotions}
    except Exception as e:
        logger.error(f"Failed to set reward emotions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/bark/reset_stats")
async def reset_bark_statistics():
    """Reset bark detection statistics"""
    try:
        from services.perception.bark_detector import get_bark_detector_service
        bark_detector = get_bark_detector_service()
        bark_detector.reset_statistics()
        return {"success": True, "message": "Bark statistics reset"}
    except Exception as e:
        logger.error(f"Failed to reset bark statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# WebSocket for real-time control (iPhone app)
@app.websocket("/ws/control")
async def websocket_control(websocket: WebSocket):
    """WebSocket endpoint for real-time robot control from iPhone app"""
    await websocket.accept()
    pantilt_service = None

    try:
        # Get services
        from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource
        pantilt_service = get_pantilt_service()

        logger.info("WebSocket control connection established")

        while True:
            # Receive control commands
            data = await websocket.receive_json()

            command = data.get("command")

            if command == "motor":
                # Motor control via motor bus
                left = data.get("left", 0)
                right = data.get("right", 0)
                motor_bus = get_motor_bus()
                if motor_bus and motor_bus.running:
                    cmd = create_motor_command(left, right, CommandSource.API)
                    motor_bus.send_command(cmd)

                await websocket.send_json({
                    "type": "motor_ack",
                    "left": left,
                    "right": right
                })

            elif command == "joystick":
                # Virtual joystick
                x = data.get("x", 0)
                y = data.get("y", 0)

                # Convert to motor speeds
                left = int((y + x) * 100)
                right = int((y - x) * 100)
                left = max(-100, min(100, left))
                right = max(-100, min(100, right))

                motor_bus = get_motor_bus()
                if motor_bus and motor_bus.running:
                    cmd = create_motor_command(left, right, CommandSource.API)
                    motor_bus.send_command(cmd)

                await websocket.send_json({
                    "type": "joystick_ack",
                    "motors": {"left": left, "right": right}
                })

            elif command == "camera":
                # Camera pan/tilt
                pan = data.get("pan")
                tilt = data.get("tilt")

                # move_camera() applies the per-robot yaml limits; pass only the
                # axes provided so a partial command keeps the other axis put.
                if pan is not None or tilt is not None:
                    pantilt_service.move_camera(pan=pan, tilt=tilt)

                await websocket.send_json({
                    "type": "camera_ack",
                    "position": pantilt_service.get_status().get("current_position")
                })

            elif command == "stop":
                # Emergency stop
                motor_service.emergency_stop()
                await websocket.send_json({
                    "type": "stop_ack",
                    "message": "Motors stopped"
                })

            elif command == "treat":
                # Dispense treat. A second press while one is still running
                # cancels the retry ladder / anti-jam instead of queueing.
                dispenser = get_dispenser_service()
                if dispenser.is_dispensing:
                    dispenser.cancel_dispense()
                    await websocket.send_json({
                        "type": "treat_ack",
                        "message": "Dispense cancelled"
                    })
                else:
                    result = dispenser.dispense_treat(reason="websocket_command")
                    ack = {
                        "type": "treat_ack",
                        "message": "Treat dispensed"
                    }
                    if getattr(result, 'confirmed', None) is not None:
                        ack.update({"confirmed": result.confirmed,
                                    "treats_counted": result.treats_counted,
                                    "dispenser_state": result.dispenser_state})
                    await websocket.send_json(ack)

            elif command == "treat_unjam":
                # Anti-jam wiggle sequence
                dispenser = get_dispenser_service()
                success = dispenser.anti_jam_wiggle()
                await websocket.send_json({
                    "type": "unjam_ack",
                    "success": success,
                    "message": "Unjam complete" if success else "Unjam failed"
                })

            elif command == "treat_counter_set":
                dispenser = get_dispenser_service()
                count = int(data.get("count", 0))
                capacity = data.get("capacity")
                dispenser.set_treat_count(
                    count, int(capacity) if capacity is not None else None)
                await websocket.send_json({
                    "type": "treat_counter_ack",
                    "treats_given": dispenser.treats_given,
                    "treat_capacity": dispenser.treat_capacity,
                    "treats_loaded": dispenser.treats_loaded,
                    "treats_remaining": dispenser.treats_remaining
                })

            elif command == "treat_counter_reset":
                dispenser = get_dispenser_service()
                dispenser.reset_treat_counter()
                # Report the real post-reset values: reset zeroes treats_given
                # but KEEPS capacity, so remaining is capacity, not 0.
                await websocket.send_json({
                    "type": "treat_counter_ack",
                    "treats_given": dispenser.treats_given,
                    "treat_capacity": dispenser.treat_capacity,
                    "treats_loaded": dispenser.treats_loaded,
                    "treats_remaining": dispenser.treats_remaining
                })

            elif command == "ping":
                # Keep-alive ping
                await websocket.send_json({
                    "type": "pong",
                    "timestamp": data.get("timestamp")
                })

            else:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Unknown command: {command}"
                })

    except WebSocketDisconnect:
        logger.info("WebSocket control connection closed")
        if motor_service:
            motor_service.emergency_stop()
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })
        await websocket.close()


# WebSocket for local mode direct control (when connected to WIMZ hotspot)
@app.websocket("/ws/local")
async def websocket_local(websocket: WebSocket):
    """Local mode WebSocket — same handler as /ws.

    No separate code path. Same commands, same WebRTC, same everything.
    """
    ws_server = get_websocket_server()
    await ws_server.handle_websocket(websocket)


# System endpoints
@app.get("/system/status")
async def get_system_status():
    """Get comprehensive system status"""
    state = get_state()

    # Get status from all major components
    status = {
        "state": state.get_full_state(),
        "mode_fsm": get_mode_fsm().get_status(),
        "sequence_engine": get_sequence_engine().get_status(),
        "reward_logic": get_reward_logic().get_status()
    }

    # Add service status if available
    try:
        from services.perception.detector import get_detector_service
        from services.perception.bark_detector import get_bark_detector_service
        from services.motion.pan_tilt import get_pantilt_service
        from services.reward.dispenser import get_dispenser_service
        from services.media.usb_audio import get_usb_audio_service
        from services.media.led import get_led_service

        status["services"] = {
            "detector": get_detector_service().get_status(),
            "bark_detector": get_bark_detector_service().get_status(),
            "pantilt": get_pantilt_service().get_status(),
            "dispenser": get_dispenser_service().get_status(),
            "usb_audio": {"initialized": get_usb_audio_service().is_initialized, "volume": get_usb_audio_service().current_volume},
            "led": get_led_service().get_status()
        }

    except Exception as e:
        logger.warning(f"Could not get service status: {e}")
        status["services"] = {"error": str(e)}

    return status


@app.post("/system/local-mode")
async def enter_local_mode():
    """Switch to AP mode for direct local control.

    This disconnects from WiFi and creates a hotspot for direct phone→robot control.
    After calling this, connect to the WIMZ-XXXX hotspot and use the API at the hotspot IP
    """
    try:
        from services.network.wifi_manager import get_wifi_manager

        wifi = get_wifi_manager()
        logger.info(f"Switching to Local Mode (AP: {wifi.get_ap_ssid()})")

        # Clean AP (no captive-portal DNS hijack), 5GHz-first — the single
        # fleet SSID, same as every other AP scenario. Sticky (see
        # WiFiManager.raise_local_ap).
        if wifi.raise_local_ap(reason="local_mode"):
            return {
                "status": "switching",
                "message": f"Connect to {wifi.get_ap_ssid()} hotspot, then use app in Local Mode",
                **_local_ap_info(wifi),
            }
        return {"status": "error", "message": "Failed to start AP mode"}

    except Exception as e:
        logger.error(f"Local mode error: {e}")
        return {"status": "error", "message": str(e)}


def _local_ap_info(wifi) -> dict:
    return {
        "ssid": wifi.get_ap_ssid(),
        "password": wifi.AP_PASSWORD,
        "ip": wifi.HOTSPOT_IP,
        "api": f"http://{wifi.HOTSPOT_IP}:8000",
        "ws": f"ws://{wifi.HOTSPOT_IP}:8000/ws/local",
    }


@app.post("/system/sleep")
async def system_sleep():
    """Enter sleep mode (not a shutdown; the power latch is never touched)."""
    import asyncio
    from services.power.sleep_manager import get_sleep_manager
    return await asyncio.get_running_loop().run_in_executor(
        None, lambda: get_sleep_manager().sleep(source="api"))


@app.post("/system/wake")
async def system_wake():
    """Leave sleep mode; the result carries ready_s (measured wake time) and the health checks."""
    import asyncio
    from services.power.sleep_manager import get_sleep_manager
    return await asyncio.get_running_loop().run_in_executor(
        None, lambda: get_sleep_manager().wake(source="api"))


@app.get("/system/sleep/status")
async def system_sleep_status():
    """Sleep state plus the full step-by-step record of the last sleep and wake."""
    from services.power.sleep_manager import get_sleep_manager
    return get_sleep_manager().status()


@app.post("/system/network-cancel")
async def network_cancel():
    """Escape hatch: leave whatever WiFi we're on and raise the local AP.

    Triggered by the power-button long press (root watcher on localhost) when
    the robot is stuck on a network that "connected" but is unusable (captive
    portal, dead uplink, ...). Same result as Local Mode: sticky AP, app
    reaches the robot at the hotspot IP, can pair a controller or pick
    another WiFi from there. The saved profile is NOT touched.

    Responds immediately (202) and does the ~10-20 s bring-up in the
    background so the caller's short timeout can't turn into a re-trigger.
    """
    import threading
    from services.network.wifi_manager import get_wifi_manager

    wifi = get_wifi_manager()
    info = _local_ap_info(wifi)
    already = wifi.is_ap_mode()

    def _work():
        # LED cue first: it is the only feedback that works with the volume
        # down, and the only one that arrives while the button is still held
        # (the voice line waits for the hotspot, 10-20 s later).
        led = led_previous = None
        try:
            from services.media.led import get_led_service
            led = get_led_service()
            led_previous = led.begin_network_cancel()
        except Exception as e:
            led = None
            logger.debug(f"Network cancel LED cue failed: {e}")

        ok = False
        try:
            ok = wifi.raise_local_ap(reason="network_cancel")
            logger.warning(
                f"[LOCAL] Network cancel — AP {info['ssid']} "
                f"{'up' if ok else 'FAILED'}; left WiFi {wifi.cancelled_ssid or '(none)'}")
            if ok:
                try:
                    get_usb_audio_service().play_file("/wimz/ap_mode.mp3")
                except Exception as e:
                    logger.debug(f"AP announce audio failed: {e}")
        except Exception as e:
            logger.error(f"Network cancel error: {e}")

        if led is not None:
            try:
                led.end_network_cancel(ok, led_previous)
            except Exception as e:
                logger.debug(f"Network cancel LED finish failed: {e}")

    threading.Thread(target=_work, name="NetworkCancel", daemon=True).start()
    return JSONResponse(status_code=202, content={
        "status": "already_ap" if already else "switching",
        "message": f"Connect to {info['ssid']} hotspot, then use app in Local Mode",
        **info,
    })


@app.post("/system/cloud-mode")
async def enter_cloud_mode():
    """Switch back to client mode for cloud connection.

    This stops the hotspot and reconnects to the saved WiFi network.
    """
    try:
        from services.network.wifi_manager import get_wifi_manager

        wifi = get_wifi_manager()

        logger.info("Switching to Cloud Mode (stopping hotspot)")

        # Clear stickiness before teardown so the WiFi monitor can't race
        # back into the deliberate-AP hold while we reconnect.
        wifi.ap_deliberate = False
        wifi.clear_cancel_breadcrumb()

        # Stop hotspot (returns to client mode)
        wifi.stop_hotspot()

        # Try to reconnect to known networks
        connected = wifi.try_connect_known(timeout=30)

        if connected:
            status = wifi.get_connection_status()
            return {
                "status": "connected",
                "ssid": status.get('ssid'),
                "ip": status.get('ip_address'),
                "message": "Reconnected to WiFi, cloud mode active"
            }
        else:
            return {
                "status": "disconnected",
                "message": "Hotspot stopped but could not reconnect to WiFi"
            }

    except Exception as e:
        logger.error(f"Cloud mode error: {e}")
        return {"status": "error", "message": str(e)}


@app.get("/system/network-status")
async def get_network_status():
    """Get current network status — AP mode vs WiFi mode, with internet check."""
    try:
        from services.network.wifi_manager import get_wifi_manager

        wifi = get_wifi_manager()

        if wifi.is_ap_mode():
            ap_ssid = wifi.get_active_ap_ssid() or wifi.get_ap_ssid()
            return {
                "mode": "ap",
                "ssid": ap_ssid,
                "ip": wifi.HOTSPOT_IP,
                "internet": False,
                "cancelled_ssid": wifi.cancelled_ssid,
                "cancel_reason": wifi.cancel_reason,
            }

        status = wifi.get_connection_status()
        return {
            "mode": "wifi",
            "ssid": status.get('ssid'),
            "ip": status.get('ip_address'),
            "internet": wifi.check_internet(timeout=3),
            "signal": status.get('signal')
        }

    except Exception as e:
        logger.error(f"Network status error: {e}")
        return {"mode": "unknown", "ssid": None, "ip": None, "internet": False, "error": str(e)}


@app.post("/system/shutdown")
async def system_shutdown():
    """Gracefully shutdown the Raspberry Pi.

    Plays shutdown announcement, stops all motors, then powers off.
    Used by app Settings page for safe power-off.
    """
    import subprocess
    import asyncio

    try:
        # Stop motors first
        try:
            from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource
            motor_bus = get_motor_bus()
            if motor_bus:
                cmd = create_motor_command(0, 0, CommandSource.SYSTEM)
                motor_bus.send_command(cmd)
        except Exception as e:
            logger.warning(f"Motor stop during shutdown: {e}")

        # Play shutdown announcement
        try:
            from services.media.usb_audio import get_usb_audio_service
            audio = get_usb_audio_service()
            audio.play_file("/wimz/shutting_down.mp3")
            await asyncio.sleep(2.0)  # Wait for audio
        except Exception as e:
            logger.warning(f"Shutdown audio error: {e}")

        # Schedule poweroff in background (so we can return response first)
        def do_poweroff():
            import time
            time.sleep(0.5)  # Brief delay for HTTP response
            subprocess.run(['sudo', 'poweroff'], check=False)

        import threading
        threading.Thread(target=do_poweroff, daemon=True).start()

        return {"success": True, "message": "Shutting down..."}

    except Exception as e:
        logger.error(f"Shutdown error: {e}")
        return {"success": False, "error": str(e)}


@app.get("/system/wifi/scan")
async def wifi_scan(cached: bool = False):
    """Scan for available WiFi networks.

    On WiFi: scans and returns the list.

    On the robot's own hotspot the radio cannot scan while it hosts the AP,
    so a scan drops the hotspot for about 15-20 s. The caller cannot stay
    connected through that, so this returns at once with `scanning: true` and
    the last known list, and the scan runs in the background. Read the result
    with `?cached=1` (never drops the hotspot) once back on the hotspot: it is
    ready when `scanning` is false and `scanned_at` has changed.
    """
    try:
        from services.network.wifi_manager import get_wifi_manager

        wifi = get_wifi_manager()
        in_ap = await asyncio.to_thread(wifi.is_ap_mode)
        state = wifi.cached_scan()

        if in_ap or state['scanning']:
            if not cached and not state['scanning']:
                wifi.rescan_from_ap_in_background()
                state = wifi.cached_scan()
            networks = state['networks']
        elif cached and state['scanned_at']:
            networks = state['networks']
        else:
            networks = await asyncio.to_thread(wifi.scan_networks)
            state = {'scanned_at': time.time(), 'scanning': False, 'error': None}

        return {
            "success": True,
            "mode": "ap" if (in_ap or state['scanning']) else "wifi",
            "scanning": state['scanning'],
            "scanned_at": state['scanned_at'],
            "scan_error": state['error'],
            "networks": [
                {
                    "ssid": n["ssid"],
                    "signal": n["signal"],
                    "security": n["security"],
                    "secured": n["secured"]
                }
                for n in networks
            ]
        }

    except Exception as e:
        logger.error(f"WiFi scan error: {e}")
        return {"success": False, "networks": [], "error": str(e)}


@app.post("/system/wifi/connect")
async def wifi_connect(request: dict):
    """Connect to a WiFi network. Shuts down the WIMZ AP if active.

    Body: {"ssid": "NetworkName", "password": "secret"}

    Returns immediately with pending=true: the connect tears the AP down,
    which drops the phone that sent this request, so an inline result never
    reached the app. Poll GET /system/wifi/connect/status (reachable again on
    home WiFi after success, or on the restarted AP after a failure).
    """
    ssid = request.get("ssid", "").strip()
    password = request.get("password", "")

    if not ssid:
        raise HTTPException(status_code=400, detail="ssid is required")

    try:
        from services.network.wifi_manager import get_wifi_manager

        wifi = get_wifi_manager()
        logger.info(f"[LOCAL] WiFi configured via API — connecting to {ssid}, shutting down AP")

        def _on_success(_ssid, result):
            wifi.ap_deliberate = False
            status = wifi.get_connection_status()
            logger.info(f"[LOCAL] WiFi connected — relay mode at {status.get('ip_address', 'unknown')}:8000")

        def _restart_ap():
            logger.info("[LOCAL] Restarting AP after failed WiFi connect")
            return wifi.start_demo_hotspot(ssid=wifi.get_ap_ssid(), password=wifi.AP_PASSWORD)

        started, job = wifi.connect_in_background(
            ssid, password, on_success=_on_success, restart_ap=_restart_ap)
        ap_ssid = wifi.get_ap_ssid()
        if not started:
            return {"success": False, "pending": True, "ssid": job.get("ssid"),
                    "message": f"Already connecting to '{job.get('ssid')}' — please wait."}
        return {
            "success": True,
            "pending": True,
            "ssid": ssid,
            "ap_ssid": ap_ssid,
            "message": (f"Connecting to '{ssid}'. The '{ap_ssid}' network will drop; "
                        f"if it comes back the password was rejected."),
        }

    except Exception as e:
        logger.error(f"WiFi connect error: {e}")
        return {"success": False, "message": str(e)}


@app.get("/system/wifi/saved")
async def wifi_saved():
    """Saved WiFi profiles (the robot's own hotspot profile is left out).
    `active` marks the one in use right now."""
    try:
        from services.network.wifi_manager import get_wifi_manager
        wifi = get_wifi_manager()
        saved = [c for c in wifi.get_saved_connections() if c['name'] != wifi.HOTSPOT_CONNECTION_NAME]
        return {"success": True,
                "connections": [{"name": c['name'], "active": bool(c.get('device'))} for c in saved]}
    except Exception as e:
        logger.error(f"WiFi saved-list error: {e}")
        return {"success": False, "connections": [], "error": str(e)}


@app.post("/system/wifi/forget")
async def wifi_forget(request: dict):
    """Delete one saved WiFi profile. Body: {"ssid": "<saved profile name>"}.

    Owner-initiated only (dashboard /wifi page): the robot never removes a
    profile on its own. Forgetting the network in use takes the robot offline;
    the WiFi monitor then raises the local hotspot as usual."""
    ssid = str(request.get("ssid", "")).strip()
    if not ssid:
        raise HTTPException(status_code=400, detail="ssid is required")
    try:
        from services.network.wifi_manager import get_wifi_manager
        wifi = get_wifi_manager()
        if ssid == wifi.HOTSPOT_CONNECTION_NAME:
            return {"success": False, "message": "That is the robot's own hotspot profile; it cannot be removed."}
        if ssid not in [c['name'] for c in wifi.get_saved_connections()]:
            return {"success": False, "message": f"'{ssid}' is not a saved network."}
        logger.info(f"[LOCAL] WiFi profile '{ssid}' forgotten via dashboard")
        ok, message = await asyncio.get_running_loop().run_in_executor(None, wifi.forget_connection, ssid)
        return {"success": ok, "message": message}
    except Exception as e:
        logger.error(f"WiFi forget error: {e}")
        return {"success": False, "message": str(e)}


@app.get("/wifi", response_class=HTMLResponse)
async def wifi_page():
    """WiFi setup page: scan, join, list and forget saved networks.
    Home WiFi: http://<robot-ip>:8000/wifi   Robot hotspot: http://192.168.4.1:8000/wifi"""
    try:
        with open("api/static/wifi.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="WiFi page not found")


@app.get("/system/wifi/connect/status")
async def wifi_connect_status():
    """Outcome of the last POST /system/wifi/connect (state: idle|connecting|done)."""
    try:
        from services.network.wifi_manager import get_wifi_manager
        job = get_wifi_manager().get_connect_job()
        return {"success": True, "job": job or {"state": "idle"}}
    except Exception as e:
        return {"success": False, "message": str(e)}


# ============================================================================
# Audio Control Endpoints
# ============================================================================

@app.post("/audio/play")
async def play_audio(request: dict):
    """Play audio file or track via USB audio

    Accepts:
    - {"file": "good.mp3"} - plays from VOICEMP3/talks/
    - {"track": 1} - plays by track number (legacy)
    """
    try:
        usb_audio_service = get_usb_audio_service()

        # Support file parameter (preferred)
        file = request.get("file")
        if file:
            # Build full path - files are in VOICEMP3/talks/
            if not file.startswith('/'):
                filepath = f"/home/morgan/dogbot/VOICEMP3/talks/{file}"
            else:
                filepath = file
            result = usb_audio_service.play_file(filepath)
            return {
                "success": result.get("success", False),
                "file": file,
                "message": result.get("message", "")
            }

        # Legacy track support
        track = request.get("track")
        if track is not None:
            success = usb_audio_service.play_file("0001.mp3", "talks")
            return {
                "success": success,
                "track": track
            }

        raise HTTPException(status_code=400, detail="Either 'file' or 'track' required")
    except Exception as e:
        logger.error(f"Audio play error: {e}")
        return {"success": False, "error": str(e)}

@app.post("/audio/play_file")
async def play_audio_file(request: dict):
    """Play audio file by path via USB audio"""
    try:
        usb_audio_service = get_usb_audio_service()

        file_path = request.get("path")
        name = request.get("name", file_path)

        if file_path is None:
            raise HTTPException(status_code=400, detail="File path required")

        # Parse file path to extract filename and folder
        # Expected format: /talks/0001.mp3 or /02/0020.mp3
        if file_path.startswith('/'):
            parts = file_path.strip('/').split('/')
            if len(parts) >= 2:
                folder = parts[0]
                filename = parts[1]
                success = usb_audio_service.play_file(filename, folder)
                if success:
                    logger.info(f"Playing audio file: {name} ({file_path})")
            else:
                success = False
        else:
            success = False

        return {
            "success": success,
            "path": file_path,
            "name": name
        }
    except Exception as e:
        logger.error(f"Audio play file error: {e}")
        return {"success": False, "error": str(e)}

@app.post("/audio/stop")
async def stop_audio():
    """Stop audio playback"""
    try:
        usb_audio_service = get_usb_audio_service()
        result = usb_audio_service.stop()
        return {"success": result.get("success", False), "message": result.get("message", "Stopped")}
    except Exception as e:
        logger.error(f"Audio stop error: {e}")
        return {"success": False, "error": str(e)}

@app.post("/audio/pause")
async def pause_audio():
    """Pause/resume audio playback"""
    try:
        usb_audio_service = get_usb_audio_service()
        # USB audio service doesn't have pause, use stop instead
        success = usb_audio_service.stop()
        return {"success": success}
    except Exception as e:
        logger.error(f"Audio pause error: {e}")
        return {"success": False, "error": str(e)}

@app.get("/audio/status")
async def get_audio_status():
    """Get audio system status"""
    try:
        usb_audio_service = get_usb_audio_service()
        return {
            "initialized": usb_audio_service.is_initialized,
            "playing": usb_audio_service.is_busy(),
            "volume": usb_audio_service.current_volume
        }
    except Exception as e:
        logger.error(f"Audio status error: {e}")
        return {"error": str(e)}

# ============== AUDIO RECORDING ENDPOINTS ==============
# For Xbox controller "record new talk" feature

import subprocess
import glob as glob_module
from datetime import datetime

# Recording state
_recording_state = {
    "temp_wav": "/tmp/wimz_recording.wav",
    "temp_mp3": "/tmp/wimz_recording.mp3",
    "has_pending": False,
    "record_time": None,
    "in_progress": False
}

@app.post("/audio/record/start")
async def start_audio_recording():
    """
    Start recording a new talk audio clip.
    Records for 2 seconds, converts to MP3, plays it back.
    Call /audio/record/confirm to save or /audio/record/cancel to discard.
    """
    # Check if already recording - reject duplicate requests
    if _recording_state["in_progress"]:
        logger.warning("Recording already in progress - ignoring duplicate request")
        return {"success": False, "error": "Recording already in progress"}

    try:
        import time
        from services.perception.bark_detector import get_bark_detector_service

        # Mark recording as in progress IMMEDIATELY
        _recording_state["in_progress"] = True

        usb_audio_service = get_usb_audio_service()

        # Step 1: Pause bark detector to free the microphone
        logger.debug("Pausing bark detector for recording")
        try:
            bark_detector = get_bark_detector_service()
            bark_detector.set_enabled(False)
            time.sleep(0.5)  # Wait for mic to be released
        except Exception as e:
            logger.warning(f"Could not pause bark detector: {e}")

        # Step 2: Set LED to fire mode (visual indicator)
        try:
            leds = get_led_controller()
            leds.set_mode('fire')
        except Exception as e:
            logger.warning(f"Could not set fire LED mode: {e}")

        # Step 3: Play recording start sound and wait for it to finish
        logger.debug("Playing recording start sound")
        usb_audio_service.play_file("/home/morgan/dogbot/VOICEMP3/wimz/Wimz_recording.mp3")
        time.sleep(1.5)  # Wait for sound to finish completely

        # Step 4: Record 2 seconds of audio
        wav_path = _recording_state["temp_wav"]
        mp3_path = _recording_state["temp_mp3"]

        # Remove old temp files
        for f in [wav_path, mp3_path]:
            if os.path.exists(f):
                os.remove(f)

        logger.debug("Recording now - speak for 2 seconds")
        record_cmd = [
            'arecord', '-D', 'default', '-f', 'S16_LE', '-r', '44100',
            '-c', '1', '-d', '2', wav_path
        ]
        result = subprocess.run(record_cmd, capture_output=True, timeout=5)

        # Re-enable bark detector regardless of recording success
        try:
            bark_detector = get_bark_detector_service()
            bark_detector.set_enabled(True)
            logger.debug("Bark detector re-enabled")
        except:
            pass

        if result.returncode != 0:
            logger.error(f"Recording failed: {result.stderr.decode()}")
            _recording_state["in_progress"] = False
            # Set LED back to normal
            try:
                leds = get_led_controller()
                leds.set_mode('manual_rc')
            except Exception as e:
                logger.warning(f"Could not reset LED mode: {e}")
            return {"success": False, "error": "Recording failed - mic busy"}

        # Step 5: Convert WAV to MP3 using ffmpeg
        logger.debug("Converting to MP3")
        convert_cmd = [
            'ffmpeg', '-y', '-i', wav_path, '-acodec', 'libmp3lame',
            '-b:a', '128k', mp3_path
        ]
        result = subprocess.run(convert_cmd, capture_output=True, timeout=10)

        if result.returncode != 0:
            logger.error(f"Conversion failed: {result.stderr.decode()}")
            _recording_state["in_progress"] = False
            return {"success": False, "error": "MP3 conversion failed"}

        # Step 6: Play back the recording so user can hear it
        logger.debug("Playing back recording")
        usb_audio_service.play_file(mp3_path)
        time.sleep(2.5)  # Wait for 2 second recording to play back

        # Step 7: Mark as pending confirmation (and clear in_progress)
        _recording_state["in_progress"] = False
        _recording_state["has_pending"] = True
        _recording_state["record_time"] = time.time()

        # Set LED to chase mode (waiting for confirmation)
        try:
            leds = get_led_controller()
            leds.set_mode('chase')
        except Exception as e:
            logger.warning(f"Could not set chase LED mode: {e}")

        logger.debug("Waiting for confirmation - press START again within 10s to save")

        return {
            "success": True,
            "message": "Recording complete. Press START again within 10s to save.",
            "duration": 2,
            "pending": True
        }

    except Exception as e:
        logger.error(f"Recording error: {e}")
        _recording_state["in_progress"] = False
        # Re-enable bark detector on error
        try:
            from services.perception.bark_detector import get_bark_detector_service
            get_bark_detector_service().set_enabled(True)
        except:
            pass
        return {"success": False, "error": str(e)}

@app.post("/audio/record/confirm")
async def confirm_audio_recording():
    """
    Confirm and save the pending recording to VOICEMP3/talks folder.
    Generates a unique filename based on timestamp.
    """
    try:
        import time

        if not _recording_state["has_pending"]:
            return {"success": False, "error": "No pending recording to save"}

        # Check if within 10 second window
        elapsed = time.time() - _recording_state["record_time"]
        if elapsed > 10:
            _recording_state["has_pending"] = False
            return {"success": False, "error": "Confirmation window expired (10s)"}

        mp3_path = _recording_state["temp_mp3"]
        if not os.path.exists(mp3_path):
            return {"success": False, "error": "Recording file not found"}

        # Generate unique filename
        talks_dir = "/home/morgan/dogbot/VOICEMP3/talks"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Find next available number for today
        existing = glob_module.glob(os.path.join(talks_dir, f"custom_{timestamp[:8]}_*.mp3"))
        next_num = len(existing) + 1

        new_filename = f"custom_{timestamp}.mp3"
        new_path = os.path.join(talks_dir, new_filename)

        # Copy the file
        import shutil
        shutil.copy2(mp3_path, new_path)

        # Clear pending state
        _recording_state["has_pending"] = False

        # Play save confirmation sound
        usb_audio_service = get_usb_audio_service()
        usb_audio_service.play_file("/home/morgan/dogbot/VOICEMP3/wimz/Wimz_saved.mp3")

        # Set LED back to manual_rc
        try:
            leds = get_led_controller()
            leds.set_mode('manual_rc')
        except Exception as e:
            logger.warning(f"Could not reset LED mode: {e}")

        logger.info(f"Recording saved: {new_filename}")

        return {
            "success": True,
            "message": f"Recording saved as {new_filename}",
            "filename": new_filename,
            "path": new_path
        }

    except Exception as e:
        logger.error(f"Confirm recording error: {e}")
        return {"success": False, "error": str(e)}

@app.post("/audio/record/cancel")
async def cancel_audio_recording():
    """Cancel and discard the pending recording."""
    try:
        _recording_state["has_pending"] = False

        # Remove temp files
        for f in [_recording_state["temp_wav"], _recording_state["temp_mp3"]]:
            if os.path.exists(f):
                os.remove(f)

        logger.debug("Recording discarded")
        return {"success": True, "message": "Recording discarded"}

    except Exception as e:
        logger.error(f"Cancel recording error: {e}")
        return {"success": False, "error": str(e)}

@app.get("/audio/record/status")
async def get_recording_status():
    """Get current recording state."""
    import time

    has_pending = _recording_state["has_pending"]
    time_remaining = 0

    if has_pending and _recording_state["record_time"]:
        elapsed = time.time() - _recording_state["record_time"]
        time_remaining = max(0, 10 - elapsed)
        if time_remaining == 0:
            _recording_state["has_pending"] = False
            has_pending = False
            # Reset LED to normal when confirmation window expires
            try:
                leds = get_led_controller()
                leds.set_mode('manual_rc')
                logger.debug("Recording expired - LED reset to manual_rc")
            except:
                pass

    return {
        "has_pending": has_pending,
        "in_progress": _recording_state["in_progress"],
        "time_remaining": round(time_remaining, 1)
    }

# ============== END AUDIO RECORDING ENDPOINTS ==============

# ============== REPORTS ENDPOINTS ==============

@app.get("/reports/weekly")
async def get_weekly_report():
    """Get current week summary"""
    try:
        summary = get_weekly_summary()
        report = summary.generate_weekly_report()
        return {"success": True, "report": report}
    except Exception as e:
        logger.error(f"Weekly report error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/weekly/{date}")
async def get_weekly_report_for_date(date: str):
    """Get weekly report for specific date (format: YYYY-MM-DD)"""
    try:
        from datetime import datetime
        end_date = datetime.strptime(date, "%Y-%m-%d")
        summary = get_weekly_summary()
        report = summary.generate_weekly_report(end_date=end_date)
        return {"success": True, "report": report}
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD")
    except Exception as e:
        logger.error(f"Weekly report error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/dog/{dog_id}/weekly")
async def get_dog_weekly_summary(dog_id: str):
    """Per-dog weekly summary — "Show me <dog>'s weekly summary".
    dog_id accepts the app canonical UUID or the dog's name."""
    try:
        summary = get_weekly_summary()
        report = summary.generate_dog_weekly_summary(dog_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Unknown dog: {dog_id}")
        return {"success": True, "summary": report}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dog weekly summary error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/trends")
async def get_behavior_trends(weeks: int = 8):
    """Get multi-week behavior trends"""
    try:
        if weeks < 1 or weeks > 52:
            raise HTTPException(status_code=400, detail="Weeks must be between 1 and 52")
        summary = get_weekly_summary()
        trends = summary.get_behavior_trends(weeks=weeks)
        return {"success": True, "trends": trends}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Trends error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/dog/{dog_id}")
async def get_dog_progress(dog_id: str, weeks: int = 8):
    """Get individual dog progress report"""
    try:
        if weeks < 1 or weeks > 52:
            raise HTTPException(status_code=400, detail="Weeks must be between 1 and 52")
        summary = get_weekly_summary()
        progress = summary.get_dog_progress(dog_id=dog_id, weeks=weeks)
        return {"success": True, "progress": progress}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dog progress error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/compare")
async def compare_dogs():
    """Compare all dogs performance"""
    try:
        summary = get_weekly_summary()
        comparison = summary.compare_dogs()
        return {"success": True, "comparison": comparison}
    except Exception as e:
        logger.error(f"Compare dogs error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reports/export")
async def export_report(format: str = "markdown"):
    """Export weekly report to file"""
    try:
        if format not in ["markdown", "csv"]:
            raise HTTPException(status_code=400, detail="Format must be 'markdown' or 'csv'")
        summary = get_weekly_summary()
        report = summary.generate_weekly_report()
        filepath = summary.export_report(report, format=format)
        return {
            "success": True,
            "filepath": filepath,
            "format": format
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Export error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============== END REPORTS ENDPOINTS ==============

# ============== MISSION SCHEDULER ENDPOINTS ==============

@app.get("/missions/schedule")
async def get_schedule_status():
    """Get mission scheduler status"""
    try:
        scheduler = get_mission_scheduler()
        return {"success": True, "scheduler": scheduler.get_status()}
    except Exception as e:
        logger.error(f"Scheduler status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/missions/schedule/enable")
async def enable_scheduler():
    """Enable auto-scheduling"""
    try:
        scheduler = get_mission_scheduler()
        success = scheduler.enable()
        return {
            "success": success,
            "message": "Scheduler enabled" if success else "Failed to enable scheduler"
        }
    except Exception as e:
        logger.error(f"Enable scheduler error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/missions/schedule/disable")
async def disable_scheduler():
    """Disable auto-scheduling"""
    try:
        scheduler = get_mission_scheduler()
        success = scheduler.disable()
        return {
            "success": success,
            "message": "Scheduler disabled" if success else "Failed to disable scheduler"
        }
    except Exception as e:
        logger.error(f"Disable scheduler error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/missions/schedule/list")
async def list_scheduled_missions():
    """Get list of missions with auto-start schedules"""
    try:
        scheduler = get_mission_scheduler()
        missions = scheduler.get_scheduled_missions()
        return {"success": True, "missions": missions}
    except Exception as e:
        logger.error(f"List scheduled error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/missions/schedule/force/{mission_name}")
async def force_start_mission(mission_name: str):
    """Force start a scheduled mission regardless of schedule"""
    try:
        scheduler = get_mission_scheduler()
        success = scheduler.force_start(mission_name)
        return {
            "success": success,
            "message": f"Mission {mission_name} started" if success else f"Failed to start {mission_name}"
        }
    except Exception as e:
        logger.error(f"Force start error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============== END MISSION SCHEDULER ENDPOINTS ==============

# ============== TRAINING SCHEDULES CRUD ENDPOINTS ==============
class ScheduleCreateRequest(BaseModel):
    """Request to create a training schedule"""
    mission_name: str
    dog_id: str  # Required: ID of the dog this schedule is for
    start_time: str  # HH:MM format
    name: Optional[str] = None  # Auto-generated if not provided
    end_time: Optional[str] = None  # Defaults to start_time + 1 hour
    type: str = "daily"  # "once", "daily", or "weekly"
    days_of_week: List[str] = []  # ["monday", "tuesday", ...] - required for "weekly"
    enabled: bool = True
    cooldown_hours: int = 24

class ScheduleUpdateRequest(BaseModel):
    """Request to update a training schedule"""
    name: Optional[str] = None
    mission_name: Optional[str] = None
    dog_id: Optional[str] = None
    type: Optional[str] = None  # "once", "daily", or "weekly"
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    days_of_week: Optional[List[str]] = None
    enabled: Optional[bool] = None
    cooldown_hours: Optional[int] = None

@app.get("/schedules")
async def list_schedules():
    """List all training schedules"""
    try:
        from core.schedule_manager import get_schedule_manager
        manager = get_schedule_manager()
        schedules = manager.list_schedules()
        return {
            "success": True,
            "count": len(schedules),
            "schedules": schedules
        }
    except Exception as e:
        logger.error(f"List schedules error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/schedules/{schedule_id}")
async def get_schedule(schedule_id: str):
    """Get a specific schedule by ID"""
    try:
        from core.schedule_manager import get_schedule_manager
        manager = get_schedule_manager()
        schedule = manager.get_schedule(schedule_id)
        if not schedule:
            raise HTTPException(status_code=404, detail=f"Schedule '{schedule_id}' not found")
        return {
            "success": True,
            "schedule": schedule
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get schedule error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/schedules")
async def create_schedule(request: ScheduleCreateRequest):
    """Create a new training schedule"""
    try:
        from core.schedule_manager import get_schedule_manager
        manager = get_schedule_manager()
        result = manager.create_schedule(request.dict())

        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Failed to create schedule"))

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Create schedule error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/schedules/{schedule_id}")
async def update_schedule(schedule_id: str, request: ScheduleUpdateRequest):
    """Update an existing schedule"""
    try:
        from core.schedule_manager import get_schedule_manager
        manager = get_schedule_manager()

        # Only include non-None fields
        update_data = {k: v for k, v in request.dict().items() if v is not None}
        if not update_data:
            raise HTTPException(status_code=400, detail="No fields to update")

        result = manager.update_schedule(schedule_id, update_data)

        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Failed to update schedule"))

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Update schedule error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/schedules/{schedule_id}")
async def delete_schedule(schedule_id: str):
    """Delete a schedule"""
    try:
        from core.schedule_manager import get_schedule_manager
        manager = get_schedule_manager()
        result = manager.delete_schedule(schedule_id)

        if not result.get("success"):
            raise HTTPException(status_code=404, detail=result.get("error", "Failed to delete schedule"))

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete schedule error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============== END TRAINING SCHEDULES ENDPOINTS ==============

# ============== TRAINING PROGRAMS ENDPOINTS ==============

class ProgramCreateRequest(BaseModel):
    """Request to create a custom program"""
    name: str
    display_name: str
    description: str
    missions: List[str]
    daily_treat_limit: int = 20
    rest_between_missions_sec: int = 60

class ProgramStartRequest(BaseModel):
    """Request to start a program"""
    program_name: str
    dog_id: Optional[str] = None

@app.get("/programs/available")
async def get_available_programs():
    """Get list of all available training programs"""
    try:
        engine = get_program_engine()
        programs = engine.get_available_programs()
        return {
            "success": True,
            "programs": programs,
            "count": len(programs)
        }
    except Exception as e:
        logger.error(f"Get programs error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/programs/{name}")
async def get_program_details(name: str):
    """Get detailed info about a specific program"""
    try:
        engine = get_program_engine()
        program = engine.get_program(name)
        if program is None:
            raise HTTPException(status_code=404, detail=f"Program '{name}' not found")
        return {"success": True, "program": program}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/programs/create")
async def create_program(request: ProgramCreateRequest):
    """Create a new custom training program"""
    try:
        engine = get_program_engine()
        result = engine.create_program(
            name=request.name,
            display_name=request.display_name,
            description=request.description,
            missions=request.missions,
            daily_treat_limit=request.daily_treat_limit,
            rest_between_missions_sec=request.rest_between_missions_sec
        )
        if not result["success"]:
            raise HTTPException(status_code=400, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Create program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/programs/{name}")
async def delete_program(name: str):
    """Delete a custom program (presets cannot be deleted)"""
    try:
        engine = get_program_engine()
        result = engine.delete_program(name)
        if not result["success"]:
            raise HTTPException(status_code=400, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/programs/start")
async def start_program(request: ProgramStartRequest):
    """Start a training program"""
    try:
        engine = get_program_engine()
        success = engine.start_program(request.program_name, dog_id=request.dog_id)
        if success:
            return {
                "success": True,
                "message": f"Program '{request.program_name}' started",
                "status": engine.get_status()
            }
        else:
            raise HTTPException(status_code=400, detail=f"Failed to start program '{request.program_name}'")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Start program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/programs/stop")
async def stop_program():
    """Stop the current training program"""
    try:
        engine = get_program_engine()
        success = engine.stop_program()
        return {
            "success": success,
            "message": "Program stopped" if success else "No program running"
        }
    except Exception as e:
        logger.error(f"Stop program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/programs/pause")
async def pause_program():
    """Pause the current training program"""
    try:
        engine = get_program_engine()
        success = engine.pause_program()
        return {
            "success": success,
            "message": "Program paused" if success else "Cannot pause"
        }
    except Exception as e:
        logger.error(f"Pause program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/programs/resume")
async def resume_program():
    """Resume a paused training program"""
    try:
        engine = get_program_engine()
        success = engine.resume_program()
        return {
            "success": success,
            "message": "Program resumed" if success else "Cannot resume"
        }
    except Exception as e:
        logger.error(f"Resume program error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/programs/status")
async def get_program_status():
    """Get current program execution status"""
    try:
        engine = get_program_engine()
        return engine.get_status()
    except Exception as e:
        logger.error(f"Program status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/programs/reload")
async def reload_programs():
    """Reload all programs from disk"""
    try:
        engine = get_program_engine()
        engine.reload_programs()
        return {
            "success": True,
            "message": f"Reloaded {len(engine.programs)} programs"
        }
    except Exception as e:
        logger.error(f"Reload programs error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============== END TRAINING PROGRAMS ENDPOINTS ==============

# ============== REPORTS & SOCIAL MEDIA ENDPOINTS ==============

from jinja2 import Environment, FileSystemLoader

# Setup Jinja2 templates
_jinja_env = None
def get_jinja_env():
    global _jinja_env
    if _jinja_env is None:
        _jinja_env = Environment(
            loader=FileSystemLoader('/home/morgan/dogbot/templates'),
            autoescape=True
        )
    return _jinja_env

@app.get("/tools/caption", response_class=HTMLResponse)
async def caption_tool_page():
    """Caption generator web tool"""
    try:
        env = get_jinja_env()
        template = env.get_template('caption_tool.html')
        return HTMLResponse(content=template.render())
    except Exception as e:
        logger.error(f"Caption tool page error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tools/photos")
async def list_photos():
    """List available photos in captures directory"""
    import glob
    photos = []
    for pattern in ['*.jpg', '*.jpeg', '*.png']:
        photos.extend(glob.glob(f'/home/morgan/dogbot/captures/{pattern}'))
    # Return just filenames
    return {"photos": [os.path.basename(p) for p in sorted(photos, reverse=True)]}

@app.get("/reports/html/weekly", response_class=HTMLResponse)
async def get_weekly_report_html():
    """Get weekly report as pretty HTML"""
    try:
        summary = get_weekly_summary()
        report = summary.generate_weekly_report()

        env = get_jinja_env()
        template = env.get_template('weekly_report.html')
        html = template.render(**report)

        return HTMLResponse(content=html)
    except Exception as e:
        logger.error(f"Weekly report HTML error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/html/dog/{dog_id}", response_class=HTMLResponse)
async def get_dog_profile_html(dog_id: str):
    """Get dog profile as pretty HTML"""
    try:
        summary = get_weekly_summary()

        # Get dog progress data
        progress = summary.get_dog_progress(dog_id, weeks=8)
        comparison = summary.compare_dogs()

        # Get dog info from comparison
        dog_data = comparison.get('dogs', {}).get(dog_id, {})

        # Build template context
        context = {
            'dog_name': dog_id,
            'dog_id': dog_data.get('dog_id', dog_id),
            'total_treats': dog_data.get('total_treats', 0),
            'total_sessions': dog_data.get('coaching_sessions', 0),
            'success_rate': dog_data.get('coaching_success_rate', 0),
            'weekly_data': progress.get('weekly_data', []),
            'generated_at': progress.get('generated_at', ''),
            'tricks_mastered': 0,
            'quiet_streak': 0
        }

        env = get_jinja_env()
        template = env.get_template('dog_profile.html')
        html = template.render(**context)

        return HTMLResponse(content=html)
    except Exception as e:
        logger.error(f"Dog profile HTML error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports/trends")
async def get_behavior_trends(weeks: int = 8):
    """Get behavior trends over multiple weeks"""
    try:
        summary = get_weekly_summary()
        trends = summary.get_behavior_trends(weeks=weeks)
        return trends
    except Exception as e:
        logger.error(f"Trends error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Photo Enhancement endpoints
@app.post("/photo/enhance")
async def enhance_photo(
    image_path: str,
    dog_name: Optional[str] = None,
    caption: Optional[str] = None,
    filter_name: Optional[str] = None,
    auto_enhance: bool = True,
    resize_instagram: bool = True
):
    """Enhance a photo with auto-adjustments and overlays"""
    try:
        from services.media.photo_enhancer import get_photo_enhancer
        enhancer = get_photo_enhancer()

        result = enhancer.enhance(
            image_path=image_path,
            dog_name=dog_name,
            caption=caption,
            auto_enhance=auto_enhance,
            resize_instagram=resize_instagram,
            filter_name=filter_name
        )

        return result
    except Exception as e:
        logger.error(f"Photo enhance error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/photo/collage")
async def create_collage(
    image_paths: List[str],
    dog_name: Optional[str] = None,
    title: Optional[str] = None
):
    """Create a photo collage from multiple images"""
    try:
        from services.media.photo_enhancer import get_photo_enhancer
        enhancer = get_photo_enhancer()

        result = enhancer.create_collage(
            image_paths=image_paths,
            dog_name=dog_name,
            title=title
        )

        return result
    except Exception as e:
        logger.error(f"Collage error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# LLM Service endpoints
@app.get("/ai/llm/status")
async def get_llm_status():
    """Get LLM service status"""
    try:
        from services.ai.llm_service import get_llm_service
        service = get_llm_service()
        return {
            "available": service.is_available(),
            "provider": "OpenAI" if service.is_available() else None
        }
    except Exception as e:
        return {"available": False, "error": str(e)}

@app.post("/ai/caption")
async def generate_caption(
    image_path: str,
    dog_name: Optional[str] = None,
    context: Optional[str] = None,
    style: str = "friendly"
):
    """Generate AI caption for a photo"""
    try:
        from services.ai.llm_service import get_llm_service
        service = get_llm_service()

        result = service.generate_photo_caption(
            image_path=image_path,
            dog_name=dog_name,
            context=context,
            style=style
        )

        return result
    except Exception as e:
        logger.error(f"Caption error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai/narrative")
async def generate_narrative(dog_name: Optional[str] = None):
    """Generate AI narrative for weekly report"""
    try:
        from services.ai.llm_service import get_llm_service
        service = get_llm_service()
        summary = get_weekly_summary()

        report = summary.generate_weekly_report()
        result = service.generate_weekly_narrative(report, dog_name)

        return result
    except Exception as e:
        logger.error(f"Narrative error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai/personality/{dog_id}")
async def generate_personality(dog_id: str):
    """Generate AI personality description for a dog"""
    try:
        from services.ai.llm_service import get_llm_service
        service = get_llm_service()
        summary = get_weekly_summary()

        comparison = summary.compare_dogs()
        dog_stats = comparison.get('dogs', {}).get(dog_id, {})

        result = service.generate_dog_personality(dog_id, dog_stats)
        return result
    except Exception as e:
        logger.error(f"Personality error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Instagram endpoints
@app.get("/social/instagram/status")
async def get_instagram_status():
    """Get Instagram posting status"""
    try:
        from services.social.instagram_poster import get_instagram_poster
        poster = get_instagram_poster()

        if not poster.is_available():
            return {"available": False, "logged_in": False, "error": "instagrapi not installed"}

        if poster.is_logged_in():
            return poster.get_account_info()
        else:
            return {"available": True, "logged_in": False}
    except Exception as e:
        return {"available": False, "error": str(e)}

class InstagramLoginRequest(BaseModel):
    username: str
    password: str

@app.post("/social/instagram/login")
async def instagram_login(request: InstagramLoginRequest):
    """Login to Instagram"""
    try:
        from services.social.instagram_poster import get_instagram_poster
        poster = get_instagram_poster()

        result = poster.login(request.username, request.password)
        return result
    except Exception as e:
        logger.error(f"Instagram login error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/social/instagram/logout")
async def instagram_logout():
    """Logout from Instagram"""
    try:
        from services.social.instagram_poster import get_instagram_poster
        poster = get_instagram_poster()
        return poster.logout()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class InstagramPostRequest(BaseModel):
    image_path: str
    caption: str
    add_hashtags: bool = True

@app.post("/social/instagram/post")
async def instagram_post_photo(request: InstagramPostRequest):
    """Post photo to Instagram"""
    try:
        from services.social.instagram_poster import get_instagram_poster
        poster = get_instagram_poster()

        result = poster.post_photo(
            image_path=request.image_path,
            caption=request.caption,
            add_hashtags=request.add_hashtags
        )
        return result
    except Exception as e:
        logger.error(f"Instagram post error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class InstagramVideoRequest(BaseModel):
    video_path: str
    caption: str
    thumbnail_path: Optional[str] = None
    add_hashtags: bool = True

@app.post("/social/instagram/post_video")
async def instagram_post_video(request: InstagramVideoRequest):
    """Post video/reel to Instagram"""
    try:
        from services.social.instagram_poster import get_instagram_poster
        poster = get_instagram_poster()

        result = poster.post_video(
            video_path=request.video_path,
            caption=request.caption,
            thumbnail_path=request.thumbnail_path,
            add_hashtags=request.add_hashtags
        )
        return result
    except Exception as e:
        logger.error(f"Instagram video error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============== END REPORTS & SOCIAL MEDIA ENDPOINTS ==============

# ============== API CONTRACT ENDPOINTS ==============
# These endpoints match the API_CONTRACT.md specification exactly
# They provide standardized interfaces for the mobile app

# --- Motor Control (Contract) ---
@app.post("/motor/speed")
async def motor_speed_contract(request: MotorSpeedRequest):
    """Set motor speeds per API contract: -1.0 to 1.0"""
    try:
        from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource

        # Convert -1.0 to 1.0 range to -100 to 100 percentage
        left_pct = int(request.left * 100)
        right_pct = int(request.right * 100)

        # Clamp values
        left_pct = max(-100, min(100, left_pct))
        right_pct = max(-100, min(100, right_pct))

        motor_bus = get_motor_bus()
        if motor_bus and motor_bus.running:
            cmd = create_motor_command(left_pct, right_pct, CommandSource.API)
            motor_bus.send_command(cmd)
            return {"success": True}
        else:
            return {"success": False, "error": {"code": "MOTOR_ERROR", "message": "Motor bus not running"}}
    except Exception as e:
        logger.error(f"Motor speed error: {e}")
        return {"success": False, "error": {"code": "MOTOR_ERROR", "message": str(e)}}

@app.post("/motor/emergency")
async def motor_emergency_contract():
    """Emergency stop all motors (contract alias)"""
    try:
        from core.motor_command_bus import get_motor_bus, create_motor_command, CommandSource
        motor_bus = get_motor_bus()
        if motor_bus and motor_bus.running:
            cmd = create_motor_command(0, 0, CommandSource.EMERGENCY)
            motor_bus.send_command(cmd)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "EMERGENCY_ERROR", "message": str(e)}}

# --- Camera & Servos (Contract) ---
@app.get("/camera/stream")
async def camera_stream_contract():
    """MJPEG video stream (contract alias for /video/feed)"""
    return await video_feed()

@app.post("/servo/pan")
async def servo_pan_contract(request: ServoAngleRequest):
    """Set pan servo: app sends a degree offset from this robot's calibrated center.

    Center and travel limits come from the robot profile (pan_center / pan_min /
    pan_max), never hardcoded — every gimbal's physical PWM->angle mapping differs,
    so a fixed 90-center / 0-180 clamp pushes one robot past its stop and starves
    another of range.
    """
    try:
        pantilt = get_pantilt_service()
        if not pantilt:
            raise HTTPException(status_code=503, detail="Pan/tilt service not available")

        # Offset from the per-robot calibrated center; move_camera() clamps to
        # the profile's pan_limits via _move_to_position().
        # camera.app_angle_scale (<1 = finer D-pad steps on this robot)
        target_pan = pantilt.center_pan + request.angle * pantilt.app_angle_scale
        logger.info(f"SERVO_APP: pan angle={request.angle} -> pan={target_pan:.1f}")
        pantilt.move_camera(pan=target_pan)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "SERVO_ERROR", "message": str(e)}}

@app.post("/servo/tilt")
async def servo_tilt_contract(request: ServoAngleRequest):
    """Set tilt servo: app sends a degree offset from this robot's calibrated center.

    Center and travel limits come from the robot profile (tilt_center / tilt_min /
    tilt_max), never hardcoded — the old 45-135 clamp assumed a generic 90-centered
    servo and sat above this gimbal's level horizon, so the D-pad could never tilt down.
    """
    try:
        pantilt = get_pantilt_service()
        if not pantilt:
            raise HTTPException(status_code=503, detail="Pan/tilt service not available")

        # Offset from the per-robot calibrated center; move_camera() clamps to
        # the profile's tilt_limits via _move_to_position().
        # camera.app_angle_scale (<1 = finer D-pad steps on this robot)
        target_tilt = pantilt.center_tilt + request.angle * pantilt.app_angle_scale
        logger.info(f"SERVO_APP: tilt angle={request.angle} -> tilt={target_tilt:.1f}")
        pantilt.move_camera(tilt=target_tilt)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "SERVO_ERROR", "message": str(e)}}

@app.post("/servo/center")
async def servo_center_contract():
    """Center camera to calibrated default viewing position"""
    try:
        pantilt = get_pantilt_service()
        if pantilt:
            # Use center_camera() which calls the calibrated center position
            pantilt.center_camera()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "SERVO_ERROR", "message": str(e)}}

@app.post("/servo/center/calibrate")
async def servo_center_calibrate(request: dict):
    """Set the calibrated center position for camera servos

    Body: {"pan": 100, "tilt": 55}
    - pan: Pan center position in servo units (10-200), default 100
    - tilt: Tilt center position in servo units (20-160), default 55
    """
    try:
        pantilt = get_pantilt_service()
        if not pantilt:
            raise HTTPException(status_code=503, detail="Pan/tilt service not available")

        pan = request.get("pan")
        tilt = request.get("tilt")
        pantilt.set_center_position(pan=pan, tilt=tilt)

        return {
            "success": True,
            "center": {
                "pan": pantilt.center_pan,
                "tilt": pantilt.center_tilt
            }
        }
    except Exception as e:
        return {"success": False, "error": {"code": "SERVO_ERROR", "message": str(e)}}

@app.get("/servo/center/position")
async def servo_center_get_position():
    """Get the current calibrated center position"""
    try:
        pantilt = get_pantilt_service()
        if not pantilt:
            raise HTTPException(status_code=503, detail="Pan/tilt service not available")

        return {
            "success": True,
            "center": {
                "pan": pantilt.center_pan,
                "tilt": pantilt.center_tilt
            },
            "current": {
                "pan": pantilt.current_pan,
                "tilt": pantilt.current_tilt
            }
        }
    except Exception as e:
        return {"success": False, "error": {"code": "SERVO_ERROR", "message": str(e)}}

# --- Treat Dispenser (Contract) ---
@app.post("/treat/carousel/rotate")
async def treat_carousel_rotate_contract():
    """Rotate treat carousel without dispensing"""
    try:
        dispenser = get_dispenser_service()
        if dispenser:
            dispenser.rotate_carousel()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "DISPENSER_ERROR", "message": str(e)}}

# --- LED Control (Contract) ---
@app.post("/led/pattern")
async def led_pattern_contract(request: LEDPatternRequest):
    """Set LED pattern per API contract"""
    try:
        # Map contract patterns to internal modes
        pattern_map = {
            "breathing": "idle",
            "rainbow": "gradient_flow",
            "celebration": "treat_launching",
            "searching": "searching",
            "alert": "error",
            "idle": "idle",
            "off": "off"
        }
        mode = pattern_map.get(request.pattern, request.pattern)

        # Try LedService first (has full pattern support)
        from services.media.led import get_led_service
        led_service = get_led_service()
        if led_service and led_service.led_initialized:
            led_service.set_pattern(mode)
            return {"success": True}

        # Fallback to direct controller (same as Xbox uses)
        leds = get_led_controller()
        if leds:
            # Map pattern names to LEDMode enum values
            from core.hardware.led_controller import LEDMode
            mode_map = {
                "idle": LEDMode.IDLE,
                "searching": LEDMode.SEARCHING,
                "gradient_flow": LEDMode.RAINBOW,
                "treat_launching": LEDMode.DOG_DETECTED,
                "error": LEDMode.ERROR,
                "off": LEDMode.OFF
            }
            led_mode = mode_map.get(mode, LEDMode.IDLE)
            leds.set_mode(led_mode)
            logger.info(f"LED pattern set via fallback controller: {mode} -> {led_mode}")
            return {"success": True}

        return {"success": False, "error": {"code": "LED_ERROR", "message": "No LED controller available"}}
    except Exception as e:
        return {"success": False, "error": {"code": "LED_ERROR", "message": str(e)}}

@app.post("/led/color")
async def led_color_contract(request: LEDRGBRequest):
    """Set LED RGB color per API contract"""
    try:
        from services.media.led import get_led_service
        led = get_led_service()
        if led:
            led.set_custom_color(request.r, request.g, request.b)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "LED_ERROR", "message": str(e)}}

@app.post("/led/off")
async def led_off_contract():
    """Turn off LEDs (contract alias)"""
    try:
        from services.media.led import get_led_service
        led = get_led_service()
        if led:
            led.set_pattern("off")
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "LED_ERROR", "message": str(e)}}

# --- Audio (Contract) ---
@app.post("/audio/play")
async def audio_play_contract_v2(request: AudioFileRequest):
    """Play audio file per API contract"""
    try:
        audio = get_usb_audio_service()
        if audio:
            audio.play_file(request.file)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": {"code": "AUDIO_ERROR", "message": str(e)}}

@app.post("/audio/volume")
async def audio_volume_contract_v2(request: AudioLevelRequest):
    """Set audio volume per API contract. Routes to the single VolumeManager
    source of truth -- identical behavior to set_audio_volume() above."""
    try:
        from services.media.volume_manager import get_volume_manager
        success = get_volume_manager().set_volume(request.level)
        return {"success": success}
    except Exception as e:
        return {"success": False, "error": {"code": "AUDIO_ERROR", "message": str(e)}}

# --- Mode Control (Contract) ---
@app.get("/mode/get")
async def mode_get_contract():
    """Get current mode per API contract"""
    state = get_state()
    return {"mode": state.get_mode().value}


# --- Night Mode ---
@app.get("/night_mode/status")
async def night_mode_status():
    """Current night-mode state: mode (day|night), override (auto|force_day|force_night), lux, last_changed_at."""
    try:
        from modes.night_mode_controller import get_night_mode_controller
        return get_night_mode_controller().get_status()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/night_mode/override")
async def night_mode_override(request: Request):
    """Set the night-mode override.

    Body: {"override": "auto" | "force_day" | "force_night"}
    """
    try:
        body = await request.json()
        raw = body.get('override', body.get('mode', body.get('value')))
        from modes.night_mode_controller import (
            get_night_mode_controller, normalize_override, VALID_OVERRIDES)
        override = normalize_override(raw)
        if override not in VALID_OVERRIDES:
            raise HTTPException(status_code=400,
                                detail=f"override {raw!r} must be one of {VALID_OVERRIDES} (or day/night/auto)")
        nm = get_night_mode_controller()
        ok = nm.set_override(override)
        return {"success": ok, "status": nm.get_status()}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Relay CONTRACT v2 (2026-11-06): settings, commands, sounds, outbox ---
@app.get("/settings")
async def remote_settings_get():
    """Remote settings as applied (treat_schedule, sg_sensitivity, music_plan, quiet_hours, notify_rules)."""
    try:
        from services.cloud.remote_settings import get_remote_settings
        return get_remote_settings().get()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/settings")
async def remote_settings_apply(request: Request):
    """Apply settings locally (AP mode / testing). Body: {<key>: <value>, ...} or {"settings": {...}}."""
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="body must be an object")
        settings = body.get('settings', body)
        from services.cloud.remote_settings import get_remote_settings
        rs = get_remote_settings()
        result = rs.apply(settings, source='local_api')
        if result['rejected'] and not result['applied']:
            raise HTTPException(status_code=400, detail=result)
        return {"success": True, **result, "settings": rs.get()}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools")
async def tools_list():
    """Relay-callable commands served by the dispatcher, and whether one is running."""
    try:
        from services.cloud.tool_dispatcher import get_tool_dispatcher
        return get_tool_dispatcher().list_tools()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/{name}")
async def tools_call(name: str, request: Request):
    """Run a command synchronously (curl testing). Body = args. 404 unknown, 409 busy."""
    try:
        try:
            args = await request.json()
        except Exception:
            args = {}
        if not isinstance(args, dict):
            args = {}
        from services.cloud.tool_dispatcher import get_tool_dispatcher
        disp = get_tool_dispatcher()
        if not disp.has_tool(name):
            raise HTTPException(status_code=404, detail=f"unknown command {name!r}")
        args['_transport'] = 'local'       # this REST endpoint is the local API
        timeout = next((t['timeout_s'] for t in disp.list_tools()['tools'] if t['name'] == name), 30.0)
        import uuid as _uuid
        frame = await asyncio.get_running_loop().run_in_executor(
            None, lambda: disp.call(name, args, call_id=f"local-{_uuid.uuid4().hex[:8]}",
                                    wait_s=timeout + 15))
        if frame.get('error') in ('busy', 'robot_busy', 'gimbal_busy'):
            raise HTTPException(status_code=409, detail=frame)
        return frame
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/events/outbox")
async def events_outbox_status():
    """Durable relay outbox counters (pending / sent retained) and the rows
    the relay rejected since start, per event type, with the latest reason."""
    try:
        from services.cloud.relay_outbox import get_relay_outbox
        out = dict(get_relay_outbox().stats())
        try:
            from services.cloud import relay_client as rc_mod
            rc = rc_mod._relay_client
            if rc is not None:
                st = rc.get_status()
                out['rejected'] = st.get('events_rejected', {})
                out['rejected_last'] = st.get('events_rejected_last')
        except Exception:
            pass
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/events/departure")
async def events_departure(request: Request):
    """Owner left (app instruction). Body: {"dog_id"?: str}."""
    try:
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        from services.cloud.behavior_events import get_behavior_event_service
        return {"success": True, "event": get_behavior_event_service().mark_departure((body or {}).get('dog_id'))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/events/arrival")
async def events_arrival(request: Request):
    """Owner home (app instruction). Body: {"dog_id"?: str}."""
    try:
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        from services.cloud.behavior_events import get_behavior_event_service
        return {"success": True, "event": get_behavior_event_service().mark_arrival((body or {}).get('dog_id'))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sounds")
async def sounds_list():
    """Sound ids (<group>/<stem>), factory path and whether a custom override is active."""
    try:
        from services.media.sound_registry import get_sound_registry
        return {"sounds": get_sound_registry().list()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sounds/{group}/{stem}/replace")
async def sounds_replace(group: str, stem: str, request: Request):
    """Install a custom override for a factory sound. Body: {"data": <b64>, "format": "mp3"}."""
    try:
        body = await request.json()
        import base64
        try:
            data = base64.b64decode(body.get('data') or '')
        except Exception:
            raise HTTPException(status_code=400, detail="data must be base64")
        if not data:
            raise HTTPException(status_code=400, detail="data required")
        from services.media.sound_registry import get_sound_registry
        res = get_sound_registry().replace(f"{group}/{stem}", data, str(body.get('format') or 'mp3'))
        if not res.get('success'):
            raise HTTPException(status_code=400, detail=res.get('error'))
        return res
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sounds/{group}/{stem}/reset")
async def sounds_reset(group: str, stem: str):
    """Remove the custom override for one sound (factory file plays again)."""
    try:
        from services.media.sound_registry import get_sound_registry
        return get_sound_registry().reset(f"{group}/{stem}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sounds/reset_all")
async def sounds_reset_all():
    """Remove every custom override. Factory files are never touched."""
    try:
        from services.media.sound_registry import get_sound_registry
        return get_sound_registry().reset_all()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sounds/{group}/{stem}/play")
async def sounds_play(group: str, stem: str):
    """Play a sound id through the normal path (override wins if present)."""
    try:
        from services.media.sound_registry import get_sound_registry
        path = get_sound_registry().resolve(f"{group}/{stem}")
        if not path:
            raise HTTPException(status_code=404, detail="unknown sound id")
        return get_usb_audio_service().play_file(path)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Missions (Contract) ---
@app.get("/missions")
async def missions_list_contract():
    """List all missions per API contract"""
    try:
        mission_engine = get_mission_engine()
        missions = mission_engine.get_available_missions()
        return missions
    except Exception as e:
        return []

@app.get("/missions/active")
async def missions_active_contract():
    """Get active mission per API contract"""
    try:
        mission_engine = get_mission_engine()
        status = mission_engine.get_mission_status()
        if status.get("active"):
            return status
        return None
    except Exception as e:
        return None

@app.get("/missions/{mission_id}")
async def missions_get_contract(mission_id: str):
    """Get mission details per API contract"""
    try:
        mission_engine = get_mission_engine()
        missions = mission_engine.get_available_missions()
        for mission in missions:
            if mission.get("id") == mission_id or mission.get("name") == mission_id:
                return mission
        raise HTTPException(status_code=404, detail="Mission not found")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/missions/{mission_id}/start")
async def missions_start_contract(mission_id: str):
    """Start mission per API contract"""
    try:
        mission_engine = get_mission_engine()
        success = mission_engine.start_mission(mission_id)
        return {"success": success}
    except Exception as e:
        return {"success": False, "error": {"code": "MISSION_ERROR", "message": str(e)}}

@app.post("/missions/{mission_id}/stop")
async def missions_stop_contract(mission_id: str):
    """Stop mission per API contract"""
    try:
        mission_engine = get_mission_engine()
        success = mission_engine.stop_mission("api_request")
        return {"success": success}
    except Exception as e:
        return {"success": False, "error": {"code": "MISSION_ERROR", "message": str(e)}}

# --- Telemetry (Contract-compliant format) ---
@app.get("/telemetry/contract")
async def telemetry_contract():
    """Get telemetry in API contract format"""
    state = get_state()
    store = get_store()
    dispenser = get_dispenser_service()

    # Get battery info
    from services.power.battery_monitor import BatteryMonitorService
    battery_pct = BatteryMonitorService.voltage_to_percentage(state.hardware.battery_voltage)

    # Get treat count from dispenser
    treats_remaining = 0
    dispenser_fields = {}
    if dispenser:
        status = dispenser.get_status()
        treats_remaining = status.get("treats_remaining", 0)
        # Beam truth: dispenser_state / treats_level / dispenser_state_since
        dispenser_fields = dispenser.dispenser_status_fields()

    return {
        **dispenser_fields,
        "battery": round(battery_pct, 1),
        "temperature": state.hardware.cpu_temp or 0,
        "mode": state.get_mode().value,
        "dog_detected": state.detection.dog_detected,
        "current_behavior": state.detection.behavior_data.get("behavior") if state.detection.behavior_data else None,
        "confidence": state.detection.behavior_data.get("confidence") if state.detection.behavior_data else None,
        "is_charging": state.hardware.is_charging,
        "treats_remaining": treats_remaining,
        "last_treat_time": None,  # TODO: Track this
        "active_mission_id": None,  # TODO: Get from mission engine
        "wifi_strength": -45,  # TODO: Get actual wifi strength
        "uptime_seconds": int(state.get_mode_duration())
    }

# ============== NOTIFICATION ENDPOINTS ==============

from services.cloud.notification_service import get_notification_service

class NotificationSubscriberRequest(BaseModel):
    user_id: str
    phone_number: str
    notification_types: Optional[List[str]] = None  # mission_complete, bark_alert, low_battery, weekly_summary

class NotificationPreferencesRequest(BaseModel):
    notification_types: Optional[List[str]] = None
    enabled: Optional[bool] = None

class SendSMSRequest(BaseModel):
    phone_number: str
    message: str

@app.get("/notifications/health")
async def notification_health():
    """Check notification service health"""
    notifier = get_notification_service()
    return notifier.health_check()

@app.get("/notifications/subscribers")
async def list_notification_subscribers():
    """List all notification subscribers"""
    notifier = get_notification_service()
    return notifier.list_subscribers()

@app.post("/notifications/subscribers")
async def add_notification_subscriber(request: NotificationSubscriberRequest):
    """Add or update a notification subscriber"""
    notifier = get_notification_service()
    return notifier.add_subscriber(
        request.user_id,
        request.phone_number,
        request.notification_types
    )

@app.get("/notifications/subscribers/{user_id}")
async def get_notification_subscriber(user_id: str):
    """Get a specific subscriber's info"""
    notifier = get_notification_service()
    subscriber = notifier.get_subscriber(user_id)
    if subscriber:
        return {'user_id': user_id, **subscriber}
    raise HTTPException(status_code=404, detail=f"Subscriber {user_id} not found")

@app.put("/notifications/subscribers/{user_id}")
async def update_notification_preferences(user_id: str, request: NotificationPreferencesRequest):
    """Update subscriber notification preferences"""
    notifier = get_notification_service()
    result = notifier.update_subscriber_preferences(
        user_id,
        request.notification_types,
        request.enabled
    )
    if result.get('status') == 'error':
        raise HTTPException(status_code=404, detail=result.get('message'))
    return result

@app.delete("/notifications/subscribers/{user_id}")
async def remove_notification_subscriber(user_id: str):
    """Remove a notification subscriber"""
    notifier = get_notification_service()
    result = notifier.remove_subscriber(user_id)
    if result.get('status') == 'error':
        raise HTTPException(status_code=404, detail=result.get('message'))
    return result

@app.post("/notifications/send")
async def send_notification(request: SendSMSRequest):
    """Send a direct SMS notification (admin/testing)"""
    notifier = get_notification_service()
    result = await notifier.send_sms(request.phone_number, request.message)
    if result.get('status') == 'error':
        raise HTTPException(status_code=500, detail=result.get('message'))
    return result

@app.post("/notifications/test")
async def test_notification(user_id: str):
    """Send a test notification to a subscriber"""
    notifier = get_notification_service()
    subscriber = notifier.get_subscriber(user_id)
    if not subscriber:
        raise HTTPException(status_code=404, detail=f"Subscriber {user_id} not found")

    result = await notifier.send_sms(
        subscriber['phone_number'],
        "🐕 WIM-Z Test: Notifications are working!"
    )
    return result

# ============== END API CONTRACT ENDPOINTS ==============

def create_app():
    """Create FastAPI app (for external use)"""
    return app

def run_server(host: str = "0.0.0.0", port: int = 8000, debug: bool = False):
    """Run the API server"""
    # Log local IP prominently for direct connection
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "unknown"
    logger.info(f"[LOCAL] Direct connect available at ws://{local_ip}:{port}/ws/local and http://{local_ip}:{port}")
    logger.info(f"Starting TreatBot API server on {host}:{port}")

    uvicorn.run(
        "api.server:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info" if not debug else "debug",
        # No per-request access logs: joystick driving sends ~20 motor POSTs/sec,
        # and the journald writes starve the pygame audio feeder (R-MUSIC).
        access_log=debug
    )

if __name__ == "__main__":
    run_server(debug=True)