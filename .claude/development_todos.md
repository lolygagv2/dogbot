# WIM-Z Development TODO List
*Last Updated: 2026-11-09 · Release 2026.10.2 (OTA era — "Build N" retired)*

## Current Status: Release 2026.08.3 — OTA-managed fleet, SG intelligence shipped

**Build Phase:** CORE COMPLETE — hardening + manufacturing prep
**Fleet:** 4 active units (tb1, tb2, tb4, tb5) on one codebase + per-unit profiles, **all on the OTA layout**. tb3 (China) assumed permanently offline — excluded from fleet counts.
**Current Focus:** Freeze RCA, validation of scheduler + summaries, SG live E2E test, data-layer refactor (design phase)

---

## 🔥 CURRENT OPEN ITEMS (September 2026)

### Reliability / Safety (highest priority)
- [ ] **Silent hard-freeze RCA** — recurring lockups with no kernel/software trace (corrupt journal). Confirm power-delivery/brownout vs hang. **Evidence collector armed on treatbot2**: `wimz-power-watch.service` samples throttled/EXT5V/temp/core-V to `logs/power_watch.csv` every 30s, fsync'd, so the last pre-freeze sample survives the power cycle. Next step: read that CSV after the next freeze — EXT5V sag/throttled≠0 before the gap = brownout; rails healthy up to the gap = true hang. Note: units stable since returning from beta (2026-09-01).
- [ ] **tb5: replace the battery divider with an INA260** (added 2026-12-18) — the ~60:1 divider + ADS1115 A0 on tb5 is failing: four recals in 6 months (51.29 → 55.58 → 58.21 → 69.19), now reads 16.3–20.9 V at boot on a 4S pack (max 16.8 V) so the app shows 100% always, and the raw adc jumps ~6% within a minute. HARDWARE: INA260 (built-in shunt, 36 V / 15 A — pack is 16.8 V, 5 A continuous, 6–7 A peak; confirm against the datasheet) in series on the battery positive lead, wires rated ≥7 A, I2C address strapped off 0x40 (PCA9685 is there; ADS1115 is 0x48). Voltage-only first. SOFTWARE: new reader in `services/power/` used by the battery monitor when the chip is present, ADS1115 fallback on other units; no per-unit calibration factor. Later: charge counting from the current reading for a real %. If it behaves, make it the fleet standard. Context: 2026-12-17 a hung ADS1115 read froze relay status for 93 min (fixed 421538a — link now survives, cause of the hang unknown).
- [x] **Power-button SPOF redesign** — SOLVED (Aug 2026): every robot now has a hardware-direct OFF switch, no software in the kill path.
- [x] **RTC batteries installed fleet-wide** (Aug 2026) — cross-boot timestamps are now trustworthy; retire the old "never trust cross-boot timestamps" caveat.
- [x] **treatbot2 dispenser** — root cause was a bad crimp on a stepper coil wire (repaired); the TMC2209 chip was fine.

### ROBOT-STATE v2 (branch `robot-state-v2`, built 2026-11-19, NOT deployed)
- [ ] **Live checks after deploy** — scheduled missions (one program mission, one timed Silent Guardian) fire with `mission.data.dog_id` as the session dog; `set_sleep false` then the relay's greeting clip right after waking: the startup clip plays, then the relay speech, neither cut (`journalctl -f | grep "held .* for the wake greeting"`); real timings for `set_sleep false` and for an action command sent to a sleeping robot (expect `expired`, then awake).
- [ ] **Fix intermittent `tests/core/test_mission_scheduler_timers.py`** (after this release, Morgan 2026-11-19) — the check "mission.completed with rewards 0 + schedule_mission_id" reads the event list right after the mode is cleared, before the scheduler has published `mission.completed`; fails about 1 run in 5 on `main` too. Make the test wait for the publish.

### Live verification needed (fixed in code 2026-10-03, service NOT yet restarted — Morgan: `sudo systemctl restart treatbot.service`)
- [ ] **Video aspect flapping** — ABR Low tier was 640x480 (4:3) + REMB-floor misread flipped tiers every 5-15 s (751fe5b). Verify: live video on LAN, `journalctl -f | grep ABR` settles at high and stays; view keeps one shape. If the app still resizes, ask app Claude whether the video container follows track dimensions (should be a fixed 16:9 letterbox).
- [ ] **"Dog"+"Elsa" double box** — tracker dedupe self-defeat + tag-0 falsy bugs (d3d2dc6). Verify in COACH with tag hidden half the time.
- [ ] **Gimbal oscillation / legs cut off** — new framing controller in `pan_tilt.py` (8510ad9). Verify: Elsa walks toward camera, `journalctl -f | grep -i reframe` shows ≤1 reversal per approach. Kill switch: `POST /camera/manual_control {"active": true}`.
- [ ] **Coach SIT recall** — ⚠️ 2026-10-20 journal audit: coach mode was NEVER entered 10-14→10-20 (idle/manual only, inference paused on every tick); the "sit" cues were `play_voice`, not `force_trick`, so nothing below has been exercised live yet. Test in COACH mode. App question: does the local-mode sit button send play_voice? — behavior routing by dog_index, no cached re-publish, relaxed clip skip, geometric SIT override, spin gate 4 frames (a9277f9). Verify ×10 sits at 1.5–3 m, expect ≥8 rewarded and "sit" label on her box. Retrain LSTM ONLY if still poor after this.
- [ ] **Battery %** — Li-ion SoC curve + single formula + tb5 factor 58.21 (DMM 15.60 V vs adc 0.268) (cc2963a). HARDWARE: third upward recal in 5 months on tb5 → inspect/replace divider resistors + sense connector. Verify `/battery/status` ≈ DMM; app % == robot %.

### Live verification needed (fixed in code 2026-10-20, tb4)
- [ ] **Local-AP drops when phone idles** — journal 2026-10-19 02:01-02:14 showed the WiFi monitor tearing the AP down every 2 min once the idle phone dropped off (~2 min hole each, phone could not rejoin). Fix: AP held for 10 min after the last phone sighting (`WiFiManager.AP_STA_GRACE_S`), rejoin backoff 2/4/8/16/30 min, first retry skipped when no saved SSID was in the pre-AP scan cache, hostapd `disassoc_low_ack=0 ap_max_inactivity=3600 skip_inactivity_poll=1`, dead WebRTC sessions pruned when the local WS reconnects. Verify: local mode, lock the phone 5 min, unlock → app reconnects to the SAME AP with no "AP mode soon" hole; `journalctl -f | grep "WiFi monitor"` shows "phone was on the AP Ns ago — keeping AP up". APP SIDE (Flutter repo, still needed): auto-reconnect /ws/local with backoff and re-send `webrtc_request` after a reconnect instead of requiring an app restart.
- [ ] **Dispenser: multiple treats / beam misaligned** — 30-day journal: 11 of 35 dispenses needed the retry ladder (beam missed a treat that fell → extra rotations). Fix: beam level check before every dispense (blocked at rest → one rotation on motor truth), miss tracker (3 of last 4 first rotations unconfirmed → `beam_suspect`, auto re-dispense off until the beam confirms again or calibration passes), cancelled ladder no longer flags empty/jammed, API double-tap cancel ignored inside the first 2.5 s, Xbox LB ignored while a dispense is in flight. New: `GET /treat/beam/status`, `POST /treat/beam/calibrate` (rest sample + one slot + verdict). Verify: `curl -X POST localhost:8000/treat/beam/calibrate` with a loaded slot → `ok` with `first_break_ms`; block the chute → `blocked_at_rest`; 10 Xbox LB taps → exactly 10 treats, no "EMPTY/JAMMED" unless truly empty.

### Live verification needed (fixed in code 2026-12-06, tb1 — service NOT restarted)
- [ ] **Treat beam is the source of truth** — 2026-12-06 pull showed the manual count meaningless (treats_loaded -24 / given 80 / capacity 44) and on 2026-10-11 SG counted 8 of 8 beam-failed dispenses as treats (dispense_log confirmed=0, attempts=4), each taking ~37 s, with a sticky DISPENSER EMPTY/JAMMED until restart. Now: settings `dispenser_state` (ok|empty|jammed|sensor_fault), `dispenser_state_since`, `treats_est_remaining`; `dispense_treat()` returns a truthy `DispenseResult` (confirmed, treats_counted, assumed, dispenser_state, attempts); empty/jammed = one probe rotation (~9 s), first treat seen clears it; SG/coach/missions count confirmed treats only; status adds `dispenser_state`, `treats_level`, `dispenser_state_since`. Off switch: `dispenser.dispenser_beam_truth_enabled: false` in the robot yaml + restart. Tests: `tests/reward/test_dispenser_beam_truth.py` (14 checks). Verify after restart (carousel steps A-D): A empty + Treat -> ladder + "DISPENSER EMPTY/JAMMED"; B Treat -> "DISPENSER PROBE: no treat (state empty)" < 12 s; C fill, Treat -> "DISPENSER REFILLED: treat seen after empty"; D SG empty quiet -> "Treat NOT dispensed (dispenser empty) - praise only", no "cooldown started".
- [ ] **Trial-data caveat** — the dispenser writes its own `rewards` row with `behavior` = the caller's behavior arg; SG/missions pass none, so every SG/mission dispense ALSO produced a `behavior=''` rewards row (the 2026-12-06 trial-8 pull counted those as "manual"). Not changed here.

### Live verification needed (fixed in code 2026-11-12, tb1)
- [x] **Bark detection silently suppressed forever by a paused track** — FIXED 2026-11-12. Voice clips and music share the one `pygame.mixer.music` stream, and pygame keeps reporting `get_busy() == True` while that stream is PAUSED. `usb_audio._start_bark_suppression_monitor()` used `get_busy()` as its only "speaker is making sound" test, so after any pause the monitor re-armed `suppress_detection(0.4)` every 200 ms indefinitely — **Silent Guardian went deaf while the speaker was silent** (sink monitor measured RMS 0, peak 0) and `/audio/status` still read `playing:false`, which is why it hid for so long. Caught on tb1 while verifying the 2026-11-12 pull. Fix: explicit `_paused` flag maintained by `play_file`/`pause`/`resume`/`stop`, plus a `MAX_BARK_SUPPRESS_S = 30 s` ceiling on the monitor thread so no future stuck state can pin suppression again. NOTE: `_music_playing` is NOT usable for this — it is set only for playlist music while the monitor runs only for non-music, so `if not self._music_playing: break` would abort on every voice clip and destroy echo suppression (a regression test pins this). Tests: `tests/media/test_usb_audio_bark_suppression.py` (6 checks, no hardware; 4 of them fail against the pre-fix file). Verify live: play music, pause it, then `journalctl -f | grep "speaker echo"` must go quiet instead of repeating every 0.4 s; bark at the robot and confirm a `bark_episode` still lands.
- [x] **tb1 ultrasonic — bench-verified 2026-11-12** — tweeter sound card (USB 12d1:0010) hot-plugged on tb1 2026-11-12 and given stable ALSA id `ultra` by `scripts/85-wimz-ultra-audio.rules`; `ultrasonic_enabled: true` + the treatbot5 style block replicated into `config/robot_profiles/treatbot1.yaml`. PCA9685 ch 2 (amp power) is free on tb1 (the removed winch-servo channel). The LM386 amp + piezo horn wiring on this unit has NOT been confirmed. VERIFIED 2026-11-12 (Morgan): `--amp on` powered the LM386 and `--test` played the audible 2 kHz tone through the horn — card -> amp -> tweeter confirmed good, amp relay left OFF. tb1 is now a second unit that can run the Silent Guardian ultrasonic styles. Still worth a real SG run with a dog present to confirm the styles fire at the right level (as tb5 did with Elsa 2026-11-11).
- [x] **Hot-plugging the tweeter card steals the robot's voice** — CONFIRMED and fixed on tb1 2026-11-12 (the 2026-11-11 tb5 symptom, reproduced): PipeWire opened the KT card and the echo-cancel playback stream landed on it with the C-Media speaker left SUSPENDED. `scripts/51-wimz-ultra-disable.lua` fixes it, but its install comment was wrong for a live unit — now rewritten. Installing it requires **stopping treatbot first** (it holds the C-Media hw PCM via the `plughw:2,0` bark fallback, so pipewire cannot reacquire the card and C-Media vanishes from `pactl list short cards`) and restarting **all three** of `pipewire pipewire-pulse wireplumber` (echo-cancel is loaded by pipewire, not wireplumber; a wireplumber-only restart orphans the echo-cancel stream on sink 4294967295, `arecord -D default` then times out and bark detection drops to `plughw:2,0` logging "AEC will be bypassed"). Check after any such change: `pactl list short sink-inputs` — echo-cancel must target the C-Media sink id, never 4294967295.

### Mission scheduler — persisted timers shipped 2026-11-07 (tb5)
Was: `MissionScheduler.enable()` never called at boot, 60 s tick, state in memory only → nothing scheduled ever fired.
Now: armed in `_init_orchestrators`, 5 s tick, per-schedule `last_fired_at/last_run_at/last_run_id/last_result/next_fire_at`
persisted in `/home/morgan/dogbot/schedules/<id>.json` (atomic writes), re-armed on boot with catch-up inside the grace window.
Relay commands `schedule_mission` / `schedule_sync` / `cancel_mission` (command_result). Tests: `tests/core/test_mission_scheduler_timers.py`
(34 checks, no hardware) + `tests/integration/test_scheduler_restart_fires_live.py` (restarts the service, proves fire ≤30 s + `mission_run`).
- [ ] **Legacy embedded schedules** — 8 missions/*.json carry `schedule.auto_start: true` (morning_quiet_2hr, night_quiet_90pct, …). Kept OFF (`MissionScheduler.legacy_embedded_schedules = False`) so arming the scheduler at boot does not start multi-hour missions fleet-wide. Decide: migrate them to /schedules files per unit, or delete the flags.
- [x] **Relay → robot path for approved drafts** — SOLVED 2026-11-07: the relay ships missions in the `missions` settings key (push + GET on connect); `RemoteSettings.apply` → `MissionScheduler.apply_missions_setting(dog_id, value)` replaces that dog's relay set. `coach` / `silent_guardian` types are timed mode runs. Live test: `tests/integration/test_missions_setting_live.py` (15 checks, no restart). Boot log shows `[SCHED] missions setting dog=…` per dog.
- [ ] **Settings fan-out is last-dog-wins** — `RemoteSettings` keeps ONE document (`_meta.dog_id` = whichever dog was fetched last); treat_schedule / sg_sensitivity / quiet_hours of dog A are overwritten by dog B's on connect. Missions are the only per-dog key (they live in /schedules files keyed by dog_id). Pre-existing; needs a per-dog settings store if dogs ever get different policies.
- [ ] **Unwrapped relay GET values** — `apply()` now unwraps `{key,value,version}` for every key (the GET body was being stored wrapped, so `treat_schedule.daily_cap` etc. from GET never actually applied; pushes were fine). Verify after the next connect: `GET /settings` shows bare `treat_schedule {daily_cap:10,…}` not `{key:…}`.
- [ ] **Unsupported relay mission types** — `find_treat`, `spin` have no mission program → kept with `unsupported`, `next_fire_at: null`, `reason` on the entry (relay reads it). Either add programs or tell the relay which types this robot supports.
- [ ] **Relay push 12:33 2026-11-07 rejected "Missing start_time"** — the relay's live `missions` entries (`m_silent_guardian_0300_df34`, `m_coach_0300_1eb5`, `m_spin_0300_f48b`) carried their time in a key the first loader did not read. Parser now accepts times/time/at/HH:MM:SS/[{time}]/top-level and logs the first raw entry of every push; rejected entries stay visible with `reason`. VERIFY on the next relay push: `journalctl -f | grep "SCHED\] missions setting"` shows `N scheduled, 0 skipped` and the raw entry; if a shape still fails, the logged entry tells us which key to add.
- [ ] **/ws/local command unwrap** — `{"type":"command", ...}` frames dropped every top-level key except `command`/`data` (so `command_id` never reached the v2 path on the local socket). Fixed 2026-11-07 (outer keys kept). Verify the app's local-mode commands still work (motor/servo/led use the `data` wrapper, unchanged).
- [ ] **`cooldown_hours`** no longer consulted — slot semantics (one fire per slot) replace it. Remove from app UI or map to grace.

### Relay CONTRACT v2 FINAL — robot slice shipped 2026-11-06 (tb5), live verification needed
Spec: `.claude/API_CONTRACT_v1_3.md` §"Relay CONTRACT v2 FINAL". Unit tests (8 files, all PASS): `tests/cloud/`, `tests/reward/test_treat_policy_windows.py`, `tests/media/test_sound_registry_override.py`, `tests/api/test_ws_command_result_local.py`. Relay side still owed: `POST /events`, `GET /api/dogs/{dog_id}/settings`, `settings_updated`/`sound_updated` pushes, `command_id` on command frames, `/agent/utterance`.
- [ ] **Outbox → POST /events** — `GET localhost:8000/events/outbox` shows pending rows growing while the relay has no `/events` route (expected 404/5xx → `[OUTBOX] POST /events failed; retry in Ns` with 1→60 s backoff, pending capped at 20k, `status` rows pruned first). Once the relay ships the route: pending drains in order, `journalctl -f | grep OUTBOX` shows "posted N/N". Restart while offline → `sqlite3 data/wimz.db "select count(*) from relay_outbox where sent_at is null"` unchanged (durable).
- [ ] **Event derivation with a real dog** — `journalctl -f | grep "\[EVENT\]"`: bark_episode closes 30 s after the last bark with bark_count/peak_db/severity; SG intervention row appears at the outcome with kind/result and the episode id; settle 5 min after a quiet outcome; `treat` rows carry source (app for taps, auto for coach/SG, agent for run_trick); `status` every 60 s with light_level 0-255. Pacing false-positive watch during play → set `pacing_enabled: False` in `services/cloud/behavior_events.py` CONFIG if noisy.
- [ ] **Settings** — until the relay serves `GET /api/dogs/{id}/settings` the log says "GET settings for <dog> -> 404"; cached document (treatbot.db `remote_settings`) applies on boot. Local test: `curl -X POST localhost:8000/settings -d '{"treat_schedule":{"daily_cap":5,"windows":[{"start":"22:00","end":"06:00","multiplier":0}]}}'` → `GET /settings` reflects it; coach treat at 23:00 refused with "Dispense blocked by treat policy: window_blocked" while an app tap still dispenses. `sg_sensitivity {"level":"high","escalate_after_s":45}` → SG log shows threshold 1 / window 45.
- [ ] **Commands with command_id** — `curl -X POST localhost:8000/tools/take_photo -d '{"with_hud":true}'` → command_result with jpeg_b64; `/tools/run_trick -d '{"cue":"sit"}'` from IDLE: CoachMode announcement, sit cue, pose, ONE treat, back to IDLE (`[TRICK] restored mode -> idle`), total < 60 s; from SG → `busy` unless `force`. `/tools/standby` stops audio and returns to idle. `[TOOL]` line + wimz `tool_call` row per call.
- [ ] **Sounds** — `POST /sounds/default/sit/replace` (b64 mp3) → next sit cue plays the override; `/sounds/reset_all` → factory; `git status` shows `VOICEMP3/wimz` untouched; relay `sound_updated{url:null}` resets one id.
- [ ] **agent_utterance** — needs the relay `/agent/utterance` route; records ≤30 s WAV (bark detector paused like PTT), expects `{audio_url}` and plays it via play_sound (interrupts music; SG calming music re-chains itself).
- [ ] **Midnight reset** — `journalctl --since 00:00 | grep "daily counters reset"` once per night (TreatPolicyMidnight thread; nothing called `reset_daily_counters()` before).
- [ ] **Stills on treat / high bark_episode** — dispense a treat → ~2 s later a HUD-off still is captured (`data/media/...jpg`) and uploaded to `POST /api/media/upload`; the `treat` row carries `data.image_url` (check `journalctl -f | grep -E "\[EVENT\] treat|MEDIA"`). While the relay rejects the upload the row goes out without `image_url` (no delay beyond the 2 s). Kill switch: `stills_enabled: False` in `services/cloud/behavior_events.py` CONFIG.

### Live verification needed (fixed in code 2026-10-24, tb4 — service restarted 11:35, all unit tests PASS)
- [ ] **Night-vision setting stuck / "waiting for the robot" (AP mode)** — `/ws/local` had NO `set_night_mode_override` command ("Unknown command") and `night_mode_state` was pushed over the relay only, so a local-mode app never heard the robot. Now: `initial_status.night_mode` + `night_mode_state` event on every local connect; `set_night_mode_override` (also accepts `mode`/`value` and day/daytime/night/auto spellings) and `night_mode_status` pull on `/ws/local`; the controller pushes state to relay AND local WS, and echoes even when the override is unchanged; relay sends `night_mode_state` on `user_connected` (was: only on transition / 60 s heartbeat). REST `/night_mode/override` accepts the same aliases. Verify: AP mode → Settings → Daytime: label updates within a second, feed goes colour; `journalctl -f | grep NightMode` shows "override: X -> force_day". If the app STILL says waiting: it is sending some other command name — grep the journal for "Unknown contract command" and bring the name here.
- [ ] **Photos "in night-vision mode" = red/blue channel swap (Morgan 100% on this; confirmed from the files)** — every photo saved last night had a BLUE tan dog and brown blue-jeans. The night-mode controller never switched the camera (no transition in any boot since the force_day override was saved 2026-10-10; tb4 had a standard IR-cut IMX708 fitted that day — Morgan swaps std/NoIR often, so the variant is now read at boot, see 2026-10-24 camera-variant item). The photo path did `cv2.COLOR_RGB2BGR` on a frame that is already BGR (picamera2 'RGB888' = BGR in memory, `picamera2/request.py` FORMAT_TABLE; the live WebRTC track treats it as BGR and looks right). Removed at all five sites: `services/media/photo_capture.py`, `services/media/video_recorder.py` (recording loop + timed clip), `modes/night_sentry.py` snapshot, `api/server.py` `/camera/snapshot`. The settings screen said "night vision" because it never received `night_mode_state` (previous item) — two bugs, same symptom. Verify: app take-photo → colours match the live video; coach recordings (`data/media/...mp4`) in colour; `tests/media/test_photo_colour_order.py` PASS.
- [ ] **Camera variant read at boot, never assumed (Morgan 2026-10-24: "the tb4 cameras change type all the time, i swap them")** — the yaml, hardware_specs and the 10-24 commit message all asserted which IMX708 Wide (standard IR-cut vs NoIR) tb4 carries; wrong premise. Now `detector._apply_saved_calibration()` reads libcamera's sensor Model (`imx708_wide` / `imx708_wide_noir`, exposed as `detector.camera_model`) and `camera_detect.select_day_profile()` applies `camera.noir_day_profile` (restored 2026-05 static gain lock) or `camera.standard_day_profile` ({} = AWB auto) from the robot yaml; flat legacy keys remain the fallback for other units. Night-mode `get_status()` carries `camera_model` / `camera_variant`. Takes effect on the next service restart (not restarted — Morgan is observing the 11:35 fixes). Verify after a swap: `journalctl -u treatbot -b | grep "Camera model"` names the fitted module and the profile keys applied; NoIR fitted → daytime colours not pink/green without any yaml edit. `tests/perception/test_camera_variant_profile.py` 6 PASS.
- [ ] **Lag after hours of use — memory** — rss 540 MB at boot → 1.4 GB on the FIRST coach entry (boots 00:21 and 01:53: 715→999 MB in 6 s, →1386 MB by +50 s), then flat (boot -1) or +6 MB/min across repeated coach sessions (boot -2, to 1.72 GB). Root cause of the big step: `ai/bark_classifier.py` fell back to importing FULL tensorflow 2.20 (+505 MB RSS, 10-20 s, pulls JAX) because `tflite_runtime` was not installed — just to run the 7-class bark-emotion model. With VS Code server (~1 GB) + claude on the same 4 GB Pi the 512 MB swap filled (434/512 used at 11:14). Fix: `ai-edge-litert==2.3.0` installed in env_new + requirements.txt; classifier prefers it (measured: +24 MB import+model, predict() OK). tflite_runtime 2.14 cannot run the model (FULLY_CONNECTED v12) — removed. Verify: enter COACH, `journalctl -f | grep -E "rss_mb|interpreter runtime"` → "Bark classifier interpreter runtime: ai_edge_litert", rss step at coach entry ≈ +300 MB (Hailo/LSTM/recorder), NOT +700. FLEET: other units get it via OTA (requirements.txt changed → updater runs pip); offline units: `env_new/bin/pip install ai-edge-litert==2.3.0`. Creep across coach sessions (boot -2, +6 MB/min, 1426→1720 MB): live test 2026-10-24 12:00 — 6 idle↔manual cycles (12 camera reconfigs) flat at 520-550 MB; 5 coach↔idle cycles 558→560 MB for four cycles then +130 MB on the fifth with no new loader in the journal; thread count (54) and fd count (200) flat, bus.subscribe dedupes bound methods → no Python-object leak found. Matches glibc arena growth (54 threads, default up to 32×64 MB arenas, no trim). Mitigation installed: `/etc/systemd/system/treatbot.service.d/20-malloc.conf` (`MALLOC_ARENA_MAX=2`, `MALLOC_TRIM_THRESHOLD_=131072`; repo copy `scripts/systemd/20-treatbot-malloc.conf`, NOT yet in the installer/OTA for other units). `[RTC-MEM]` now logs `anon=` (private heap) and `threads=` every 10 s. Verify over a long session: `journalctl -f | grep RTC-MEM` — rss should plateau ≈ 900 MB-1.0 GB in coach; anon rising >5 MB/min with threads flat = still leaking → bring the line here.
- [ ] **Lag — Xbox reader flood** — 02:44:04 the xbox process logged 28,408 "Error reading event: I/O operation on closed file" lines in ONE second (`_reopen_device` closed the stale fd, open() of the new node failed, select() on the closed file raised ValueError → generic handler, no sleep). Fix: ValueError/EBADF/ENODEV take the disconnect path (5 s back-off + reopen), other errors rate-limited (1 log / 5 s + 0.1 s back-off), reopen swaps fds only after the new open succeeds. Picked up automatically: `xbox-controller.service` is a fresh process each time the controller connects (it exits when /dev/input/js0 is absent). Verify: turn the controller off mid-session → journal shows ONE "disconnected — reopening device every 5s", no flood; turn it back on → "reconnected".
- [ ] **SIT label flashing on/off with different 9x% values** — `DogTracker.update_dog_behavior()` wrote the label to ONE entry (anonymous `-(idx+1000)` if present, else the named one) while `get_tracked_dogs()` hides an anonymous entry overlapping a named box, so whenever both existed (identity arriving/expiring, index flip) the label went to the hidden entry and the drawn box blinked; the box blanks after 2 s without a fresh result, and the first coach session also ran at 2-5 inference FPS while tensorflow was importing (see memory item) → long gaps. Fix: label every entry describing the animal (index + name + bbox-IoU>0.3), detector passes the detection bbox. Verify in COACH: "sit NN%" stays on the box continuously while Elsa sits; journal `Behavior detected during coaching: sit` lines arrive every ~0.3 s (cooldown_s sit=0.3). Detection itself worked when it ran: 02:05:42 "SUCCESS! … held=1.1s, conf=0.98, watch_time=4.8s". Precision knobs if still noisy (NOT changed): `services/ai/pose_validator.py` temporal_window=4 / temporal_threshold, `core/behavior_interpreter.py` debounce 2 / sticky 5 / hold 1.0 s, `configs` sit confidence 0.65.

### APP (Flutter repo) + RELAY SERVER (api.wimzai.com) — owed after the 2026-10-23 robot fixes
Robot-side changes are live on tb4 (commits 87793ff, 4532af6, a863194). Each item below is what the OTHER side must do, with the robot contract it talks to.

**Relay server — stale-session "superseded" loop (root cause lives here)**
- [ ] **Evidence:** 2026-10-23 12:07:23–12:08:49 EDT, device `wimz_robot_04`, session `9be6f2fd-4237-48a1-bcf6-03d12f5fff2c`. Relay sent `{"type":"webrtc_close","reason":"superseded","session_id":"9be6f2fd…"}` to the robot every ~2 s (37×) right after each `user_connected`; the robot never received a `webrtc_request` for ANY session in that window and never created 9be6f2fd. A robot reboot (fresh `robot_connected`) cleared it. Pull the relay log for that window and find where 9be6f2fd was created (most likely while the robot was offline on its setup AP 12:03–12:05).
- [ ] **Fix 1 — clear sessions on robot (re)registration:** when a robot sends `robot_connected`, drop every session the relay holds for that `device_id` (they cannot be valid — the robot has no peer connections after a connect). Same on `robot_disconnecting` / socket close.
- [ ] **Fix 2 — forward the request after supersede:** when a new `webrtc_request` supersedes an old session, send `webrtc_close(superseded)` for the OLD id AND still forward the NEW `webrtc_request` to the robot. Today the request seems to be swallowed, so the robot can never answer and the app never gets an offer.
- [ ] **Fix 3 — don't create a session for an offline robot:** if the robot is not registered, answer the app with `robot_offline` instead of parking a session that will later shadow the real one.
- [ ] **Robot-side safety net already in place (not a substitute):** robot re-registers after 5 unknown-session closes within 20 s when it has no live stream (`relay_client._note_unknown_close`, 2 min cooldown). Journal line: "re-registering with the relay to clear the stale session". If you see it, the server bug fired.

**App — connection loop after a WiFi change**
- [ ] **Reconnect backoff:** the app reconnected the relay websocket every ~2 s for 90 s. Use exponential backoff (1, 2, 4, 8 … 30 s) and stop after N failures with a visible "Robot not reachable — retry" state instead of a silent loop.
- [ ] **Never reuse a WebRTC session id across reconnects:** generate a fresh `session_id` for every `webrtc_request`; never persist one. If the app does NOT reuse ids, then 9be6f2fd was relay-side only (see above) — confirm either way.
- [ ] **Handle `webrtc_close reason=superseded` for an id the app is not using:** ignore it (log), do not tear down the socket and reconnect.
- [ ] **Local WS (`/ws/local`) auto-reconnect with backoff + re-send `webrtc_request`** after the robot's AP comes back (owed since 2026-10-20; robot now keeps the AP up for idle phones but the app still needs a restart to get video back).

**App — WiFi provisioning (local mode / setup)**
- [ ] **`POST /system/wifi/connect` now returns immediately** with `{"success":true,"pending":true,"ssid":…,"ap_ssid":"WIMZ-xxxx","message":…}` (HTTP 200; `success:false,pending:true` if a connect is already running). The robot then drops the WIMZ AP to try the network, so the phone WILL lose the connection — that is expected, not an error. Do NOT show "invalid password" on a dropped request.
- [ ] **Show the outcome from `GET /system/wifi/connect/status`** → `{"job":{"state":"idle|connecting|done","ssid","success","message","has_internet","ap_restarted","started","finished"}}`. Poll it for up to ~3 min: reachable again either on home WiFi (success → `http://<robot-ip>:8000`) or, on failure, when the WIMZ AP comes back (`ap_restarted:true`, `message` = "Wrong password. Please try again." / "Network not found…" / "Connection failed…"). Phone-side UX: "WIM-Z is joining '<ssid>'. If the WIMZ-xxxx network reappears in about a minute, the password was rejected — rejoin it and try again."
- [ ] **Setup page (captive portal) already does this** — `GET /connect/status` on `http://192.168.4.1`; mirror its wording.
- [ ] **PTT in the same room:** the robot now mutes its mic for the whole clip, which breaks the clip-echo loop. The remaining feedback path is phone speaker → robot mic (live audio) → phone. App: duck or mute robot audio playback while PTT is recording/sending, and prefer the earpiece or headphones when the user is within earshot of the robot.

### Validation (blocking "done" claims)
- [ ] **Mission Scheduler** — validate auto-start, time-window enforcement, once/daily/weekly logic (implemented, never tested)
- [ ] **Weekly Summary** accuracy — verify before it becomes an owner/investor metric
- [ ] **SG live end-to-end test** — summary pull, Loop echo, `sg_status_pull` / `audio_loop` over /ws/local in AP mode, with a real dog
- [x] **Power-button NETWORK CANCEL — LIVE VERIFIED 2026-09-25 (tb5, Morgan)** — 5 s hold → WIMZ-5220 AP, phone joined, app Local Mode reached the robot. First attempt exposed the polkit bug (unprivileged nmcli writes denied from treatbot.service since ≥09-20; fixed 2219431 via sudo). Remaining: tb1/tb2/tb4 on site, Morgan updates manually: `cd /home/morgan/dogbot && git pull --ff-only && sudo bash scripts/ota/manual-update.sh` (installs watcher, restarts, verifies OTA layout intact).
- [ ] **Physical power button did nothing twice — LIVE WATCH (2026-10-23, tb4)** — Oct 20 06:34 and Oct 21 00:40 Morgan had to use Xbox A+B; `wimz-power-button.service` logged NOTHING between "Armed" and the shutdown (every other day it logs "Press released after 0.3s"). Rails were clean (power_watch.csv: throttled 0x0, EXT5V 4.95 V), no GPIO/lgpio errors, installed watcher identical to the repo. So the press never surfaced as an lgpio edge event — hardware (button/relay contact) or lost alert, undecidable from the journal. Watcher hardened (installed to /usr/local/bin + restarted 12:58): idle loop now `wait_for_active(0.02s)` + direct level read (`press_seen()`), logs "Press detected on GPIO20" at press START, 6 h "alive" heartbeat, logs the gpiozero pin factory. Next time it fails: `journalctl -u wimz-power-button.service -b` — "Press detected" absent = the press never reached GPIO20 (check button lead / relay module on pins 38/40); present but no shutdown = software, bring the log here. `tests/hardware/test_power_button_hold.py` extended (5 new PASS).
- [ ] **Push-to-talk echo loop — LIVE VERIFY (code 2026-10-23, tb4)** — Clip plays on the robot → live WebRTC mic streams it to the app → phone plays it → robot hears the phone → ... (Morgan: "endless loop, 4 quick replays"). The mic track was muted for only 0.2 s of the 5 s clip ("AEC handles the rest" — pygame does route through `echo_cancel_sink`, but it was not enough). Now `_play_single` mutes the mic track for the whole playback (30 s cap) and `release_audio_ptt_mute(0.7)` ends it 0.7 s after the speaker is actually done; `WIMZAudioTrack` drops the ~1 s of mic frames captured during the mute instead of streaming them. Verify: app PTT a 5 s clip in the same room → journal shows "WebRTC mic muted for playback" → "Playback completed" → "PTT mute released" → no replay on the phone. Still possible (not PTT-specific): phone speaker ↔ robot mic feedback in the same room while the live mic is on — app-side: duck/mute robot audio while the user is within earshot, or use the earpiece.
- [ ] **First-time WiFi connect at a new location — LIVE VERIFY (code 2026-10-23, tb4)** — Journal of the 12:01 boot (new location, `5G_503`): (a) wifi-provision tried all 10 saved profiles blind, 10 s `nmcli connection up` timeout each = 110 s of "Command timed out" ERRORs before the setup AP came up at 12:04:06; (b) portal `/connect` ran `save_credentials()` inline, whose first step tears the AP down → the phone never got the answer ("Connection failed" even with the right password; the robot has only ever received ONE credential submission, and it succeeded); (c) 12:07:23–12:08:49 the relay sent `webrtc_close reason=superseded` for session 9be6f2fd every ~2 s (37x) — a session this robot never had; no `webrtc_request` ever arrived; only the reboot cleared it. Fixes: `try_connect_known` scans first and only brings up in-range saved profiles (hidden profiles always; empty scan = old behaviour); `WiFiManager.connect_in_background()` + `GET /connect/status` (portal) and `GET /system/wifi/connect/status` (API) — `/connect` and `/system/wifi/connect` now answer at once with `pending:true`, the connect runs on a worker thread, failure restarts the AP, the setup page polls for the outcome and shows the last failure on reload; `relay_client._note_unknown_close()` re-registers with the relay after 5 unknown-session closes in 20 s (only with zero live WebRTC sessions, 2 min cooldown). Verify: power-cycle away from any saved WiFi → AP up within ~40 s of "WiFi Provisioning Service Starting" (was 2 min); portal connect with a WRONG password → AP returns within ~1 min and the page shows "Last attempt to join X failed: Wrong password"; right password → robot online, app connects without reboot. RELAY SERVER / APP (not fixable from the robot — SSH to api.wimzai.com was denied in-session): find why a stale session is kept for a robot that re-registered, and why the app reconnects every 2 s without re-sending `webrtc_request`; check relay logs for 2026-10-23 12:07 UTC-4, device wimz_robot_04, session 9be6f2fd.
- [ ] **Captive-portal password reveal + diagnostic log — LIVE VERIFY (code 2026-10-12, tb4)** — `setup.html` eye toggle on the password field; collapsible "Diagnostic log" panel polls `GET /log` (ring buffer of the last 200 `services.network.*` log lines, incl. wifi_manager's raw nmcli failure) every 3 s, plus phone-side events. Info only. Verify: hold power 5 s → join WIMZ AP → portal → type a wrong password, tap eye (shows it), Connect → log shows "Received credentials ... (password length N)" + "Failed to connect: ..." + the failure summary, and the log is still there after the AP comes back. Needs `treatbot.service` restart to go live.
- [ ] **Captive-portal auto-detect (deferred, Morgan's call 2026-09-25: button only for now)** — WiFi monitor/boot provisioner treat "associated but HTTP 204 probe fails/redirects" as no-WiFi and raise the AP on their own. Deliberately NOT done yet: we don't always know why WiFi fails, so don't let the robot "fix" it — the manual cancel avoids getting stuck without touching the saved profile.
- [ ] **bark_type stamp live verify** — live `bark` events now carry `bark_type`/`bark_label` (stamped in `bark_detector.py`, forwarded in `main_treatbot.py`, 2026-09-01); confirm app renders per-bark labels in live + history feeds

### Silent Guardian design decisions (user's call)
- [x] Expose `treat_eligibility_cooldown` (was hardcoded in `silent_guardian.py`) to profile yaml — now reads `session_limits.treat_eligibility_cooldown`, default 600s
- [x] **Post-cap behavior** (decided: keep intervening, no treats) — after the treat cap, SG now continues with verbal praise + LED and logs each quiet as `treat_given=False` (praise mitigates extinction; post-cap quiets now appear in history). `silent_guardian.py` treat-limit branch.

### Data / ML
- [x] **Data refactor — COMPLETE (2026-09-01, Phases 1-4 all shipped same day)** — spec v0.7, wimz.db is the single behavioral store (per-bark rows w/ types, sessions first-class w/ outcome_json, canonical dog ids, origin provenance); legacy backfilled (R5 reversed) + fleet history consolidated into wimz_fleet.db (4 robots, clone-deduped) + evidence pack. Retained as operational: rewards/missions/telemetry tables + the silent_guardian_sessions wire-compat shim (int session_id + summary_sent guard — retire when app drops int session ids). dogbot.db/missions.db archived to data/archive/.

---

## BUILD 40 VALIDATION CHECKLIST

### ✅ Code Changes Reviewed (Implemented in Build 40)
- [x] Mission field names fixed (`mission_name`→`mission_id`, `stage`→`stage_number`)
- [x] AI confidence display bridge added (`update_dog_behavior()` call)
- [x] Servo tracking auto-enable in COACH mode
- [x] MP3 download URL construction (relay relative path fix)
- [x] Coach progress/reward events added
- [x] GET /missions endpoint added

### ✅ Live Testing Complete
- [x] Mission progress events reaching relay with correct field names
- [x] Video overlay showing "sit 34%" confidence labels
- [x] Servo tracking checkbox working in app
- [x] MP3 upload flow working end-to-end (app → relay → robot)
- [x] Coach mode events visible in app

---

## PRIORITY 1: Unknowns (Need User Input)

### ❓ Coach Mode Status
- [x] Is bark detection filtering working? (claps/voice rejected?)
- [x] Are pose thresholds accurate? (sitting ≠ down/crosses?)
- [x] Full coaching session end-to-end tested?

### ❓ Silent Guardian Status
- [x] Bark → intervention flow working?
- [x] Escalation and cooldown working?

### ❓ App/Relay Integration
- [x] Is relay forwarding events correctly?
- [x] Is app displaying mission progress?
- [x] Are WebRTC video streams stable?

### ✅ Hardware Status
- [x] Servo calibration accurate (needs tweaking per unit)
- [x] Treat dispenser working reliably
- [x] Audio playback consistent

---

## PRIORITY 2: Verified Working (From Recent Builds)

### ✅ Build 40 (Feb 2, 2026)
- [x] Mission field names standardized
- [x] AI detection bridge to video overlay
- [x] Servo tracking auto-enable
- [x] Download song URL construction
- [x] Coach progress events
- [x] GET /missions REST endpoint

### ✅ Build 38 (Feb 1, 2026)
- [x] Video overlay race condition fix
- [x] Bounding boxes for unidentified dogs
- [x] Dog identification conservative defaults ("Dog" label)
- [x] Nudge servo tracking (gentle, 2°/sec max)
- [x] MP3 download via HTTP (not WebSocket)

### ✅ Build 36 (Jan 31, 2026)
- [x] Mission name aliases (stay_training → sit_training)
- [x] Frame freshness check (<500ms)
- [x] Faster detection (1.5s + 50% presence)
- [x] Default "Dog" label when ArUco unavailable

### ✅ Build 35 (Jan 31, 2026)
- [x] Schedule API with dog_id, schedule_id, type fields
- [x] Schedule types: once/daily/weekly
- [x] Auto-disable "once" schedules after execution

### ✅ Build 34 (Jan 31, 2026)
- [x] Mission presence detection fixed
- [x] Dog identification regression fixed
- [x] Video overlay emoji removal
- [x] Mode sync events (mode_changed)
- [x] Servo safety limits

### ✅ Earlier Fixes (Jan 2026)
- [x] Threading race conditions (timestamp validation)
- [x] Bark bandpass filter (400-4000Hz)
- [x] Pose thresholds (0.75 for lie/cross)
- [x] Presence-based detection (3s + 66%)
- [x] Retry on first failure
- [x] WIM-Z audio feedback system

---

## PRIORITY 3: Needs Rework/Testing

### Weekly Summary System (`core/weekly_summary.py`)
**Status:** Tested, not 100% accurate
- [x] Tested with live data (not fully accurate)
- [ ] Verify `generate_weekly_report()` returns accurate data
- [ ] Test API endpoints: `GET /reports/weekly`, `GET /reports/trends`

### Mission Scheduler (`core/mission_scheduler.py`)
**Status:** Implemented, type logic added in Build 35, NOT TESTED
- [ ] Auto-scheduling not yet tested
- [ ] Test time window enforcement
- [ ] Verify missions auto-start correctly

---

## PRIORITY 4: Future Enhancements

### Analytics System
- [ ] Daily summary endpoint
- [ ] Bark frequency trends
- [x] Treat usage stats (treat inventory tracking implemented)
- [ ] Bone score rating (1-5)

### Session Management
- [ ] 8-hour session tracking
- [ ] Session reset at midnight
- [ ] Max 11 treats enforcement

### Photography
- [ ] Burst mode
- [ ] Quality scoring
- [ ] Best photo selection

### Push Notifications — ✅ LIVE via Firebase (FCM/APNs)
- [x] **Shipped and verified 2026-08-30**: Firebase project `wimzpushy`; app slice 2026-07-30, relay slice deployed (relay 409f381, contract `PUSH_NOTIFICATIONS_CONTRACT_2026-07-30.md`); lock-screen banners confirmed with the app closed.
- The old AWS SNS plan in this file was never real — do NOT set up boto3/SNS.
- Panic/SG pushes reuse the generic push pipeline with PANIC text (no per-type FCM mapping; per-type app preference toggles don't gate generic pushes — accepted for v1).
- [ ] v2 (parked until Morgan prioritizes): bark-type-filtered pushes ("Distress barking detected"; mute demand/play) — unblocked by the 2026-09-01 per-bark `bark_type` stamp.

---

## Quick Test Commands
```bash
# Restart service
sudo systemctl restart treatbot

# Monitor logs
journalctl -u treatbot -f | grep -i "mission\|coach\|bark\|pose"

# Check mode
curl http://localhost:8000/mode

# Test missions endpoint
curl http://localhost:8000/missions

# Force coach mode
curl -X POST http://localhost:8000/mode/set -H "Content-Type: application/json" -d '{"mode": "COACH"}'
```

---

## Key Files Reference

| Purpose | File |
|---------|------|
| Main entry | `main_treatbot.py` |
| Mission engine | `orchestrators/mission_engine.py` |
| Coach mode | `orchestrators/coaching_engine.py` |
| Silent Guardian | `modes/silent_guardian.py` |
| Detector | `services/perception/detector.py` |
| Video overlay | `services/streaming/video_track.py` |
| Pan/tilt | `services/motion/pan_tilt.py` |
| Relay client | `services/cloud/relay_client.py` |

---

## Dropped Features

- **IR Navigation/Docking** - Hardware caused Pi startup failures

## ✅ Previously "Dropped" - Now Implemented

- **Direct LAN Connection** - Phone connects directly to robot WiFi (WIMZ-*) without relay

---

*Updated: September 2026 — Release 2026.08.3. Cleared solved hardware items (power switch, RTC, tb2 crimp), corrected push notifications to Firebase (live), fleet counts to 4 active units (tb3 offline), data refactor moved to design phase, added bark_type stamp + SG E2E validation items.*
