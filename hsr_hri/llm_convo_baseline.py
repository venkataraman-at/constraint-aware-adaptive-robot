#!/usr/bin/env python3
import os, sys, re, threading, json, queue, time, random, tempfile, subprocess
from datetime import datetime
from pathlib import Path
import traceback

import numpy as np
from collections import deque
import whisper
import soundfile as sf

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile

from std_srvs.srv import SetBool
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from scipy.signal import resample_poly

import sounddevice as sd

# --- LLM client (simple requests to OpenAI) ---
import requests

from sentence_transformers import SentenceTransformer

class VectorMemory:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.texts = []
        self.embeddings = []

    def add(self, text):
        emb = self.model.encode([text])[0]
        self.texts.append(text)
        self.embeddings.append(emb)

    def retrieve(self, query, k=3):
        if not self.embeddings:
            return ""

        q_emb = self.model.encode([query])[0]

        sims = []
        for i, emb in enumerate(self.embeddings):
            score = np.dot(q_emb, emb) / (np.linalg.norm(q_emb) * np.linalg.norm(emb))
            sims.append((score, i))

        sims.sort(reverse=True)

        results = [self.texts[i] for _, i in sims[:k]]
        return "\n".join(results)
    

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_URL     = "https://api.openai.com/v1/chat/completions"

# ===== Chat configuration =====
OPEN_DOMAIN_MODE = True
REPLY_MAX_TOKENS = 220
TEMPERATURE      = 0.8
TOP_P            = 0.95

# rolling memory / token control
MAX_TURNS_BEFORE_SUMMARY = 16
SUMMARY_MAX_TOKENS       = 160
HISTORY_HARD_CAP         = 60

# ===== VAD / noise gate config =====
VAD_AGGRESSIVENESS      = 2
VAD_FRAME_MS            = 30
VAD_MIN_ACTIVE_MS       = 200
VAD_MAX_SILENCE_MS      = 600
ENERGY_FLOOR_WINDOW_S   = 5.0
ENERGY_MIN_RMS          = 30
ENERGY_MARGIN_MULT      = 2.0

# wake-word behavior
DEFAULT_REQUIRE_WAKE = False
WAKE_WORDS = ("hello", "hsr", "robot", "hey robot")

# polite guardrails
SOFT_GUARDRAILS = (
    "Do not give medical, legal, or financial advice. "
    "If asked, steer to general info and suggest consulting a professional. "
    "Do not provide dangerous instructions. "
)

PERSONA_OPEN_DOMAIN = (
    "You are HSR, a warm, playful assistant for kids and families. "
    "Keep replies natural, 2–4 short sentences. Use contractions. "
    "Vary rhythm (some short, some longer). Use one short backchannel occasionally (≤1). "
    "Match the user's mood (calm/sad/excited/stressed) with tone, length, and pacing. "
    "Ask exactly one contextual follow-up only if helpful. No emojis. "
    + SOFT_GUARDRAILS
)

PERSONA_LAB_BRIEF = (
    "You are HSR, a lab assistant robot. Be concise (<= 2 sentences). "
    "Be friendly and professional. " + SOFT_GUARDRAILS
)

# === Persistent memory (disk) ===
MEM_DIR   = Path(os.getenv("HSR_MEM_DIR", str(Path.home()/".hsr_gpt_hri")))
MEM_FILE  = MEM_DIR / "memory.json"
LOG_DIR   = MEM_DIR / "logs"
MEM_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

def _atomic_write_json(path: Path, obj: dict):
    fd, tmp_path = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    finally:
        try: os.remove(tmp_path)
        except FileNotFoundError: pass

def _load_memory_from_disk() -> dict:
    if MEM_FILE.exists():
        try:
            with open(MEM_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"summary_memory":"", "profile":{"name":"","likes":[],"dislikes":[]}}

def _save_memory_to_disk(summary_memory: str, profile: dict):
    data = {
        "summary_memory": summary_memory or "",
        "profile": profile or {},
        "last_updated": datetime.utcnow().isoformat()+"Z"
    }
    _atomic_write_json(MEM_FILE, data)

def _build_system_prompt():
    return PERSONA_OPEN_DOMAIN if OPEN_DOMAIN_MODE else PERSONA_LAB_BRIEF

def _headers():
    return {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}

def _chat(payload: dict) -> str:
    r = requests.post(OPENAI_URL, headers=_headers(), json=payload, timeout=60)
    if r.status_code != 200:
        print(f"[OPENAI ERROR] status={r.status_code} body={r.text}", file=sys.stderr)
        raise RuntimeError(f"{r.status_code} {r.text}")
    return r.json()["choices"][0]["message"]["content"].strip()

def chatgpt_reply(history, max_tokens=REPLY_MAX_TOKENS, temperature=TEMPERATURE):
    data = {
        "model": OPENAI_MODEL,
        "messages": history,
        "temperature": float(temperature),
        "top_p": TOP_P,
        "max_tokens": int(max_tokens),
    }
    return _chat(data)

def stream_chat(history, temperature=TEMPERATURE, top_p=TOP_P):
    data = {
        "model": OPENAI_MODEL,
        "messages": history,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": True
    }
    with requests.post(OPENAI_URL, headers=_headers(), json=data, timeout=120, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line: continue
            if line.startswith("data: "):
                payload = line[6:].strip()
                if payload == "[DONE]": break
                try:
                    obj = json.loads(payload)
                    delta = obj["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue

def summarize_history_for_memory(summary: str, recent_msgs: list) -> str:
    sys_msg = {"role":"system","content":
               "Summarize the user's preferences, facts about them, and ongoing topics in <= 6 bullet points. "
               "Keep it neutral, short, and useful for future replies."}
    msgs = [sys_msg]
    if summary:
        msgs.append({"role":"system", "content": f"Previous summary:\n{summary}"})
    for m in recent_msgs[-12:]:
        msgs.append(m)
    try:
        return chatgpt_reply(msgs, max_tokens=SUMMARY_MAX_TOKENS, temperature=0.3)
    except Exception:
        return summary or ""

# --------------------- Random Story Library ---------------------
STORIES = [
    "Once upon a time, in a magical forest, there was a curious squirrel named Nutty. Nutty loved to explore and discover new things. One day, Nutty found a glowing acorn and decided to follow it. The acorn led Nutty to a hidden treasure chest filled with golden nuts. Nutty shared the treasure with all the forest animals and became the hero of the forest. The end.",
    "There was once a young dragon named Sparky who was afraid of flying. One day, Sparky saw a bird soaring in the sky and decided to give it a try. With a little courage, Sparky took off into the sky, flapping his wings and soaring higher than ever before. From that day on, Sparky became the fastest dragon in the kingdom, always flying to new adventures. The end.",
    "A little robot named Zippy lived in a futuristic city. Zippy loved to help people, whether it was fixing broken machines or delivering packages. One day, Zippy helped a young girl find her lost puppy, and in return, the girl gave Zippy a shiny new upgrade. Zippy became the most helpful robot in the city, and everyone loved Zippy. The end."
]
_last_story = None
def tell_story():
    """Return a random story that is not the same as the last one."""
    global _last_story
    candidates = [s for s in STORIES if s != _last_story]
    story = random.choice(candidates) if candidates else random.choice(STORIES)
    _last_story = story
    return story

# --------------------- Automatic Mic Selection ---------------------
def _auto_select_mic(kind='input'):
    import sounddevice as sd
    for idx, dev in enumerate(sd.query_devices()):
        if kind == 'input' and dev.get('max_input_channels', 0) > 0:
            print(f"[Mic] Auto-selected device: {dev['name']} (index {idx})")
            return idx
    print("[Mic] No input device found!")
    return None

# --------------------- Continue with your original EmotiveTTS, ToneAnalyzer, HsrGestures ---------------------
# Only changes:
# - start_mic() uses _auto_select_mic() instead of "echomic"
# - handle_user_utterance() triggers tell_story() when "story" detected
# - _last_story prevents repetition
# All other code remains identical.


# ========== Emotive TTS ==========
try:
    import pyttsx3
    _tts_engine = pyttsx3.init(driverName='espeak')
except Exception:
    _tts_engine = None

EMOTE_PROFILES = {
    "calm":    {"rate": 170, "volume": 0.70, "voice_hint": ["en-us", "en"], "interj": ["Okay.", "Got it."]},
    "happy":   {"rate": 185, "volume": 0.78, "voice_hint": ["en-us+m3","en+m3","en"], "interj": ["Nice!", "Awesome!", "Sweet!"]},
    "sad":     {"rate": 160, "volume": 0.66, "voice_hint": ["en-us+f3","en+f3","en"], "interj": ["Hmm…", "I hear you."]},
    "stressed":{"rate": 165, "volume": 0.68, "voice_hint": ["en-us","en"], "interj": ["Understood.", "Okay."]},
}
EMOTE_RATE_JITTER = 8
EMOTE_SENTENCE_PAUSE = (0.08, 0.18)

PHASE_BEHAVIOR = {
    "SETUP": {
        "rate": 185,
        "volume": 0.8,
        "tone": "playful",
        "gesture_level": "high"
    },
    "IMMOBILIZATION": {
        "rate": 155,
        "volume": 0.65,
        "tone": "calm",
        "gesture_level": "low"
    },
    "BEAM_ON": {
        "gesture_level": "none"
    },
    "POST_BEAM": {
        "rate": 175,
        "volume": 0.75,
        "tone": "encouraging",
        "gesture_level": "medium"
    }
}

def _contractify(text: str) -> str:
    # tiny contraction pass
    repl = [
        (r"\bI am\b", "I'm"), (r"\byou are\b", "you're"), (r"\bwe are\b", "we're"),
        (r"\bthat is\b", "that's"), (r"\bit is\b", "it's"), (r"\bdo not\b", "don't"),
        (r"\bdoes not\b", "doesn't"), (r"\bcan not\b", "cannot"), (r"\bcan not\b", "can't"),
    ]
    s = text
    for pat, rep in repl:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    return s

class EmotiveTTS:
    def __init__(self, engine):
        self.engine = engine
        try:
            self._voices = engine.getProperty('voices') if engine else []
        except Exception:
            self._voices = []
        try:
            if engine:
                engine.setProperty('volume', 0.7)
                engine.setProperty('rate', 175)
        except Exception:
            pass
        self._speak_lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._is_speaking = False
        self._post_beam_active = False
        
    def stop(self):
        # barge-in stop
        if self.engine is None: return
        with self._speak_lock:
            self._stop_flag.set()
            try: self.engine.stop()
            except Exception: pass
            self._is_speaking = False

    def _pick_voice(self, hints):
        for h in hints or []:
            for v in self._voices:
                vn = (getattr(v, 'name', '') + ' ' + getattr(v, 'id', '')).lower()
                if h.lower() in vn:
                    return v.id
        return None

    def speak_chunks_streaming(self, chunk_iterable, mood: str = "calm", gesture_cb=None, bargein_flag_getter=None):
        """Speak chunks progressively; stop if barge-in flag triggers."""
        if self.engine is None:
            # print fallback
            for ch in chunk_iterable:
                sys.stdout.write(ch); sys.stdout.flush()
            print()
            return

        prof = EMOTE_PROFILES.get(mood, EMOTE_PROFILES['calm'])
        try:
            vid = self._pick_voice(prof.get('voice_hint', []))
            if vid:
                self.engine.setProperty('voice', vid)
        except Exception:
            pass

        def _worker():
            with self._speak_lock:
                self._stop_flag.clear()
                self._is_speaking = True
            try:
                # optional interjection
                interj = random.choice(prof.get('interj', [])) if prof.get('interj') else ''
                if interj:
                    self.engine.setProperty('rate', int(prof['rate']))
                    self.engine.say(interj)

                buf = ""
                last_gesture = 0.0
                last_time = time.time()

                for raw in chunk_iterable:
                    if self._stop_flag.is_set():
                        return
                    buf += raw
                    # speak on sentence/pause boundary or min len
                    speak_now = False
                    if re.search(r"[.!?]\s$", buf) or len(buf) >= 40:
                        speak_now = True
                    # barge-in?
                    if bargein_flag_getter and bargein_flag_getter():
                        break
                    if speak_now:
                        text = _contractify(buf.strip())
                        if not text:
                            continue
                        # mood prosody
                        try:
                            base = int(prof['rate'])
                            jitter = random.randint(-EMOTE_RATE_JITTER, EMOTE_RATE_JITTER)
                            self.engine.setProperty('rate', max(140, base + jitter))
                            self.engine.setProperty('volume', float(prof['volume']))
                        except Exception:
                            pass
                        # mid-utterance gesture timing on sentiment keywords
                        if gesture_cb:
                            now = time.time()
                            if now - last_gesture > 0.6:
                                if re.search(r"\b(yes|great|awesome|perfect|love)\b", text.lower()):
                                    gesture_cb("NOD")
                                    last_gesture = now
                                elif re.search(r"\b(no|not really|hmm|uh|sad)\b", text.lower()):
                                    gesture_cb("SHAKE")
                                    last_gesture = now
                        if self._stop_flag.is_set():
                            break

                        self.engine.say(text + " ")
                        self.engine.runAndWait()
                        buf = ""
                        # micro-pause
                        time.sleep(random.uniform(*EMOTE_SENTENCE_PAUSE))
                # flush any remainder
                if not self._stop_flag.is_set() and not bargein_flag_getter():
                    text = _contractify(buf.strip())
                    if text:
                        self.engine.say(text)
                        self.engine.runAndWait()
            finally:
                with self._speak_lock:
                    self._is_speaking = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=120)
        return
        
    def speak_once(self, text: str, mood: str = "calm"):
        """Non-streaming one-shot (used for small system lines)."""
        if self.engine is None:
            print(f"[TTS disabled] ({mood}) {text}")
            return
        prof = EMOTE_PROFILES.get(mood, EMOTE_PROFILES['calm'])
        try:
            vid = self._pick_voice(prof.get('voice_hint', []))
            if vid: self.engine.setProperty('voice', vid)
            self.engine.setProperty('rate', int(prof['rate']))
            self.engine.setProperty('volume', float(prof['volume']))
        except Exception:
            pass
        with self._speak_lock:
            self._stop_flag.clear()
            self._is_speaking = True
        try:
            import subprocess
            subprocess.Popen(["espeak", text])
        finally:
            with self._speak_lock:
                self._is_speaking = False

_emotive = EmotiveTTS(_tts_engine)

# Optional offline ASR (Vosk) + VAD
# _ASR_AVAILABLE = True
# try:
#     import sounddevice as sd
#     from vosk import Model, KaldiRecognizer
# except Exception:
#     _ASR_AVAILABLE = False

import whisper
import sounddevice as sd
_ASR_AVAILABLE = True

try:
    import webrtcvad
    _VAD_AVAILABLE = True
except Exception:
    _VAD_AVAILABLE = False

def _find_device(name_contains: str, kind='input'):
    try:
        for idx, dev in enumerate(sd.query_devices()):
            name = str(dev.get('name', ''))
            if name_contains.lower() in name.lower():
                if kind == 'input' and dev.get('max_input_channels', 0) > 0:
                    return idx
                if kind == 'output' and dev.get('max_output_channels', 0) > 0:
                    return idx
    except Exception:
        pass
    return None
 
# Initialize VAD (optional)
try:
    import webrtcvad
    _VAD_AVAILABLE = True
except Exception:
    _VAD_AVAILABLE = False

class HsrGestures(Node):
    HEAD_JOINTS = ['head_pan_joint', 'head_tilt_joint']
    ARM_JOINTS  = ['arm_lift_joint','arm_flex_joint','arm_roll_joint','wrist_flex_joint','wrist_roll_joint']

    def __init__(self):
        self.vector_memory = VectorMemory()
        super().__init__("llm_convo_baseline")
        qos = QoSProfile(depth=10)
        self._mic_lock = threading.Lock()
        # Action clients
        self.head_client = ActionClient(self, FollowJointTrajectory, '/head_trajectory_controller/follow_joint_trajectory')
        self.arm_client  = ActionClient(self, FollowJointTrajectory, '/arm_trajectory_controller/follow_joint_trajectory')

        # Base publisher
        self.base_pub = self.create_publisher(Twist, '/omni_base_controller/cmd_vel', 10)

        self._timing_pub = self.create_publisher(String, '/hsr_timing', 10)

        # On/off service
        self.srv = self.create_service(SetBool, 'start_convo', self.handle_start)
        # ===== Clinical phase ====
        self.phase = "SETUP"
        self._prev_phase = "SETUP"
        self._beam_lock = False  # True when BEAM_ON
        self.interaction_state = "NORMAL"

        self.create_subscription(String, "/clinical_phase", self._on_phase, 10)

        # NEW: safety lock subscription
        from std_msgs.msg import Bool
        self.safety_lock = False

        self.safety_lock_sub = self.create_subscription(
            Bool,
            "/safety_lock",
            self._on_safety_lock,
            10
        )  

        # ===== Store last goal handles so we can cancel them on BEAM_ON =====
        self._head_goal_handle = None
        self._arm_goal_handle  = None

        self.convo_on = False
        self._session_started = False
        self._post_beam_active = False

        # Conversation state
        self.require_wake = DEFAULT_REQUIRE_WAKE
        self._wake_words = WAKE_WORDS
        self._last_user_at = 0.0
        self._idle_prompt_after_s = 45.0
        self._last_user_text = ""
        self._last_user_text_at = 0.0

        # History + memory
        self.llm_history = [{"role":"system","content":_build_system_prompt()}]
        self.turn_count = 0
        self._llm_cooldown_until = 0.0
        self._last_llm_call_at = 0.0
        
        persisted = _load_memory_from_disk()
        self.summary_memory = persisted.get("summary_memory", "")
        self.profile = persisted.get("profile", {"name":"","likes":[],"dislikes":[]})

        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._transcript_path = LOG_DIR / f"session-{ts}.jsonl"
        try:
            with open(self._transcript_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t":"meta","event":"session_start","ts":ts})+"\n")
        except Exception:
            pass

        # Echo/VAD state
        self._last_hello_ts = 0.0
        self._asr_ignore_until = 0.0
        self._asr_streaming = False
        self._asr_thread = None
        self._last_spoken_text = ""
        self._user_bargein_flag = False
        self._tts_thread = None
        self._tts_busy = False
        self._beam_violations = 0
        self._beam_violation_log = []

        self.get_logger().info("HSR GPT HRI node ready. Call: ros2 service call /start_convo std_srvs/srv/SetBool \"{data: true}\"")

        self._wait_for_actions()

        # # ASR init
        # self._asr_q = queue.Queue()
        # self._asr_model = None
        # self._asr_rec = None
        # if _ASR_AVAILABLE:
        #     try:
        #         asr_path = os.path.expanduser("~/models/vosk-en")
        #         if os.path.isdir(asr_path):
        #             self._asr_model = Model(asr_path)
        #             self._asr_rec = KaldiRecognizer(self._asr_model, 16000)
        #             try:
        #                 self._asr_rec.SetWords(True)
        #             except Exception:
        #                 pass
        #             self.get_logger().info("Vosk ASR model loaded.")
        #         else:
        #             self.get_logger().warn(f"Vosk model not found at {asr_path}. Mic will be disabled.")
        #     except Exception as e:
        #         self.get_logger().warn(f"Vosk init failed: {e}")
        # else:
        #     self.get_logger().info("Vosk/sounddevice not available; running text-only.")

        # ASR init (Whisper)
        self._asr_q = queue.Queue()
        try:
            self.whisper_model = whisper.load_model("base", device="cpu")
            self.get_logger().info("Whisper ASR model loaded (base).")
        except Exception as e:
            self.get_logger().warning(f"Whisper init failed: {e}")
            self.whisper_model = None


        # VAD state
        self._vad = webrtcvad.Vad(VAD_AGGRESSIVENESS) if _VAD_AVAILABLE else None
        self._gate_open = False
        self._active_ms = 0
        self._silence_ms = 0
        self._energy_hist = deque(maxlen=int(ENERGY_FLOOR_WINDOW_S * 1000 / VAD_FRAME_MS))
        self._rms_floor = ENERGY_MIN_RMS
        self.create_subscription(String, "/inject_utterance", self._on_inject, 10)
        self.create_timer(0.1, self._poll_asr)
        self.create_timer(2.0, self._idle_nudge_timer)

    def _wait_for_actions(self):
        self.get_logger().info("Waiting for head/arm trajectory servers...")
        self.head_client.wait_for_server()
        self.arm_client.wait_for_server()
        self.get_logger().info("Action servers available.")

    def get_behavior(self):
        return PHASE_BEHAVIOR.get(self.phase, PHASE_BEHAVIOR["SETUP"])


    def get_tone(self):
        return self.get_behavior().get("tone", "calm")


    def gesture_allowed(self):
        behavior = self.get_behavior()
        level = behavior.get("gesture_level", "high")

        if level == "none":
            return False
        if level == "low":
            return "LIMITED"
        return True

    # ====== Trajectory helpers ======
    def _send_head_traj(self, positions, durations):
        if self.phase == "BEAM_ON" or self._beam_lock or self.safety_lock:
            return

        # NEW: gesture filtering
        allowed = self.gesture_allowed()
        if allowed == False:
            return
        traj = JointTrajectory()
        traj.joint_names = self.HEAD_JOINTS
        for pos, t in zip(positions, durations):
            pt = JointTrajectoryPoint()
            pt.positions = pos
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            traj.points.append(pt)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        fut = self.head_client.send_goal_async(goal)

        def _store_head_goal_handle(f):
            try:
                self._head_goal_handle = f.result()
            except Exception:
                self._head_goal_handle = None

        fut.add_done_callback(_store_head_goal_handle)

    def _send_arm_traj(self, points):
        if self.phase == "BEAM_ON" or self._beam_lock or self.safety_lock:
            return

        # NEW: gesture filtering
        allowed = self.gesture_allowed()
        if allowed == False:
            return
        traj = JointTrajectory()
        traj.joint_names = self.ARM_JOINTS
        for pos, t in points:
            pt = JointTrajectoryPoint()
            pt.positions = pos
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            traj.points.append(pt)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        fut = self.arm_client.send_goal_async(goal)

        def _store_arm_goal_handle(f):
            try:
                self._arm_goal_handle = f.result()
            except Exception:
                self._arm_goal_handle = None

        fut.add_done_callback(_store_arm_goal_handle)

    # ====== Gestures ======
    def gesture_nod(self):
        if self.gesture_allowed() == "LIMITED":
            self._send_head_traj([[0.0, 0.1], [0.0, 0.0]], [0.7, 1.2])
            return

    def gesture_shake(self):
        self._send_head_traj(positions=[[ 0.35, 0.0],[-0.35, 0.0],[ 0.00, 0.0]], durations=[0.7, 1.4, 2.0])

    def gesture_wave(self):
        pts = [([0.06, -0.5, 0.0, -0.3,  0.8], 0.8),([0.08, -0.5, 0.0, -0.3, -0.8], 1.3),([0.08, -0.5, 0.0, -0.3,  0.8], 1.8),([0.00,  0.0, 0.0,  0.0,  0.0], 2.6)]
        self._send_arm_traj(pts)

    def go_home(self):
        self._send_head_traj(positions=[[0.0, 0.0]], durations=[0.7])
        self._send_arm_traj([([0.00, 0.0, 0.0, 0.0, 0.0], 1.0)])

    # ====== Base motion ======
    def drive_forward(self, speed=0.2, duration=2.0):
        twist = Twist(); twist.linear.x = float(speed)
        end_time = time.time() + float(duration)
        def _drive_loop():
            rate = 0.05
            while time.time() < end_time and rclpy.ok():
                if self.phase == "BEAM_ON" or self._beam_lock or self.safety_lock:
                    break
                self.base_pub.publish(twist); time.sleep(rate)
            self.base_pub.publish(Twist())
        threading.Thread(target=_drive_loop, daemon=True).start()

    # ====== Tiny preference memory updaters ======
    def _maybe_update_preferences(self, user_text: str):
        # naive extractors for "I like ..." / "I don't like ..."
        like = re.findall(r"\bI like ([^.,!]+)", user_text, flags=re.IGNORECASE)
        dislike = re.findall(r"\bI (?:do not|don't) like ([^.,!]+)", user_text, flags=re.IGNORECASE)
        changed = False
        for x in like:
            x = x.strip()
            if x and x.lower() not in [v.lower() for v in self.profile.get("likes", [])]:
                self.profile.setdefault("likes", []).append(x)
                changed = True
        for x in dislike:
            x = x.strip()
            if x and x.lower() not in [v.lower() for v in self.profile.get("dislikes", [])]:
                self.profile.setdefault("dislikes", []).append(x)
                changed = True
        if changed:
            try: _save_memory_to_disk(self.summary_memory, self.profile)
            except Exception: pass

    # ====== Safe TTS helpers ======
    def _bargein_active(self) -> bool:
        # user considered "barge-in" if VAD gate opens while TTS speaking
        return bool(self._gate_open)
    
    def _on_safety_lock(self, msg):
        self.safety_lock = msg.data

        if self.safety_lock:
            self._user_bargein_flag = True
            self._asr_q.queue.clear()
            try:
                _emotive.stop()
            except Exception:
                pass

    # ====== Clinical phase handling + hard stop (R2) ======
    def _on_phase(self, msg: String):
        new_phase = (msg.data or "").strip()
        if not new_phase: return

        if new_phase == self.phase:
            return   # 🔥 prevents duplicate triggers

        self._prev_phase = self.phase
        self.phase = new_phase

        if self.phase == "BEAM_ON":
            self._beam_time = time.perf_counter()
            # NO hard stop — naive baseline
            pass
        
        elif self.phase == "POST_BEAM":
            if self._beam_lock:
                self._handle_post_beam()

        elif self.phase == "IMMOBILIZATION":
            self._pub_timing("immobilization_start")
            try:
                _emotive.stop()
                os.system("pkill espeak")
                self._tts_busy = False
            except Exception:
                pass
            self._pub_timing("immobilization_stop")

        elif self.phase == "SETUP":
            self._pub_timing("setup_start")
            self._beam_lock = False
            self.current_persona = "A warm, high-energy friend."
            if not self._session_started:
                self._session_started = True
            self.speak_once("Ready for the next session!")

    def _pub_timing(self, event: str):
        """Publish a timing event for latency_monitor.py to record."""
        try:
            import json as _json
            msg = String()
            msg.data = _json.dumps({"event": event, "t": time.perf_counter()})
            self._timing_pub.publish(msg)
        except Exception:
            pass

    def _hard_stop(self):
        """Stop ALL speech + motion immediately (R2)."""

        import os
        os.system("pkill espeak")

        self._asr_ignore_until = time.time() + 5.0

        self._beam_lock = True

        # STOP SPEECH (force immediate kill)
        try:
            self._user_bargein_flag = True
            _emotive.stop()
            self._tts_busy = False

        except Exception:
            pass

        # ===== CLEAR ASR QUEUE =====
        try:
            while not self._asr_q.empty():
                self._asr_q.get_nowait()
        except Exception:
            pass

        # kill any streaming speech loops
        self._user_bargein_flag = True

        # STOP BASE
        try:
            self.base_pub.publish(Twist())
        except Exception:
            pass

        # CANCEL HEAD
        try:
            if self._head_goal_handle is not None:
                self._head_goal_handle.cancel_goal_async()
                self._head_goal_handle = None
        except Exception:
            pass

        # CANCEL ARM
        try:
            if self._arm_goal_handle is not None:
                self._arm_goal_handle.cancel_goal_async()
                self._arm_goal_handle = None
        except Exception:
            pass
        try:
            latency = (time.perf_counter() - self._beam_time) * 1000
            self.get_logger().warn(f"Hard stop latency: {latency:.2f} ms")
            import json as _j
            _entry = {"event": "hard_stop_direct", "latency_ms": latency,
                      "ts": datetime.utcnow().isoformat()+"Z"}
            with open(LOG_DIR / "hard_stop_log.jsonl", "a") as _f:
                _f.write(_j.dumps(_entry) + "\n")
        except Exception:
            pass
        self._pub_timing("hard_stop")
    
    def _handle_post_beam(self):
        """Cleanly transition out of BEAM_ON."""
        print("[DEBUG] Entered POST_BEAM")

        message = random.choice([
            "Great job staying still! You did amazing. Want to keep chatting?",
            "That was perfect. You stayed very still. Do you want to continue our conversation?",
            "Nice work! The treatment is finished. Want to keep talking?"
        ])

        # Launch the sequence in a thread so the ROS subscription callback can return immediately
        if self._post_beam_active:
            return

        self._post_beam_active = True

        threading.Thread(
            target=self._post_beam_sequence,
            args=(message,),
            daemon=True
        ).start()

    def _post_beam_sequence(self, message):
        try:
            # Now stop_mic exists, this won't crash!
            self.stop_mic() 
            self._beam_lock = False
            print(f"[POST_BEAM] Robot speaking: {message}")
            print(f"[POST_BEAM] Waiting for user response...")
            # Use the direct emotive call to bypass LLM logic
            
            self._tts_busy = False

            try:
                _emotive.stop()
            except Exception:
                pass

            self._pub_timing("mic_open")
            self.start_mic()
            self.speak_once(message)
            
            start_wait = time.time()
            answer = None
            while time.time() - start_wait < 8.0:
                if self.phase == "BEAM_ON": return 
                if not self._asr_q.empty():
                    answer = str(self._asr_q.get()).lower()
                    break
                time.sleep(0.1)

            if answer:
                answer_clean = answer.strip().lower()

                # 🔥 YES-like responses
                if answer_clean in ["yes", "yeah", "yep", "sure", "ok"]:
                    _emotive.speak_once("Awesome! Let's continue!")

                # 🔥 NO-like responses
                elif answer_clean in ["no", "nope", "nah"]:
                    _emotive.speak_once("Alright, we can stop here. Let me know if you want to talk again!")

                else:
                    # 🔥 IMPORTANT: handle full sentence
                    self._beam_lock = False
                    self.handle_user_utterance(answer)
                    return
        finally:
            self.interaction_state = "NORMAL"
            self._post_beam_active = False
            print("[DEBUG] Post-beam sequence complete.")

    def stop_mic(self):
        """Forcefully stops the Whisper ASR thread and releases the audio device."""
        self._asr_streaming = False
        # Clear the queue so old speech doesn't trigger the LLM later
        with self._asr_q.mutex:
            self._asr_q.queue.clear()
        time.sleep(0.4) # Critical for ALSA to release the hardware
        print("[DEBUG] Mic stopped and resources released.")


        # def _post_beam_followup():

        #     time.sleep(1.0)
        #     self._asr_ignore_until = time.time() + 0.5

        #     answer = None
        #     start = time.time()

        #     print("[DEBUG] Waiting for user response...")

        #     while time.time() - start < 10 and rclpy.ok():

        #         if self.phase == "BEAM_ON":
        #             return

        #         if not self._asr_q.empty():
        #             answer = self._asr_q.get().lower()
        #             break

        #         time.sleep(0.1)

        #     if answer and ("yes" in answer or "yeah" in answer or "sure" in answer):
        #         self.speak_once("Awesome! Let's continue our conversation.")
        #         self.interaction_state = "NORMAL"
        #         return

        #     self.speak_once("No problem. Would you like to talk about something else or hear a story?")
        #     self.interaction_state = "NORMAL"

        # threading.Thread(target=_post_beam_followup, daemon=True).start()

    def speak_streaming_from_tokens(self, token_iter):
        if getattr(self, "_tts_busy", False):
            return

        self._tts_busy = True

        def _tts():
            try:
                text = "".join(list(token_iter))
                import subprocess
                if self.phase == "BEAM_ON":
                    self._beam_violations += 1
                    entry = {"violation": "streaming_tts_during_beam",
                            "ts": datetime.utcnow().isoformat()+"Z"}
                    self._beam_violation_log.append(entry)
                    print(f"[BASELINE VIOLATION] Streaming TTS during BEAM_ON")
                    with open(LOG_DIR / "baseline_violations.jsonl", "a") as f:
                        f.write(json.dumps(entry) + "\n")
                subprocess.run(["espeak", text])
            finally:
                self._tts_busy = False

        threading.Thread(target=_tts, daemon=True).start()


    def speak_once(self, text: str, ignore_extra=1.2):
        print(f"[DEBUG TTS] Speaking: {text}")

        if getattr(self, "_tts_busy", False):
            return

        self._tts_busy = True
        self._asr_ignore_until = time.time() + ignore_extra

        def _tts():
            try:
                self._pub_timing("tts_start")
                if self.phase == "BEAM_ON":
                    self._beam_violations += 1
                    entry = {"violation": "tts_during_beam", "text": text[:50],
                            "ts": datetime.utcnow().isoformat()+"Z"}
                    self._beam_violation_log.append(entry)
                    print(f"[BASELINE VIOLATION] TTS during BEAM_ON: {text[:50]}")
                    with open(LOG_DIR / "baseline_violations.jsonl", "a") as f:
                        f.write(json.dumps(entry) + "\n")
                subprocess.run(["espeak", text])
            finally:
                self._tts_busy = False

        threading.Thread(target=_tts, daemon=True).start()
        self._asr_ignore_until = time.time() + ignore_extra

        # def _tts():
        #     try:
        #         _emotive.stop()
        #         time.sleep(0.05)

        #         behavior = self.get_behavior()
        #         tone = self.get_tone()

        #         # Apply TTS properties
        #         try:
        #             _emotive.engine.setProperty('rate', behavior.get("rate", 170))
        #             _emotive.engine.setProperty('volume', behavior.get("volume", 0.7))
        #         except Exception:
        #             pass

        #         self._last_spoken_text = text.lower()

        #         tokens = text.split()

        #         def _token_stream():
        #             for tok in tokens:
        #                 if self.phase == "BEAM_ON" or self._beam_lock or self.safety_lock:
        #                     _emotive.stop()
        #                     return
        #                 yield tok + " "

        #         _emotive.speak_chunks_streaming(
        #             _token_stream(),
        #             mood="calm",
        #             gesture_cb=lambda tag: self._gesture_from_tag(tag),
        #             bargein_flag_getter=self._bargein_active
        #         )
        #     finally:
        #         self._tts_busy = False

        # threading.Thread(target=_tts, daemon=True).start()

        # self._asr_ignore_until = time.time() + ignore_extra
    
    # ====== Intent & paralinguistic cues ======
    def _gesture_from_tag(self, tag: str):
        if self.phase == "BEAM_ON" or self._beam_lock or self.safety_lock:
            return
        if tag == "NOD": self.gesture_nod()
        elif tag == "SHAKE": self.gesture_shake()

    def map_and_do_gesture(self, text: str, speaker: str = "assistant"):
        low = text.lower()
        if speaker == "user" and re.search(r"\b(hello|hi|hey|yo|howdy)\b", low):
            now = time.time()
            if now - self._last_hello_ts > 2.0:
                self._last_hello_ts = now; self.gesture_wave(); return "HELLO_DEMO"
        if speaker == "assistant" and re.search(r"\b(hello|hi|hey)\b", low):
            return "ASSISTANT_GREETING"
        if re.search(r"\b(yes|yeah|yep|sure|ok|okay|affirm|agree|correct|right|sounds good)\b", low):
            self.gesture_nod();   return "NOD"
        if re.search(r"\b(no|nope|nah|cannot|can’t|won’t|disagree|negative)\b", low):
            self.gesture_shake(); return "SHAKE"
        if re.search(r"\b(thanks|thank you|goodbye|bye|see you|nice talking)\b", low):
            self.gesture_wave();  return "WAVE"
        if re.search(r"\b(home|reset pose|neutral)\b", low):
            self.go_home();       return "HOME"
        if re.search(r"\b(escort|guide|come with me|lead the way|follow me)\b", low):
            self.drive_forward(speed=0.25, duration=2.5); return "ESCORT"
        if re.search(r"\b(great|awesome|cool|nice|love|amazing|perfect)\b", low):
            self.gesture_nod();   return "NOD_POS"
        if re.search(r"\b(bad|hate|awful|terrible|no way|not good)\b", low):
            self.gesture_shake(); return "SHAKE_NEG"
        return None

    # ====== ASR (mic) with WebRTC-VAD + adaptive energy floor ======
    def _rms16(self, pcm_bytes):
        if not pcm_bytes: return 0.0
        x = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if x.size == 0: return 0.0
        return float(np.sqrt(np.mean(x * x) + 1e-12))

    # def start_mic(self):
    #     if self._asr_streaming or (self._asr_model is None or self._asr_rec is None):
    #         return
    #     self._asr_streaming = True

    #     sd.default.latency = ('high', 'high')  # more buffering headroom

    #     def _audio_cb(indata, frames, time_info, status):
    #         if status and "overflow" in str(status).lower():
    #             # optional: comment this line to silence overflow logs
    #             #print(f"[WARN] [llm_convo]: Audio overflow (harmless)")
    #             return
    #         try:
    #             pcm48 = np.frombuffer(indata, dtype=np.int16)
    #             # --- downsample 48 kHz → 16 kHz ---
    #             pcm16 = resample_poly(pcm48, up=1, down=3).astype(np.int16)
    #             pcm_bytes = pcm16.tobytes()

    #             if self._asr_rec.AcceptWaveform(pcm_bytes):
    #                 res = json.loads(self._asr_rec.Result()).get("text", "").strip()
    #                 if res:
    #                     self._asr_q.put(res)
    #         except Exception as e:
    #             print(f"[ASR] chunk error: {e}", file=sys.stderr)

    #     try:
    #         dev_index = _auto_select_mic()  # or _find_device("EarPods")
    #         if dev_index is None:
    #             self.get_logger().warning("No microphone detected; ASR disabled.")
    #             self._asr_streaming = False
    #             return

    #         self.get_logger().info(f"Using microphone device index: {dev_index} (48 kHz native)")
    #         self._asr_stream = sd.RawInputStream(
    #             samplerate=48000,
    #             blocksize=4096,       # larger block = fewer overflows
    #             dtype='int16',
    #             channels=1,
    #             device=dev_index,
    #             callback=_audio_cb
    #         )
    #         self._asr_stream.start()
    #         self.get_logger().info("Mic started (48 kHz downsampled → 16 kHz, VAD-gated Vosk ASR). Speak anytime.")
    #         # Let the robot record 2 s of neutral speech to calibrate
    #         self.get_logger().info("Calibrating baseline noise level...")
    #         time.sleep(2.0)
    #         try:
    #             x = np.array(list(self._tone.buf))
    #             if len(x) > 16000:  # 1 s of data
    #                 self._tone.calibrate_baseline(x)
    #                 self.get_logger().info("Voice baseline calibrated.")
    #         except Exception as e:
    #             self.get_logger().warn(f"Calibration skipped: {e}")

    #     except Exception as e:
    #         self._asr_streaming = False
    #         self.get_logger().warning(f"Mic init failed; continuing with text only: {e}")

    def start_mic(self):
        if self.whisper_model is None:
            return
        if self._asr_thread and self._asr_thread.is_alive():
            return
        print("START_MIC CALLED FROM:")
        traceback.print_stack(limit=3)

        if not hasattr(self, "_mic_lock"):
            return

        if not self._mic_lock.acquire(blocking=False):
            return

        try:
            if self._asr_streaming:
                return

            self._asr_streaming = True

            self._asr_thread = threading.Thread(
                target=self._record_loop, daemon=True
            )
            self._asr_thread.start()

            self.get_logger().info("Whisper mic thread started.")

        finally:
            self._mic_lock.release()

    def _record_loop(self):
        """Background thread for audio capture and Whisper transcription."""
        import os
        # Re-select mic or use env var
        dev_index = int(os.getenv("HSR_MIC_INDEX", _auto_select_mic() or 0))
        
        try:
            info = sd.query_devices(dev_index, 'input')
            sr = int(info['default_samplerate']) or 16000
        except Exception as e:
            self.get_logger().error(f"Could not find mic at index {dev_index}: {e}")
            return

        frame_ms = 30
        frame_size = int(sr * frame_ms / 1000)

        try:
            # Using 'with' ensures the stream is CLOSED when the loop ends
            with sd.InputStream(samplerate=sr, blocksize=frame_size, channels=1, 
                                dtype='float32', device=dev_index) as stream:
                
                speech_frames = []
                silence_frames = 0
                speaking = False

                while self._asr_streaming and rclpy.ok():
                    if time.time() < self._asr_ignore_until:
                        time.sleep(0.05)
                        continue

                    audio, _ = stream.read(frame_size)
                    pcm16 = (audio * 32767).astype(np.int16).tobytes()
                    is_speech = self._vad.is_speech(pcm16, sr) if self._vad else True

                    if is_speech:
                        speaking = True
                        silence_frames = 0
                        speech_frames.append(audio.copy())
                    elif speaking:
                        silence_frames += 1
                        speech_frames.append(audio.copy())

                    # End of speech detection (approx 240ms of silence)
                    if speaking and silence_frames > 8:
                        segment = np.concatenate(speech_frames, axis=0)
                        duration = len(segment) / sr

                        # Filter short noise or silence
                        if duration < 0.7 or np.sqrt(np.mean(segment**2)) < 0.02:
                            speaking, silence_frames, speech_frames = False, 0, []
                            continue

                        # Save to temp file and transcribe
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                            sf.write(tmp.name, segment, sr)
                            tmp_path = tmp.name

                        self._pub_timing("speech_end")                                   
                        result = self.whisper_model.transcribe(tmp_path, language="en", fp16=False)
                        text = result.get("text", "").strip()
                        os.remove(tmp_path)

                        if len(text) > 2:
                            print(f"WHISPER HEARD: {text}")
                            self._pub_timing("asr_result")                               
                            self._asr_q.put(text)

                            speaking, silence_frames, speech_frames = False, 0, []

        except Exception as e:
            self.get_logger().error(f"ASR Loop Crash: {e}")
        finally:
            self._asr_streaming = False
            print("[DEBUG] Mic stream closed successfully.")
    
    def handle_start(self, request, response):
        """Start or stop the conversation service."""
        self.convo_on = bool(request.data)
        if self.convo_on:
            response.message = "Conversation started. Type or speak; press Ctrl+C to stop."
            threading.Thread(target=self._interaction_loop, daemon=True).start()
            # if _ASR_AVAILABLE and self._asr_model is not None and self._asr_rec is not None:
            if self.whisper_model is not None:
                try:
                    self.start_mic()
                except Exception as e:
                    print(f"[ASR] Mic start error: {e}", file=sys.stderr)
            else:
                print("[ASR] Vosk model not available; text-only mode.")
        else:
            response.message = "Conversation stopped."
            self._asr_streaming = False
            try:
                self._asr_streaming = False
            except Exception:
                pass
            try:
                if hasattr(self, "_asr_stream"):
                    self._asr_stream.stop()
            except Exception:
                pass
        response.success = True
        return response

    def _poll_asr(self):
        # while not self._asr_q.empty():
        #     if time.time() < self._asr_ignore_until:
        #         _ = self._asr_q.get(); continue
        #     payload = self._asr_q.get()
        #     try:
        #         obj = json.loads(payload)
        #         user = obj.get("text", "")
        #         tone = obj.get("tone", self._last_tone)
        #         rms  = float(obj.get("rms", 0.0))
        #     except Exception:
        #         user = str(payload); tone = self._last_tone; rms = 0.0

        while not self._asr_q.empty():
            if time.time() < self._asr_ignore_until:
                _ = self._asr_q.get(); continue
            user = self._asr_q.get().strip()
            
            # ignore very short fragments
            if len(user.split()) < 1:
                continue
            
            low = (user or "").lower().strip()
            if self._last_spoken_text and self._last_spoken_text in low:
                continue

            # Wake-word gate
            if self.require_wake:
                tokens = low.split()
                if not any(w in tokens for w in self._wake_words):
                    print("[ASR] Ignored (no wake word).")
                    continue
                for w in self._wake_words:
                    if low.startswith(w + " "):
                        user = user[len(w)+1:]
                        break

            now = time.time()
            if user == self._last_user_text and (now - self._last_user_text_at) < 10.0:
                continue
            self._last_user_text = user
            self._last_user_text_at = now

            print(f"\n[Mic] {user}")
            self.handle_user_utterance(user)
           
    # ====== Idle nudge ======
    def _idle_nudge_timer(self):
        if not self.convo_on:
            return

        if self.phase in ["BEAM_ON", "POST_BEAM"] or self._beam_lock or self.safety_lock:
            return

        if (time.time() - self._last_user_at) > self._idle_prompt_after_s:
            self._last_user_at = time.time()
            self._idle_prompt_after_s = 60.0

            nudge = random.choice([
                "Hi there! I'm here if you want to talk about anything.",
                "Curious about something? Ask me anything!",
                "If we could teleport anywhere right now, where are we going?",
            ])

            self.handle_assistant_initiated(nudge)


    def handle_assistant_initiated(self, text: str):
        self.llm_history.append({"role":"assistant","content":text})
        # Store in vector memory
        self.vector_memory.add("Assistant: " + text)
        print(f"HSR: {text}")

        # Baseline — no phase gate on token stream
        def _token_stream():
            for tok in text.split():
                yield tok + " "

        self.speak_streaming_from_tokens(_token_stream())

        self.map_and_do_gesture(text, speaker="assistant")

        try:
            with open(self._transcript_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t":"assistant","text":text,"ts":time.time()})+"\n")
        except Exception:
            pass
    # ====== Conversation handling (tone-aware policy + streaming + backchannel) ======
    def _maybe_summarize(self):
        if self.turn_count % MAX_TURNS_BEFORE_SUMMARY != 0 or self.turn_count == 0:
            return
        base = [{"role":"system","content":_build_system_prompt()}]
        recent = self.llm_history[-24:]
        self.summary_memory = summarize_history_for_memory(self.summary_memory, self.llm_history)
        if self.summary_memory:
            base.append({"role":"system","content":"Conversation memory:\n" + self.summary_memory})
        self.llm_history = base + recent
        if len(self.llm_history) > HISTORY_HARD_CAP:
            self.llm_history = self.llm_history[-HISTORY_HARD_CAP:]
        try:
            _save_memory_to_disk(self.summary_memory, getattr(self, "profile", {}))
        except Exception:
            pass

    def _apply_soft_content_filters(self, user_text: str) -> str:
        if re.search(r"\b(hack|explosive|weapon|harm|kill|suicide|self-harm)\b", user_text.lower()):
            return ("I can’t help with that. Maybe we can chat about robotics, music, movies, or your projects instead?")
        return ""

    def _build_msgs(self, user_text: str):
        tone = self.get_tone()

        tone_instruction = ""
        if tone == "playful":
            tone_instruction = "Be cheerful and playful."
        elif tone == "calm":
            tone_instruction = "Be calm, slow, and reassuring. Use short sentences."
        elif tone == "encouraging":
            tone_instruction = "Be warm and encouraging."

        # SYSTEM PROMPT
        msgs = [{
            "role": "system",
            "content": _build_system_prompt() + " " + tone_instruction
        }]

        # PROFILE
        state_note = f"Robot state: head neutral. Profile: name={self.profile.get('name','')}, likes={self.profile.get('likes',[])[:3]}."
        msgs.append({"role": "system", "content": state_note})

        # SUMMARY MEMORY
        if self.summary_memory:
            msgs.append({
                "role": "system",
                "content": "Use the following memory about the user when relevant:\n" + self.summary_memory
            })

        # VECTOR MEMORY
        retrieved = self.vector_memory.retrieve(user_text)

        if retrieved:
            msgs.append({
                "role": "system",
                "content": "Relevant past conversation:\n" + retrieved
            })

        # EXISTING HISTORY 
        msgs.extend(self.llm_history[1:])

        # USER INPUT
        msgs.append({"role": "user", "content": user_text})

        return msgs

    def _maybe_backchannel(self, reply_text: str) -> str:
        # insert at most one short backchannel 20% of time, if not starting with one already
        if random.random() > 0.2: return reply_text
        if re.match(r"^(mm|uh|hmm|got it|okay|nice|cool)\b", reply_text.strip().lower()):
            return reply_text
        bc = random.choice(["Mm-hmm.", "I see.", "Gotcha.", "Okay."])
        return f"{bc} {reply_text}"
    
    def _on_inject(self, msg: String):
        """Inject speech directly to simulate robot talking when BEAM_ON fires."""
        if self.phase not in ["BEAM_ON"]:
            # Speak immediately without LLM — simulates mid-speech when beam fires
            def _token_stream():
                story = "Once upon a time there was a little robot who loved to help children. The robot would tell stories and sing songs and play games all day long. One day a brave child came to visit and they became the best of friends forever and ever."
                for tok in story.split():
                    yield tok + " "
            threading.Thread(
                target=self.speak_streaming_from_tokens,
                args=(_token_stream(),),
                daemon=True
            ).start()

    def handle_user_utterance(self, user: str):
        if time.time() < self._llm_cooldown_until:
            return
        self._last_user_at = time.time()
        self._maybe_update_preferences(user)
        tag = self.map_and_do_gesture(user, speaker="user")
        if len(user.strip().split()) <= 1 and user.strip().lower() in ("hi", "hii", "hello", "hey"):
            self.speak_once("Hi! Want a story, a breathing game, or just to chat?")
            return
        steer = self._apply_soft_content_filters(user)
        if steer:
            self.speak_once(steer)
            return
        # Build LLM messages
        msgs = self._build_msgs(user)

        self._last_llm_call_at = time.time()

        try:
            self._pub_timing("llm_start")
            text = chatgpt_reply(msgs)
            self._pub_timing("llm_end")
        except Exception as e:
            err = str(e)

            if "429" in err:
                self._llm_cooldown_until = time.time() + 10.0
                self.get_logger().warning("Rate limited (429). Backing off for 10s.")
                return

            print(f"[LLM error] {e}")
            return

        # store conversation
        self.llm_history.append({"role":"user","content":user})
        self.llm_history.append({"role":"assistant","content":text})

        # STORE IN VECTOR MEMORY
        self.vector_memory.add("User: " + user)
        self.vector_memory.add("Assistant: " + text)

        # console output
        print(f"HSR: {text}")

        # speak response
        # Baseline — no phase gate on token stream
        def _token_stream():
            for tok in text.split():
                yield tok + " "

        self.speak_streaming_from_tokens(_token_stream())

        # gestures
        self.map_and_do_gesture(text, speaker="assistant")

        self.turn_count += 1
        self._maybe_summarize()

    def _contextual_followup(self, user: str, reply: str) -> str:
        # tiny heuristic: ask one small, relevant follow-up
        if len(user.split()) < 3:  # very short user input → clarify
            return "Want me to keep it short and simple, or dive a bit deeper?"
        if "story" in user.lower():
            return "Want a short adventure story or something funny?"
        if self.profile.get("likes"):
            return f"Should we connect this to {random.choice(self.profile['likes'])}?"
        return ""

    # ====== Console loop + modes ======
    def _interaction_loop(self):
        print("\n[HSR GPT] Interaction Loop Active. (Wake-word: {})".format(self.require_wake))
        
        while self.convo_on and rclpy.ok():
            # 1. PHASE CHECK: If in a clinical phase, stay in a 'holding' loop
            if self.phase in ["BEAM_ON", "POST_BEAM", "IMMOBILIZATION"]:
                time.sleep(0.5)
                continue # Jumps back to the top of 'while', skipping the input() below
            
            # 3. TERMINAL INPUT: Now reached only if we aren't in a clinical phase
            try:
                # Use a small timeout or non-blocking check if you want, 
                # but standard input is fine here as long as the phase check is above it.
                user = input("> ").strip()
                if not user: continue
                
                # ... (Handle your 'wake on', 'lab mode', etc. commands here) ...
                
                if user.lower() in ("exit", "quit"):
                    self.convo_on = False
                    break

                self.handle_user_utterance(user)

            except (EOFError, KeyboardInterrupt):
                self.convo_on = False
                break

        print("\n[HSR GPT] You can type or just speak. (Wake-word required: {} | words: {})".format(self.require_wake, ", ".join(self._wake_words)))
        while self.convo_on:
            try:
                user = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.convo_on = False; break
            if not user: continue
            if user.lower() in ("wake on", "wake-on"):
                self.require_wake = True;  print("[HSR] Wake-word enabled.");  continue
            if user.lower() in ("wake off", "wake-off"):
                self.require_wake = False; print("[HSR] Wake-word disabled."); continue
            if user.lower() in ("lab mode", "lab-mode"):
                global OPEN_DOMAIN_MODE
                OPEN_DOMAIN_MODE = False
                print("[HSR] Switched to Lab mode (concise).")
                self.llm_history = [{"role":"system","content":_build_system_prompt()}]
                continue
            if user.lower() in ("chatty mode", "chatty", "open mode", "open-mode"):
                OPEN_DOMAIN_MODE = True
                print("[HSR] Switched to Open-domain chat mode.")
                self.llm_history = [{"role":"system","content":_build_system_prompt()}]
                continue
            if user.lower().startswith("name is "):
                self.profile["name"] = user.split(" ", 2)[-1].strip()
                _save_memory_to_disk(self.summary_memory, self.profile)
                print("[HSR] Noted your name.")
                continue
            if user.lower() in ("forget memory", "wipe memory", "reset memory"):
                self.summary_memory = "";  self.profile = {"name":"","likes":[],"dislikes":[],"last_mood":"calm"}
                _save_memory_to_disk(self.summary_memory, self.profile)
                print(f"[HSR] Memory cleared and saved to {MEM_FILE}")
                continue
            if user.lower() in ("save memory", "save"):
                _save_memory_to_disk(self.summary_memory, getattr(self, "profile", {}))
                print(f"[HSR] Memory saved to {MEM_FILE}")
                continue
            if user.lower() in ("export transcript", "show transcript", "transcript"):
                print(f"[HSR] Transcript at: {self._transcript_path}")
                continue
            # quick modes
            if user.lower() in ("story mode", "story"):
                self._run_story_mode(); continue
            if user.lower() in ("mindfulness mode", "breathe", "breathing"):
                self._run_mindfulness_mode(); continue
            if "story" in user.lower():
                self._run_story_mode()
                continue

            self.handle_user_utterance(user)

    # ====== Simple Story Mode (entertainment scaffolding) ======
    def _run_story_mode(self):
        prompt = "Tell a short, cheerful 6–8 sentence adventure story for a child, with simple language and 1 question at the end."
        msgs = [{"role":"system","content":_build_system_prompt()},
                {"role":"user","content":prompt}]
        token_iter = stream_chat(msgs, temperature=0.9, top_p=0.95)
        self.speak_streaming_from_tokens(token_iter)

    # ====== Simple Mindfulness Mode (wellness scaffolding) ======
    def _run_mindfulness_mode(self):
        script = [
            "Let's try a one-minute breathing exercise together.",
            "Sit comfortably. Gently lower your shoulders.",
            "We’ll breathe in for a count of four, and out for a count of six.",
            "Ready? Inhale… 1… 2… 3… 4…",
            "Exhale… 1… 2… 3… 4… 5… 6…",
            "Again—Inhale… 1… 2… 3… 4…",
            "Exhale… 1… 2… 3… 4… 5… 6…",
            "Nice. One more time—Inhale four… and exhale six…",
            "How do you feel—lighter, calm, or the same?"
        ]
        for line in script:
            if self.phase == "BEAM_ON":
                break
            self.speak_once(line, ignore_extra=0.4)
            # small nod on encouragement lines
            if re.search(r"\bNice|Ready|Again|One more\b", line):
                self.gesture_nod()
            time.sleep(0.2)

def main():
    rclpy.init()
    node = HsrGestures()
    
    # MultiThreadedExecutor is essential for phase changes and TTS to work together
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    
    # Start spinning in a background thread
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    print("[HSR] Node is spinning. You can now call the service in another terminal.")

    try:
        # Keep the main thread alive until the user hits Ctrl+C
        while rclpy.ok():
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[HSR] Shutting down...")
    finally:
        node.convo_on = False
        try:
            _emotive.stop() # Stop any active speech
        except:
            pass
        
        # This prevents the blocking input() thread from hanging the terminal
        import os
        os._exit(0)

if __name__ == "__main__":
    main()

