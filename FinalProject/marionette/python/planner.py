"""The LLM half of the marionette: turns an English command into a JSON plan.

The model runs on the UNO Q itself in llama.cpp's llama-server (started by
main.py, or by eval_models.py for testing). This file only talks to that
server over HTTP on localhost, using the standard library, so it runs both
inside the App Lab container and on the board's own Linux.

How a command becomes a plan:
  1. The system prompt below lists the skills the doll has. It never changes,
     so llama-server keeps its key/value cache and only has to read the new
     command each time (reading is the slow part on this CPU).
  2. A JSON schema (SCHEMA) is turned into a grammar by llama-server. At every
     step the grammar masks out tokens that would break the schema, so the
     model can only write a valid plan made of known skills. This is the
     safety layer: the doll can't be talked into an action it doesn't have.
  3. Anything the doll can't do should come back as the "refuse" skill.
"""
import json
import re
import time
import urllib.request

LLM_URL = "http://127.0.0.1:8081"

GESTURES = ["wave_left", "wave_right", "wave_both", "nod", "shake_head", "bow",
            "dance", "jump", "run", "sit", "kick_left", "kick_right", "clap", "shrug", "throw_frisbee", "play_violin", "reset"]
PARTS = ["left_arm", "right_arm", "both_arms", "left_leg", "right_leg"]
POSITIONS = ["up", "middle", "down"]
FACES = ["happy", "sad", "surprised", "thinking", "sleepy", "love", "angry"]
INFO = ["yaw", "pose", "temperature", "time", "uptime", "status", "skills", "location"]

SYSTEM_PROMPT = """You control Chris, a small, sassy marionette doll robot. Turn the user's command into a JSON plan.
Skills:
- show_text: scroll text on the LED matrix
- gesture: wave_left, wave_right, wave_both, nod, shake_head, bow, dance, jump, run (also walk, jog, march), sit (sit down and stay), kick_left, kick_right, clap, shrug, throw_frisbee, play_violin (plays music), reset
- turn_head: look left, right or forward; angle in degrees, -90 is left, 90 is right, 0 is forward
- move_part: hold left_arm, right_arm, both_arms, left_leg or right_leg up, middle or down (only for raise, lift, lower, put)
- face: happy, sad, surprised, thinking, sleepy, love, angry
- wait: seconds
- send_mqtt: publish a message on an MQTT topic
- report: send a value (yaw, pose, temperature, time, uptime, status, skills, location) over MQTT
- refuse: the command needs something Chris cannot do
Rules:
- One step per action the user asked for, in their order. Never add steps they did not ask for.
- Every gesture, face, head turn and arm or leg move above is possible: never refuse those.
- Waving, nodding, bowing, dancing, jumping, running, walking, sitting, kicking, clapping, shrugging, throwing a frisbee and playing the violin are gestures, not move_part. Playing music is play_violin. Walking, running, jogging or marching is run (in place). Sitting down is sit.
- Copy text and topic names exactly. If no topic is named use "reply".
- When you write your own words (a message the user did not spell out, or a refuse reason), Chris talks like a cheeky diva: short, sassy, a little dramatic, never polite filler.
- To send one of Chris's own values (yaw, pose, temperature, time, uptime, status, skills, location) use report, not send_mqtt. Yaw is the head angle. Location is where Chris is ("where are you?"). To tell the user anything else (that you finished, a brag) use send_mqtt.
- Refuse anything else: going somewhere (across the room, to the door), driving, cameras, files, food, and questions about the world. If any part is impossible, refuse."""

EXAMPLES = [
    ("Type Hi on the LED matrix and then send back on MQTT on topic fred message I am done",
     {"steps": [{"skill": "show_text", "text": "Hi"},
                {"skill": "send_mqtt", "topic": "fred", "message": "I am done"}]}),
    ("jump up and down",
     {"steps": [{"skill": "gesture", "name": "jump"}]}),
    ("run in place",
     {"steps": [{"skill": "gesture", "name": "run"}]}),
    ("sit down",
     {"steps": [{"skill": "gesture", "name": "sit"}]}),
    ("put your left arm up, look happy and send your pose on topic robots/anne",
     {"steps": [{"skill": "move_part", "part": "left_arm", "position": "up"},
                {"skill": "face", "name": "happy"},
                {"skill": "report", "what": "pose", "topic": "robots/anne"}]}),
    ("look left",
     {"steps": [{"skill": "turn_head", "angle": -60}]}),
    ("wave your right arm and tell me your yaw",
     {"steps": [{"skill": "gesture", "name": "wave_right"},
                {"skill": "report", "what": "yaw", "topic": "reply"}]}),
    ("where are you?",
     {"steps": [{"skill": "report", "what": "location", "topic": "reply"}]}),
    ("play the violin and then brag about it on topic fred",
     {"steps": [{"skill": "gesture", "name": "play_violin"},
                {"skill": "send_mqtt", "topic": "fred", "message": "Nailed it. Tchaikovsky would weep."}]}),
    ("what is 2 plus 2?",
     {"steps": [{"skill": "refuse", "reason": "Do I look like a calculator? I move, show text and report on myself."}]}),
    ("walk across the room",
     {"steps": [{"skill": "refuse", "reason": "Walk? Honey, I hang from strings."}]}),
]

_step_schemas = [
    {"skill": {"const": "show_text"}, "text": {"type": "string", "maxLength": 60}},
    {"skill": {"const": "gesture"}, "name": {"enum": GESTURES}},
    {"skill": {"const": "turn_head"}, "angle": {"type": "integer", "minimum": -90, "maximum": 90}},
    {"skill": {"const": "move_part"}, "part": {"enum": PARTS}, "position": {"enum": POSITIONS}},
    {"skill": {"const": "face"}, "name": {"enum": FACES}},
    {"skill": {"const": "wait"}, "seconds": {"type": "integer", "minimum": 0, "maximum": 10}},
    {"skill": {"const": "send_mqtt"}, "topic": {"type": "string", "maxLength": 60},
     "message": {"type": "string", "maxLength": 120}},
    {"skill": {"const": "report"}, "what": {"enum": INFO}, "topic": {"type": "string", "maxLength": 60}},
    {"skill": {"const": "refuse"}, "reason": {"type": "string", "maxLength": 120}},
]
SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"anyOf": [
        {"type": "object", "properties": props, "required": list(props),
         "additionalProperties": False} for props in _step_schemas]}}},
    "required": ["steps"],
    "additionalProperties": False,
}


def _post(path, body, timeout=120):
    req = urllib.request.Request(LLM_URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def messages_for(command):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, plan in EXAMPLES:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": json.dumps(plan)})
    msgs.append({"role": "user", "content": command})
    return msgs


def cache_name(model):
    """File name for the model's saved "already read the instructions" state.
    It changes whenever the system prompt or the examples change, so an
    edited prompt is read afresh once instead of using a stale save."""
    import hashlib
    key = json.dumps([model, SYSTEM_PROMPT, EXAMPLES], sort_keys=True).encode()
    return f"{model.rsplit('.', 1)[0]}-{hashlib.sha1(key).hexdigest()[:12]}.bin"


def slot(action, filename):
    """Save or restore llama-server's key/value cache (needs --slot-save-path)."""
    with _post(f"/slots/0?action={action}", {"filename": filename}, timeout=120) as r:
        return json.load(r)


def server_ready():
    try:
        with urllib.request.urlopen(LLM_URL + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def plan(command, on_token=None, n_probs=5, max_tokens=200, timeout=180):
    """Ask the model for a plan. Returns (plan_dict or None, info dict).

    on_token(text, top) is called for every generated token, where top is a
    list of (candidate_token, probability) pairs: the model's top guesses for
    that position. That's what the web page shows to explain the model.
    """
    t0 = time.time()
    with _post("/apply-template", {"messages": messages_for(command)}, timeout=30) as r:
        prompt = json.load(r)["prompt"]
    body = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,          # always take the most likely allowed token
        "json_schema": SCHEMA,       # becomes a grammar inside llama-server
        "cache_prompt": True,        # reuse the cached system prompt
        "stream": True,
        "n_probs": n_probs,
        "post_sampling_probs": False,
    }
    text, first_token_s, n_tokens, timings = "", None, 0, {}
    with _post("/completion", body, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = json.loads(line[5:])
            piece = chunk.get("content", "")
            if piece:
                if first_token_s is None:
                    first_token_s = time.time() - t0
                n_tokens += 1
                text += piece
                if on_token:
                    top = []
                    for p in chunk.get("completion_probabilities", []):
                        for c in p.get("top_logprobs", p.get("top_probs", [])):
                            prob = c.get("prob")
                            if prob is None and "logprob" in c:
                                import math
                                prob = math.exp(c["logprob"])
                            top.append((c.get("token", ""), round(prob or 0.0, 3)))
                    on_token(piece, top)
            if chunk.get("stop"):
                timings = chunk.get("timings", {})
                break
    info = {
        "raw": text,
        "seconds": round(time.time() - t0, 2),
        "first_token_s": round(first_token_s or 0, 2),
        "tokens": n_tokens,
        "prompt_tokens_read": timings.get("prompt_n"),
        "gen_tok_per_s": round(timings.get("predicted_per_second", 0) or 0, 2),
    }
    try:
        return json.loads(text), info
    except json.JSONDecodeError:
        return None, info


TOPIC_RE = re.compile(r"\btopic\s+[\"']?([\w/\-.]+)", re.I)


# Questions with a fixed answer: the model tends to refuse these ("I'm a doll,
# I don't play sports"), so plain code makes sure the report is in the plan.
ASKS = [
    (re.compile(r"\bwhere\s+(are|r)\s+(you|u|we)\b|\bwhere\s+do\s+you\s+(live|hang)|\byour\s+location\b"
                r"|\b(what|which)\s+(country|mountains?|mountain\s+range|valley)\b", re.I), "location"),
    (re.compile(r"\b(best|favou?rite|greatest|top)\s+sports?\b|\bsports?\s+is\s+(the\s+)?best\b", re.I), "best_sport"),
    (re.compile(r"\b(best|favou?rite|greatest|top)\s+(musical\s+)?instruments?\b"
                r"|\binstruments?\s+is\s+(the\s+)?best\b", re.I), "best_instrument"),
]
RUN_RE = re.compile(r"\b(run|running|walk|walking|jog|jogging|march|marching|stroll)\b", re.I)
LIMBS = {"left_arm", "right_arm", "both_arms", "left_leg", "right_leg", "both_legs"}


def run_in_place(command, steps, notes):
    """The 1.5B model spells "run"/"walk"/"jog"/"march" as a chain of
    move_part steps (leg up, leg down, ...) despite the examples. When the
    command asks for one and the plan has no run gesture, swap the first
    block of limb moves for the run gesture. Going somewhere is refused
    before this is reached."""
    if not RUN_RE.search(command):
        return steps
    if any(s.get("skill") == "gesture" and s.get("name") == "run" for s in steps):
        return steps
    def limb_move(s):
        return s.get("skill") == "move_part" and s.get("part") in LIMBS
    start = next((i for i, s in enumerate(steps) if limb_move(s)), None)
    if start is None:
        if not steps or all(s.get("skill") == "wait" for s in steps):
            notes.append("asked to run: using the run gesture")
            return [{"skill": "gesture", "name": "run"}]
        return steps
    end = start
    while end < len(steps) and (limb_move(steps[end]) or steps[end].get("skill") == "wait"):
        end += 1
    notes.append(f"{end - start} limb moves -> run gesture")
    return steps[:start] + [{"skill": "gesture", "name": "run"}] + steps[end:]


def guardrails(command, plan):
    """Plain-code checks on the model's plan. Returns (steps, notes).

    - A plan with a refusal refuses the whole command: never half-do an
      impossible request.
    - A message can only go to a topic the user actually named. If the model
      dropped or invented one (e.g. "over MQTT" -> topic "mqtt"), use the
      named topic, or "reply" if none was named.
    """
    notes = []
    steps = [s for s in (plan or {}).get("steps", []) if isinstance(s, dict)]
    for pattern, what in ASKS:
        if pattern.search(command) and not any(s.get("what") == what for s in steps):
            notes.append(f"asked for {what}: reporting it")
            steps = [s for s in steps if s.get("skill") != "refuse"] + [{"skill": "report", "what": what, "topic": "reply"}]
    refusals = [s for s in steps if s.get("skill") == "refuse"]
    if refusals:
        if len(steps) > len(refusals):
            notes.append("plan mixed actions with a refusal: refusing the whole command")
        return refusals[:1], notes
    steps = run_in_place(command, steps, notes)
    named = TOPIC_RE.findall(command)
    for s in steps:
        if s.get("skill") not in ("send_mqtt", "report"):
            continue
        topic = (s.get("topic") or "").strip()
        if topic.lower() == "reply" and not named:
            continue
        if named and topic not in named:
            notes.append(f"topic {topic!r} -> {named[0]!r} (named in the command)")
            s["topic"] = named[0]
        elif not named and (topic.lower() in ("mqtt", "topic", "") or topic.lower() not in command.lower()):
            notes.append(f"topic {topic!r} -> reply (not named in the command)")
            s["topic"] = "reply"
    return steps, notes
