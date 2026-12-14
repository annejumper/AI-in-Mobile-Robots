# Chris the Marionette

A small language model running **on the Arduino UNO Q itself** is the brain of a marionette doll.
You can talk to Chris in plain English over MQTT, puppeteer him with your bare hands in front of a webcam (no physical strings), or flash him a hand sign to send a command.
He has opinions: whatever he says in his own words comes out sassy.

Chris exists twice: as a virtual puppet drawn in the browser, and as a real suspended marionette. The real one has 5 servos (head, arms, legs), an MPU-6050 gyro in his head, and an OLED chest screen. Every pose goes to both (see [The real marionette](#the-real-marionette)).

```
 you / professor                     UNO Q (offline LLM)                          laptop browser
 ─────────────────                   ──────────────────────────────────           ─────────────────────────────
 MQTT ME193/q/anne/cmd  ─────────►   queue → Qwen2.5 (llama.cpp, 4 cores)         webcam → MediaPipe hand
 "Type Hi on the LED matrix and      → JSON plan, forced by a grammar             → 21 landmarks → finger curls
  then send back on MQTT on topic    → guardrails → skills:                       → marionette strings
  fred message I am done"              show_text  ─► LED matrix (Bridge → MCU)
                                       gesture / turn_head / move_part / face ──► ME193/q/anne/puppet ──► puppet moves
 fred: "I am done"      ◄─────────     send_mqtt / report ─► any topic            ME193/q/anne/llm ──► token-by-token
 ME193/q/anne/status    ◄─────────     heartbeat every 10 s + "/status"                               view of the model
```

## What it can do

| Skill | Example command |
|---|---|
| `show_text` | "Type Hi on the LED matrix" |
| `gesture` | "wave", "nod", "bow", "do a little dance", "kick your left leg", "clap", "shrug", "throw a frisbee", "play the violin" |
| `turn_head` | "look to the left" |
| `move_part` | "raise both arms" |
| `face` (LED matrix) | "look sad" |
| `wait` | "wait 2 seconds" |
| `send_mqtt` | "…then send back on MQTT on topic fred message I am done" |
| `report` | "tell me your yaw" → "yaw 0 deg. I look where I please." ; "send your pose on topic X"; "what's your processor temperature?"; "where are you?" → "I'm in Austria, in the Wilder Kaiser mountains (the Kaisertal valley in Tyrol)"; "what's the best sport?" → "Frisbee. Obviously." (and the violin is the best instrument). The model tends to refuse these last questions, so a guardrail (`ASKS` in `planner.py`) adds the report. |
| `refuse` | "walk across the room" → "Nope. Walk? Honey, I hang from strings." (and a shrug) |

These commands are handled without the LLM, so they're instant:
- `/status` on `ME193/q/anne/cmd`, or any non-JSON message on `ME193/q/anne/status`, returns a JSON status: running, state (`thinking` / `doing step 2/3: gesture …` / `idle`), last command, plan and result, model, queue length, pose, CPU temperature.
- `/stop` abandons the current plan and clears the queue.
- `/model small` or `/model big` switches models.

**Props.** `throw_frisbee` and `play_violin` tell the page to put a prop in Chris's hand (`{"t":"prop","prop":"violin","action":"hold"}` on `ME193/q/anne/puppet`). When the frisbee is let go, it sails off across the valley with a whoosh from the laptop, and the chest screen shows a frisbee during the throw. While the violin plays, the laptop plays about 25 s of a recording from `marionette/web/music/` (gitignored, so they stay off GitHub): *Swan Lake*, the Ländler, or a Tchaikovsky piece. A word in the command picks the piece ("play Swan Lake on your violin"); otherwise it's the Tchaikovsky. If a file is missing, the page synthesizes an original ländler through Web Audio instead. Chris's chest screen and the LED matrix show a violin while he plays.

**Sass.** The prompt says Chris "talks like a cheeky diva" whenever he writes his own words: messages you didn't spell out ("brag about it on topic fred") and refusal reasons. Text you dictate is still copied exactly, so "message I am done" sends "I am done". Reports get a canned quip from code after the value ("CPU 62.4 C. Still cooler than you."), so the number always comes first.

## Hand signs

The web page uses MediaPipe's gesture recognizer, which gives the same 21 hand landmarks the puppeteering uses plus a recognized sign. Hold a sign still for about 1.2 s; a ring fills next to your hand, and then the page sends the command on `ME193/q/anne/cmd` exactly as if you'd typed it, so it goes through the LLM like any other command:

| Sign | Command sent |
|---|---|
| 👍 | "wave both arms and look happy" |
| 👎 | "shake your head no and look sad" |
| ✌️ | "do a little dance" |
| ☝️ | "throw the frisbee and then brag about it on topic ME193/q/anne/news" |
| 🤟 | "play the violin and then brag about it on topic ME193/q/anne/news" |
| ✊ | `/stop` (skips the LLM, so it's instant) |

✋ (open palm) is the normal puppeteering pose, so it's never a command. After a sign fires, you have to change or drop it before it can fire again, and there's a 2.5 s cooldown.

## How a command is handled

1. **MQTT in.** The command lands in a queue that holds at most 5 commands, so a flood of messages can't crash the board.
2. **LLM plan.** `planner.py` sends the fixed instructions, eight examples and the command to `llama-server`, which runs on the board's CPU. The instructions are identical every time, so llama.cpp keeps them in its key/value cache and only reads the new command. With the 1.5B model, reading the instructions once takes about 3 min at boot. After that, a command takes about 13 s.
3. **Grammar.** A JSON schema becomes a grammar. At every token, llama.cpp masks out any token that would break the schema, so the model can only write a list of known skills with valid arguments. For example, head angles can only be integers from −90 to 90, and gesture names only come from the list.
4. **Guardrails** (plain code, `main.py`):
   - If the plan contains a refusal, the whole command is refused. Chris never does half of an impossible request.
   - If the command names a topic ("on topic fred") but the model wrote `reply`, the code fixes the topic.
   - Joint angles are clamped.
5. **Skills run** one by one, and `/status` shows which step is running. Text goes to the real LED matrix over the Bridge, and the code waits until the scroll finishes before the next step. Poses go to the virtual puppet over MQTT. Replies go to whatever topic the plan names.

## How the LLM works (the show-and-tell version)

The web page's **Inside the LLM, live** panel shows this happening as Chris plans each command:

1. **Tokenize.** The instructions and your command are cut into tokens (word pieces) from a vocabulary of 151,936.
2. **Embed.** Each token becomes a vector of 896 numbers (0.5B model) or 1,536 (1.5B model).
3. **Attention.** 24 transformer layers (28 in the 1.5B model) each let every token "look back" at all earlier tokens through several attention heads. Each head learns to pick out different relationships, for example linking "it" to "the LED matrix", or "fred" to "topic".
4. **Predict.** The last layer gives a score to every token in the vocabulary, and softmax turns the scores into probabilities. The page shows the top 5 for every token the model writes.
5. **Constrain and pick.** The grammar removes tokens that aren't allowed. We take the most likely remaining token (temperature 0), append it, and repeat. A wavy underline on the page marks a token where the grammar overruled the model's favorite.

The model was never trained on Chris. It only knows the skills from the instructions and eight examples it reads every time. That's why the grammar and guardrails matter: they turn a probabilistic text generator into something you can trust to drive motors.

## Model comparison

Both models were run on the UNO Q (4× Cortex-A53, 3.6 GB RAM, llama.cpp b13072, CPU only, 4-bit Q4_K_M), with the same prompt, grammar and guardrails, on 24 test commands, 27 from prompt v4 on (`python/eval_models.py`):

Speed on the board (`llama-bench`, 4 threads):

| Model | Size on disk | Reading the prompt | Generating |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 463 MB | 16.2 tokens/s | 10.7 tokens/s |
| Llama-3.2-1B-Instruct | 808 MB | not measured | not measured |
| Qwen2.5-1.5B-Instruct | 1.04 GB | 5.4 tokens/s | 3.5 tokens/s |

Accuracy on 24 test commands (18 the doll can do, 6 it should refuse); v4 and v5 add 3 frisbee and violin commands, for 27. A plan passes only if its steps exactly match the expected ones, in order:

| Prompt | Model | Correct | In-domain | Refusals | Avg time per command | Warm-up |
|---|---|---|---|---|---|---|
| v1 | Qwen2.5-0.5B | 5/24 (21%) | 3/18 | 2/6 | 7.6 s | 31 s |
| v1 | Qwen2.5-1.5B | 16/24 (67%) | 11/18 | 5/6 | 14.5 s | 93 s |
| v2 | Qwen2.5-0.5B | 7/24 (29%) | 4/18 | 3/6 | 8.2 s | 42 s |
| v2 | Llama-3.2-1B | 16/24 (67%) | 12/18 | 4/6 | 12.9 s | 94 s |
| v2 | Qwen2.5-1.5B | 20/24 (83%) | 14/18 | 6/6 | 11.8 s | 124 s |
| v3 | Qwen2.5-1.5B | 22/24 (92%) | 16/18 | 6/6 | 11.5 s (7–21 s) | 142 s |
| v4 | Qwen2.5-1.5B | 24/27 (89%) | 18/21 | 6/6 | 12.9 s (7–27 s) | 171 s |
| **v5** | **Qwen2.5-1.5B** | **25/27 (93%)** | **19/21** | **6/6** | **12.9 s** (7–27 s) | 178 s |

**Why Qwen2.5-1.5B.**
- **It's the most accurate.** It's the only model that refused every out-of-domain request ("delete all your files", "drive forward 2 meters", "what is the capital of France?"). The rubric rewards that most: "it knows its limitations and does not return garbage".
- **The 0.5B model is about 1.5× faster but unusable.** It copies its examples instead of following the command. It appended a "report yaw" step to almost everything, refused to bow or dance because one example was a refusal, and answered "the capital of France is Paris" over MQTT.
- **Llama-3.2-1B is no faster here.** It has fewer layers (16) but a bigger embedding (2,048) and a larger vocabulary, and it was less accurate.
- **The cost is time:** about 13 s per command and about 3 min of warm-up at boot. While it thinks, the LED matrix shows "thinking" eyes, and `/status` says `thinking`.

**What changed between prompts** (all in `python/planner.py`):
- **v2:** rules "never add steps they did not ask for" and "gestures are always possible", plus varied examples. Two of the v1 examples had taught the model to tack on a report step and to refuse gestures.
- **v3:** narrower descriptions for two skills (`move_part` only for raise, lift, lower or put; `turn_head` for "look …"), plus two examples ("look left", "wave your right arm and tell me your yaw").
- **v4:** two new gestures (`throw_frisbee`, `play_violin`), a "sassy diva" voice for Chris's own words, a violin example, and sassier refusal examples. It got worse on two commands: "play us some music on your violin" became a chatty message, and "tell me you finished" became a pose report.
- **v5:** two one-line fixes: "Playing music is play_violin", and "to tell the user anything else (that you finished, a brag) use send_mqtt". The violin was fixed; "tell me you finished" now sends a status report instead.
- **Guardrails, in every row above:**
  - A plan containing a refusal refuses the whole command.
  - A message can only go to a topic the user named. This fixed "tell me over MQTT" → topic `mqtt`.

**Caveat.** I wrote the test set myself, and two v3 examples are close to test phrasings ("look left" vs "look to the right"; "wave your right arm" vs "wave with your left hand"). The v5 violin example ("play the violin and then brag about it on topic fred") is also close to a test command. So 93% is optimistic for brand-new phrasings. The raw plans are in `marionette/eval/`.

## Running it

**On the UNO Q** (the `marionette` folder is an App Lab app):
```sh
python ~/AI_in_mobile_robotics/tools/deploy.py FinalProject/marionette/python/main.py
```
Chris is the board's default app, so he starts by himself when the board powers up. He's ready about 1.5 min after power-up, or about 15 s after an app restart: the first start after a prompt change reads the system prompt (about 3.5 min) and saves the model's state to `llm_cache/` on the board; later starts load that file instead.

For a Python-only change there's no need for a full deploy, which re-uploads the sketch and can freeze the MPU-6050's I2C bus. Instead: `adb push` the file into `/home/arduino/ArduinoApps/marionette/python/` and run `docker restart marionette-main-1` on the board.
The model files and llama.cpp aren't in git, because they're too big. They live on the board in `/home/arduino/ArduinoApps/marionette/{models,bin}`. To set up a new board:
- llama.cpp: download `llama-b13072-bin-ubuntu-arm64.tar.gz` from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and extract it into `bin/`.
- Models: get `qwen2.5-0.5b-instruct-q4_k_m.gguf` and `qwen2.5-1.5b-instruct-q4_k_m.gguf` from Hugging Face (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, `Qwen/Qwen2.5-1.5B-Instruct-GGUF`) and put them in `models/`.

**Network.** On school Wi-Fi the board reaches `test.mosquitto.org` directly. With no Wi-Fi, run `tools/usb_mqtt.sh` on the laptop. It relays the board's MQTT connection over USB (adb reverse), and the app falls back to it automatically.

**The puppet page** is served by the board itself (`marionette/python/webserver.py` serves `marionette/web/`, including the MQTT and MediaPipe libraries and the gesture model in `web/vendor/`). It still runs in the laptop's browser: the hand tracking, drawing and music happen there. Browsers only allow the webcam on https or localhost, so there are two ways in:
- **Over Wi-Fi:** <https://chrisbust.local:8443>, with the laptop on the same network as the board. The certificate is self-signed, so the first visit warns: click **Advanced → Proceed**. Over https the page reaches the broker on `wss://test.mosquitto.org:8081`.
- **Over the USB cable:** run `adb forward tcp:8000 tcp:8000`, then open <http://localhost:8000>.

Click **Start camera** and hold up one or two hands. Lift a finger to pull its string; relax it and the limb drops. Tilt your hand to turn his head. Hold a hand sign to send a command (see [Hand signs](#hand-signs)). Turn the laptop sound up for the violin. The recordings go in `marionette/web/music/` (see `PIECES` in `marionette/python/main.py`). To use a real photo of Chris's face, put a `chris.png` next to `index.html`.

**From a terminal:** `python3 tools/mqtt_cli.py "wave and tell me your yaw"` (needs `pip install paho-mqtt`).

## The real marionette

The hardware, all on the UNO Q's microcontroller (wiring is in the header of [marionette/sketch/sketch.ino](marionette/sketch/sketch.ino)):
- **Servos:** 5 on a PCA9685: ch0 head, ch1 left arm, ch2 right arm, ch3 left leg, ch4 right leg.
- **Gyro:** an MPU-6050 in the back of the head, on its own I2C bus (A4/A5).
- **Chest screen:** a 1.3" SH1106 OLED showing Chris's face or his words. The LED matrix shows them too.

**Each servo can be a 180° SG90 or a 360° continuous servo** (M5Stack 360°); you pick which on the calibration page.
- **180° servos** go to an angle. Calibration records the pulse at each end of the safe range (arms and legs: home and top; head: left, center and right), and every target is mapped between them.
- **360° servos** are harder. A pulse sets speed, not angle, so nothing in the servo stops a limb at the wall. The sketch sets the limits instead:
  - **Arms and legs, dead reckoning.** Calibration times how long each limb takes, at a fixed speed, to go from *home* (hanging down) to *top* (just short of the wall), and back down. A limb's position is its run time divided by that time, and its target is always clamped to home..top.
  - **Head, closed loop.** The gyro's yaw says where the head really points, and calibration records its left and right limits. If the head turns the wrong way or stops getting closer to its target (for example, the battery is off), it stops and reports a fault.
  - **Off when still.** A servo that has reached its target gets no pulses at all (PCA9685 full-off), so it can't creep. A servo that isn't calibrated never moves on its own.

**Calibrating:** deploy the app, then open `calib.html` next to the puppet page (<https://chrisbust.local:8443/calib.html>, or <http://localhost:8000/calib.html> over USB). Each servo has hold-to-run − / + buttons and step-by-step instructions. Press **Save calibration** at the end. The calibration lives on the board in `/app/servo_calib.json` (redeploying keeps it), with a backup copy retained on MQTT at `ME193/q/anne/calib/saved`. While the page is open, poses don't move the servos; press **Done** to hand control back.

`hwtest/` is the bring-up app: it scans both I2C buses, moves each servo once, and shows the IMU on the OLED.

## Limitations

**What works:**
- The full loop runs on the board offline, apart from MQTT itself.
- The assignment's example command works.
- Out-of-domain requests are refused with a reason.
- The grammar means the output is always a valid plan: no crashes from malformed JSON, and no invented skills.
- `/status` and `/stop` answer instantly, even while the model is thinking.

**Limitations:**
- **Slow.** A command takes about 7–27 s (12.9 s on average) because the board's four Cortex-A53 cores generate about 3.5 tokens/s. A cold start needs about 3 min to read the instructions once.
- **One command at a time.** Up to 5 more wait in a queue; anything beyond that gets "I'm busy".
- **About 1 in 14 commands is misread** in testing, for example "kick your right leg" → "right leg down, then up", and "tell me you finished on topic anne" → a status report. Unusual phrasings will do worse than the test set.
- **Only what the 9 skills and 13 gestures cover.** It can't compose new motions; "do jumping jacks" would be refused or approximated.
- **The arms and legs have no position sensor.** Dead reckoning drifts a little with every move: in simulation, about 5% of the range after a dozen fast wave keyframes. It's worse if the servo battery runs low. If a limb's resting spot creeps, re-mark home on the calibration page. The app also assumes Chris is resting (limbs at home, head forward) when it starts.
- **The real limbs are slower than the virtual ones.** A 250 ms wave keyframe moves a real arm only part of the way, so gestures look smaller on the real doll.
- **The board's clock is only right on Wi-Fi.** Without network time, `report time` is wrong.
- **Hand signs are limited to the 7 signs MediaPipe's stock model knows** (one of which, the open palm, is the puppeteering pose). New signs would mean training a custom gesture model.
- **The sass is mild.** A 1.5B model at temperature 0 writes "I threw the frisbee, it flew high and far!" more often than a real zinger. The canned quips on reports are reliable because they're code.
- **Hand puppeteering needs a laptop webcam and browser.** MediaPipe runs on the laptop, not the board, and it needs a reasonably lit, plain background.
- **The broker is public and unauthenticated.** Anyone can send Chris commands. The grammar and guardrails limit what they can make him do, but not who can ask.

## Next steps

- **Positional servos, or a limit switch per limb**, so the arms and legs know where they are instead of dead reckoning.
- **Use more of the IMU:** commanded-vs-measured yaw would detect someone holding the head, and the accelerometer could feel a poke or a shake and tell the LLM.
- **Custom hand signs** trained with MediaPipe Model Maker, so any gesture can be a command.
- **Record and replay:** puppet a motion with your hand, then say "save that as happy dance" and "do the happy dance".
- **Faster model:** a fine-tuned 0.5B model, or a model run on the board's GPU or NPU.
