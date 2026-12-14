# Show-and-tell cheat sheet

## Before class (5 min)

1. Power the UNO Q. At school it joins **Tufts_Robot** Wi-Fi by itself and connects straight to `test.mosquitto.org`.
   - If MQTT doesn't connect (the board's status never shows up), plug the board into the laptop and run `FinalProject/tools/usb_mqtt.sh` in a terminal. The board then uses the laptop's internet.
2. Chris starts by himself when the board powers up and is ready about 1.5 min later. The LED matrix shows "thinking" eyes and then a calm face when it's ready.
   - If he isn't running: `python ~/AI_in_mobile_robots/tools/deploy.py FinalProject/marionette/python/main.py`.
3. On the laptop, open the page the board serves:
   - Over Wi-Fi (laptop on the same network as the board): <https://chrisbust.local:8443>. The first time, click **Advanced → Proceed** past the certificate warning.
   - Or over the USB cable: `adb forward tcp:8000 tcp:8000`, then <http://localhost:8000>.
   - Check that the pills read **MQTT connected** and **UNO Q: idle**.
   - Click **Start camera**. That click also unlocks the page's sound: turn the laptop volume up for the violin.

## The 60-second demo

1. **Puppet with your hand.** Hold your hand up: Chris hangs from your fingertips. Curl a finger to pull a string, and tilt your hand to turn his head.
2. **Hand signs.** Hold ☝️ still for a second: the ring fills, the LLM plans it, Chris throws a frisbee and brags about it on `ME193/q/anne/news`. Hold 🤟: he plays the violin (Tchaikovsky) through the laptop speakers, with a violin on his chest screen. ✊ stops him.
3. **Talk to him.** Type *"Type Hi on the LED matrix and then send back on MQTT on topic fred message I am done"*:
   - "Hi" scrolls on the real LED matrix and in the speech bubble.
   - `fred: I am done` appears in the log.
4. **Ask for information:** *"look left and tell me your yaw on topic fred"*. Or *"where are you?"* (Austria, the Wilder Kaiser) and *"what's the best sport?"* (frisbee, obviously).
5. **Show its limits:** *"make me a sandwich"*. Chris shrugs, looks sad and says "Nope." plus a sassy reason.
6. **Ask for status:** `/status`.

## Explaining the LLM to the person across from you

Point at the **Inside the LLM, live** panel while Chris thinks.

- **"It's a next-word predictor."** It reads the instructions, a few examples and your command, then writes the plan one token at a time. Each token is a piece of a word.
- **"Each colored chip is one token it wrote."** Hover over one: the bars show its top 5 guesses for that spot. It almost always picks the top one, because temperature is 0.
- **"How does it decide?"**
  - Every token becomes a list of numbers (1,536 of them).
  - These pass through 28 transformer layers. In each layer, **attention** lets every token look back at every earlier token and pull in what's relevant. "fred" connects to "topic", and "it is done" connects to "send back".
  - The last layer gives a score to every token in its vocabulary of about 150,000. Softmax turns the scores into the probabilities on the bars.
- **"Why it can't go rogue":** the board forces the output through a **grammar**. Any token that would break the JSON plan format, or name a skill Chris doesn't have, is blocked before it's chosen. A wavy underline marks a token where the grammar overruled the model.
- **"Everything runs on this board":** a 1.5 billion parameter model (Qwen2.5-1.5B), squeezed to 4 bits per weight, on four small phone-class CPU cores. No internet is needed for the thinking, only for MQTT.

## If the professor tests "something crazy"

- **Floods of commands:** they queue (up to 5), and the rest get "I'm busy".
- **Impossible or general-knowledge requests:** Chris refuses and explains why.
- **Long text:** the grammar limits it to 60 characters.
- **Emoji:** shown as `?` on the matrix.
- **`/stop`** (or a ✊ held at the camera): abandons the current plan and clears the queue.
- **`/model small`:** switches to the 0.5B model (faster, but only 29% accurate in testing). **`/model big`** switches back to the 1.5B default.
- **If the model process crashes,** the app restarts it by itself.
