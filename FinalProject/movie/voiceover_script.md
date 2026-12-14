# Voice-over script: how Chris's transformer works

The movie (`transformer_explainer.mp4`) is 3:04 long and has no sound. Each section below covers one scene and gives the time when it starts. The words are a starting point, so say them your own way. Each section is sized for a normal speaking pace (about 2.5 words a second). If you run long, slow the movie down instead of rushing: change the seconds in `TRANSFORMER` in `make_movies.py` and re-run `python movie/make_movies.py transformer`.

The numbers on screen are real: the tokens, their IDs, the probabilities and the timings were recorded from Chris's model (Qwen2.5-1.5B) on the UNO Q for the command "wave your right arm and look happy". The attention lines and embedding colors are illustrations.

The other movie, `system_explainer.mp4` (1:00), needs no voice-over: its captions tell the story.

---

**0:00 Title**
> This is Chris the Mari-Anne-ette. Here's how his transformer turns my words into a plan.

**0:06 The job**
> I type "wave your right arm and look happy". A language model running on the Arduino, Qwen 2.5 with one and a half billion weights, has to turn that into a JSON plan of Chris's skills. And its only real job is to predict the next token.

**0:18 Tokens**
> First, the text is cut into tokens: whole words or pieces of words. Each one has an ID number. "Right", with its space, is token 1290. The model never sees letters, only these numbers, out of a vocabulary of about 152 thousand.

**0:32 The prompt**
> Before my command, the model reads Chris's instructions: his nine skills, the rules, and example commands with the right plans. That's 1,053 tokens. My command adds only 17.

**0:44 Embeddings**
> Each token ID is looked up in a table and becomes a list of 1,536 numbers, called an embedding. Words with similar meanings get similar lists, so "wave" ends up close to "greet" and "waving".

**0:58 Attention**
> Next comes attention, the heart of the transformer. Every token looks back at all the tokens before it and decides which ones matter. "Right" pays strong attention to "arm", so the model knows which arm I mean. It also looks back at the instructions, where my command matches the example "wave your right arm and tell me your yaw". Each layer has twelve attention heads, each looking for a different kind of link.

**1:20 28 layers**
> Attention is followed by a small neural network that processes each token. That pair is one layer, and the model stacks 28 of them. Each layer refines the meaning a little more. All of this uses weights learned from huge amounts of internet text.

**1:34 Next token**
> At the end, the model gives every one of its 152 thousand tokens a probability. Here, Chris has written "skill", quote, and has to choose the skill. "Gesture" gets 77 percent, "move" 21, and "wave" one percent. Chris uses temperature zero, so he always takes the top token: gesture.

**1:54 One token at a time**
> Then the chosen token is added to the text, and the whole model runs again to predict the next one. One token at a time, the plan grows: gesture, wave right, face, happy. This plan took 29 tokens and about 15 seconds, so about two and a half tokens a second on the board.

**2:12 Grammar**
> To keep the plan valid, a grammar checks every token before it's picked. "Wave" isn't one of Chris's skills, so it's blocked, and so is "movement". Only tokens that can lead to a real skill survive. The model can still pick the wrong action, but it can never write broken JSON or invent a skill.

**2:28 KV cache**
> Reading all 1,053 instruction tokens takes three and a half minutes on this board. So after the first time, Chris saves what attention computed for them, the KV cache, to a file. Now he's ready in about 16 seconds.

**2:40 Quantization**
> And to fit in the board's 4 gigabytes, each weight is squeezed from 16 bits to about 4. The model shrinks from 3.1 gigabytes to 1.1, losing only a little accuracy.

**2:50 The plan runs**
> Tokens, embeddings, attention, 28 layers, the next token, and a grammar. And Chris waves.

**2:58 End**
> A next-token predictor, running on an Arduino.
