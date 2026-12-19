Hi, could you help me with a 15 to 20 minute check? It is for a student research
prototype, not a product, and it only uses made-up messages (no real patients).

I trained a small AI model to read a short message (English or Hinglish) and pull out the
symptoms, and fixed rules then suggest how urgent it is. I wrote the labels with AI help,
so I need a clinician's judgement on how urgent each message really is.

**What to do**

1. Open `review_tool.html` in a browser (double-click it).
2. Choose the file `clinician_set.jsonl`.
3. For each message press one key. Rate what the message describes right now:
   - **1 Emergency**: needs emergency care now.
   - **2 Urgent**: should be seen by a doctor within hours to a day.
   - **3 Minor**: self-care or a routine visit.
   - **4 No current problem**: not a symptom, already resolved, or denied.
   - **5 Not sure**.
4. Press "Download my ratings" and send me the file `my_ratings.json`.

There are 108 messages. Rating fewer is still useful: they are shuffled, so any first part
is a fair sample. You do not see anyone's label, and you do not need to read French (none
is included).

**What I will do with it:** compare your levels with mine, report the agreement honestly
in the model card, and credit you only if you want to be named. This is a research
prototype and not a medical device, and your rating does not mean you endorse it.

Thank you!
