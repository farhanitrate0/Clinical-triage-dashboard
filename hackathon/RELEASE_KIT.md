# Release kit: LinkedIn post and video script

Numbers are for the v4 release. If the card's release changes, use the card's numbers.

## LinkedIn post (written for: your LinkedIn network and the Adaption / HackCulture teams)

Can a 2B open model replace a hosted API for medical triage in Hinglish? I tried, for the
#AdaptiveIntelligenceChallenge by @Adaption x @HackCulture.

My app Clinical-triage-dashboard sends patient messages to Gemini to pull out symptoms,
then applies fixed CTAS triage rules. Sending patient text to an API is its biggest
privacy problem. So I trained Qwen3.5-2B on Adaption to do that extraction on a laptop.

What happened:
- On 180 held-out test sentences in English, Hinglish and French, the untuned model
  caught 43% of emergencies. After training it caught 96%, with 95.6% accuracy. That's
  more accurate than Gemini (89.4%, p = 0.027), but it misses 2 more of 69 emergencies.
- Then I typed 41 messages the way people really text a clinic ("chatthi m bhot zor se
  pain hora h"). The tuned model fell to 54% accuracy, and Gemini kept 85%.
- Adaption's Visualize showed me why. Only 10% of my training Hinglish used phone
  spellings like "h", "hora" and "bhot", while 85% of my real messages did. The data was too clean.
- I used Invent a Dataset again to add 1,106 WhatsApp-style Hinglish rows and retrained.
  Real-message accuracy went from 54% to 61%. That's better, but still well behind Gemini.

The lesson: synthetic data can pass synthetic tests. Test on real human-typed messages
before you believe a number.

Built with Adaption's Invent a Dataset, Expand, Blueprint, AutoScientist and Visualize.
A doctor and a non-clinician also checked the labels blind. Weights, model card,
eval scripts and every mistake are open:
- Hugging Face: <HF link>
- Kaggle: <Kaggle link>
- GitHub: https://github.com/farhanitrate0/Clinical-triage-dashboard

Research prototype only. Not a medical device.

#OpenSource #HealthAI #LLM #Hinglish #HuggingFace

## Video script (2 to 3 minutes; written for: hackathon judges)

1. **(0:00-0:20) Problem.** Show the app. "This triage dashboard sends every patient
   message to a hosted API. Here's a small open model that does the same step on a laptop,
   in English, Hinglish and French."
2. **(0:20-0:50) Data.** Show `hackathon/MODEL_CARD.md`, the Adaption tool table.
   - "48 hand-written seeds. Expand grew them, and I rejected half after auditing."
   - "Invent a Dataset added 923 messy multilingual rows."
   - "Blueprint and preference pairs were tested and not used. Here's why."
3. **(0:50-1:20) Training.** Show the AutoScientist runs.
   - "AutoScientist's default recipe didn't work, so I set the recipe by hand."
   - "Five runs, including a 4B size comparison that did worse."
4. **(1:20-1:50) Results.** Show `figures/results.png`, left panel. "Emergency recall from
   43% to 96%, more accurate than Gemini (96 vs 89 percent), a quarter of its over-triage, and a 44 MB adapter. Gemini still catches two more emergencies."
5. **(1:50-2:30) The honest part.** Show the right panel, then the Visualize screenshots.
   - "On 41 messages I typed myself, it drops to 54%."
   - "Visualize showed why: only 10% of the training Hinglish used phone spellings, against 85% of real messages."
   - Then: "Invent again, 1,106 phone-typed Hinglish rows: v4 goes from 54 to 61 percent. Still behind Gemini on real messages; that's the honest next step."
6. **(2:30-2:50) Release.** Show the HF and Kaggle pages and the notebook running one Hinglish
   message. "Weights, card, eval and stats scripts are open. Research prototype, not a
   medical device."
