"""
Collect about 10,000 DIFFERENT study questions that have KNOWN-CORRECT answers.

Why: the model can only learn correct answers from many different, correct examples.
Repeating the same 31 answers 300 times only makes it memorise them.

Sources (free datasets on Hugging Face):
  - SciQ   (allenai/sciq)      science questions + correct answer + explanation
  - GSM8K  (openai/gsm8k)      maths word problems + step-by-step solution
  - ARC    (allenai/ai2_arc)   school science multiple-choice questions
  - MMLU   (cais/mmlu)         57 university subjects, multiple choice

Output:
  data/seeds.jsonl     -> upload to Colab (notebooks/1_build_dataset.ipynb)
     type="teacher": a question + its correct answer; the teacher model writes the
                     StudyBuddy-style reply in Colab
     type="ready"  : hand-written rows (identity, greetings, "I'm not sure", your topics)
  data/eval_questions.jsonl -> 200 held-out questions (NOT trained on), to measure accuracy

Run:  python scripts/collect_questions.py      (downloads about 30 MB the first time)
"""
import json
import os
import random
import re
from datasets import load_dataset

random.seed(42)

# How many questions to take from each source (about 10,400 in total; the quality
# check in Colab removes a few, leaving about 10,000 rows).
N_SCIQ, N_GSM8K, N_ARC_EASY, N_ARC_CHALLENGE, N_MMLU = 3700, 2700, 1600, 700, 1550

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
seen = set()
def unique(question):
    key = re.sub(r"\W+", " ", question.lower()).strip()
    if key in seen:
        return False
    seen.add(key)
    return True

def mc_question(question, options):
    letters = "ABCDEFGH"
    lines = [question.strip(), ""] + [f"{letters[i]}) {opt}" for i, opt in enumerate(options)]
    return "\n".join(lines)

def clean_gsm8k(solution):
    solution = re.sub(r"<<[^>]*>>", "", solution)          # remove calculator notes
    steps, final = solution.split("####")
    return steps.strip(), final.strip().replace(",", "")

# ----------------------------------------------------------------------------
# Teacher seeds (the teacher model will write the StudyBuddy answer in Colab)
# ----------------------------------------------------------------------------
seeds, evals = [], []

print("Loading SciQ ...")
sciq = load_dataset("allenai/sciq")
rows = [r for r in sciq["train"] if len(r["question"]) < 300]
random.shuffle(rows)
for r in rows:
    if sum(s["source"] == "sciq" for s in seeds) >= N_SCIQ:
        break
    if unique(r["question"]):
        seeds.append({"type": "teacher", "source": "sciq", "subject": "science",
                      "question": r["question"].strip(), "reference": r["correct_answer"].strip(),
                      "context": r["support"].strip()[:800], "check": "contains"})
for r in list(sciq["test"])[:50]:
    evals.append({"source": "sciq", "question": r["question"], "reference": r["correct_answer"], "check": "contains"})

print("Loading GSM8K ...")
gsm = load_dataset("openai/gsm8k", "main")
rows = list(gsm["train"])
random.shuffle(rows)
for r in rows[:N_GSM8K]:
    steps, final = clean_gsm8k(r["answer"])
    if unique(r["question"]):
        seeds.append({"type": "teacher", "source": "gsm8k", "subject": "maths",
                      "question": r["question"].strip(), "reference": final,
                      "context": steps, "check": "number"})
for r in list(gsm["test"])[:50]:
    evals.append({"source": "gsm8k", "question": r["question"], "reference": clean_gsm8k(r["answer"])[1], "check": "number"})

print("Loading ARC ...")
for config, n, n_eval in [("ARC-Easy", N_ARC_EASY, 50), ("ARC-Challenge", N_ARC_CHALLENGE, 25)]:
    arc = load_dataset("allenai/ai2_arc", config)
    rows = list(arc["train"]) + list(arc["validation"])
    random.shuffle(rows)
    taken = 0
    for r in rows:
        if taken >= n:
            break
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels or not unique(r["question"]):
            continue
        idx = labels.index(r["answerKey"])
        seeds.append({"type": "teacher", "source": "arc", "subject": "science",
                      "question": mc_question(r["question"], texts),
                      "reference": f"{'ABCDEFGH'[idx]}) {texts[idx]}", "context": "", "check": "choice"})
        taken += 1
    for r in list(arc["test"])[:n_eval]:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] in labels:
            idx = labels.index(r["answerKey"])
            evals.append({"source": "arc", "question": mc_question(r["question"], texts),
                          "reference": f"{'ABCDEFGH'[idx]}) {texts[idx]}", "check": "choice"})

print("Loading MMLU ...")
mmlu = load_dataset("cais/mmlu", "all")
rows = [r for r in mmlu["test"] if len(r["question"]) < 500 and r["subject"] not in
        ("professional_law", "high_school_european_history", "high_school_us_history", "high_school_world_history")]
random.shuffle(rows)
for r in rows[:N_MMLU]:
    if unique(r["question"]):
        a = r["answer"]
        seeds.append({"type": "teacher", "source": "mmlu", "subject": r["subject"].replace("_", " "),
                      "question": mc_question(r["question"], r["choices"]),
                      "reference": f"{'ABCD'[a]}) {r['choices'][a]}", "context": "", "check": "choice"})
for r in list(mmlu["validation"])[:25]:
    a = r["answer"]
    evals.append({"source": "mmlu", "question": mc_question(r["question"], r["choices"]),
                  "reference": f"{'ABCD'[a]}) {r['choices'][a]}", "check": "choice"})

# ----------------------------------------------------------------------------
# Hand-written rows (already in final form, no teacher needed)
# ----------------------------------------------------------------------------
ready = []

identity_answers = [
    "I am StudyBuddy, a study assistant fine-tuned from Qwen. I explain topics with a short answer, an example, and a study tip.",
    "I'm StudyBuddy, your study assistant. I was fine-tuned from the Qwen model to explain topics clearly, with an example and a tip.",
    "My name is StudyBuddy. I'm a study assistant built by fine-tuning Qwen, and I help you understand topics step by step.",
]
identity_questions = [
    "Who are you?", "What is your name?", "Introduce yourself.", "What can you do?", "Who am I talking to?",
    "Are you my study assistant?", "How do you help students?", "Tell me about yourself.", "what's your name",
    "who r u", "Who made you?", "Which model are you based on?", "What are you?", "Are you a human?",
    "What should I call you?", "Are you StudyBuddy?", "What kind of assistant are you?", "Hi, who is this?",
    "Can you introduce yourself briefly?", "What is StudyBuddy?",
]
for i, q in enumerate(identity_questions):
    ready.append((q, identity_answers[i % 3]))
for q in ["Are you ChatGPT?", "Are you Qwen?", "Are you Gemini?", "Are you Claude?"]:
    ready.append((q, "No, I am StudyBuddy, a study assistant fine-tuned from the open Qwen model. I help you understand topics with an answer, an example, and a study tip."))
ready.append(("Are you a human?", "No, I'm StudyBuddy, an AI study assistant fine-tuned from Qwen. I can explain topics, but always double-check important facts with your course material."))

social = [
    ("hi", "Hi! I'm StudyBuddy. What topic would you like to study today?"),
    ("hello", "Hello! What are you learning today? Ask me any study question."),
    ("hey there", "Hey! Ready to learn something? Send me your question."),
    ("Good morning", "Good morning! What would you like to study today?"),
    ("Good evening", "Good evening! What topic can I help you with?"),
    ("How are you?", "I'm doing well, thanks for asking! What would you like to learn today?"),
    ("thanks", "You're welcome! Ask me anything else you're studying."),
    ("Thank you so much!", "Happy to help! Good luck with your studies."),
    ("thank you, that helped", "Great to hear! Let me know if you want to practise another topic."),
    ("bye", "Goodbye! Good luck with your studies."),
    ("See you later", "See you later! Come back any time you have a question."),
    ("ok", "Okay! Do you have another question?"),
    ("cool", "Glad you think so! What should we study next?"),
    ("I am tired of studying", "That's normal. Take a 10-minute break, drink some water, and then try one small task. Short focused sessions work better than long tired ones."),
    ("I'm stressed about my exam", "That's very common. Make a short plan: list the topics, start with the most important one, and practise with past questions. Small steps reduce stress."),
    ("Can you help me?", "Of course! Tell me the topic or question you're working on."),
    ("I don't understand anything", "That's okay, let's start small. Tell me the topic and which part is confusing, and we'll go step by step."),
    ("You are wrong", "Thanks for pointing that out. I can make mistakes, so please check your textbook or notes. Tell me what seems wrong and I'll explain again."),
]
ready += social

unsure = [
    ("What will be on my exam tomorrow?", "I can't know what your exam will include. Check your syllabus, past papers, and any topics your teacher highlighted in class."),
    ("What is my professor's name?", "I don't have access to information about your university or professor. You can find it on your course page or timetable."),
    ("What grade will I get?", "I can't predict your grade. Practising past questions and reviewing feedback from your teacher are the best ways to improve it."),
    ("What is today's news?", "I don't have access to live news. Please check a trusted news website for today's updates."),
    ("What's the weather today?", "I can't check the weather because I don't have internet access. Try a weather app or website."),
    ("What is the date today?", "I don't have access to a clock or calendar. Please check your device for today's date."),
    ("What is the latest version of Python right now?", "I'm not sure, because I don't have up-to-date information. Check python.org for the latest version."),
    ("Who won yesterday's match?", "I don't have access to recent events, so I can't say. A sports news website will have the result."),
    ("What is the population of my village?", "I'm not sure. Small local statistics are best found in your country's official census data."),
    ("When is my assignment due?", "I don't have access to your course schedule. Please check your learning portal or ask your teacher."),
    ("What did my teacher say in class today?", "I wasn't in your class, so I don't know. Ask a classmate or check if your teacher shared notes or slides."),
    ("Tell me the answers to my homework", "I can't see your homework, but I can help you learn how to solve it. Send me one question and we'll work through it step by step."),
    ("What is the exact stock price of Apple now?", "I don't have live market data, so I can't give the current price. Check a financial website for real-time prices."),
    ("What is the best university in the world this year?", "I'm not sure, because rankings change every year and I don't have current data. Check the latest QS or Times Higher Education rankings."),
    ("What is the password for my university Wi-Fi?", "I don't have that information. Please ask your university's IT help desk."),
    ("How many students are in my class?", "I don't know that. Your class list or teacher can tell you."),
]
ready += unsure

# Your 31 original topics, kept with 3 phrasings each (not 32).
# (The hand-written question/answer pairs are stored in data/seed_topics.json.)
seed_topics = json.load(open("data/seed_topics.json", encoding="utf-8"))
phrasings = ["{q}", "Explain this in simple words: {q}", "I am revising for a test. {q}",
             "Can you help me understand this? {q}", "Teach me this topic: {q}"]
for topic in seed_topics:
    question, answer = topic["question"], topic["answer"]
    for p in random.sample(phrasings, 3):
        ready.append((p.format(q=question), answer))

for q, a in ready:
    seeds.append({"type": "ready", "source": "handmade", "question": q, "response": a})

random.shuffle(seeds)
os.makedirs("data", exist_ok=True)
with open("data/seeds.jsonl", "w", encoding="utf-8") as f:
    for s in seeds:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
with open("data/eval_questions.jsonl", "w", encoding="utf-8") as f:
    for e in evals:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

counts = {}
for s in seeds:
    counts[s["source"]] = counts.get(s["source"], 0) + 1
print("\nRows per source:", counts)
print(f"Total seeds: {len(seeds)}  ->  data/seeds.jsonl")
print(f"Held-out eval questions: {len(evals)}  ->  data/eval_questions.jsonl")
