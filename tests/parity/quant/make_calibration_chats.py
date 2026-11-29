"""Writes src/convert/calibration_chats.inc: what AWQ and GPTQ calibrate on when convert is given no text
(convert/calibration_data.h). The prompts below were written for xpu-serve (MIT); each is answered by a model that
`xpu-serve serve` runs (OpenAI API; Qwen3-8B's q8 pack, thinking off, temperature 0.7, seed 7, eight at a time). The
replies are the model's. Two kinds, interleaved: conversations (PROMPTS, at most 450 tokens a reply), which convert
renders through each model's chat template, and prose (encyclopedia articles on TOPICS and commented code, at most
600 tokens), which it reads as plain text.

Run: xpu-serve serve <Qwen3-8B q8 pack> --port 18460 --sequences 8 --ctx 2048 &
     python3 tests/parity/quant/make_calibration_chats.py 18460
or, from the replies of an earlier run: python3 make_calibration_chats.py chats.json texts.json
"""

import concurrent.futures
import json
import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "src/convert/calibration_chats.inc"

PROMPTS = [
    # Explanations, science
    "Explain how photosynthesis turns light into chemical energy, step by step.",
    "Why is the sky blue during the day and red at sunset?",
    "What is the difference between a virus and a bacterium? Give examples of diseases caused by each.",
    "Explain plate tectonics to a curious twelve-year-old.",
    "How do vaccines train the immune system? Mention memory cells.",
    "What causes the seasons on Earth? Correct the common misconception about distance to the Sun.",
    "Describe the life cycle of a star like the Sun, from nebula to white dwarf.",
    "How does a refrigerator move heat from inside to outside?",
    "Explain entropy with three everyday examples.",
    "What is CRISPR and how is it used to edit genes?",
    "How do noise-cancelling headphones work?",
    "Why do some materials conduct electricity and others do not?",
    "Explain the greenhouse effect and which gases contribute most to it.",
    "How does GPS determine your position? Include the role of relativity.",
    "What is quantum entanglement, and what does it not allow you to do?",
    "Describe how the human heart pumps blood through the body.",
    "What is the difference between weather and climate?",
    "How do bees communicate the location of flowers to each other?",
    "Explain how a nuclear reactor produces electricity and how it is kept under control.",
    "Why do onions make people cry?",
    # Math and reasoning
    "A train leaves at 9:40 and arrives at 13:05. How long is the journey? Show your reasoning.",
    "Solve the system: 2x + 3y = 13 and x - y = -1. Explain each step.",
    "What is the derivative of x^3 * sin(x)? Show the product rule.",
    "A shop sells pencils at 3 for $1.20. How much do 17 pencils cost?",
    "Prove that the square root of 2 is irrational.",
    "Explain Bayes' theorem with a medical test example where the disease is rare.",
    "How many ways can 5 people sit around a round table? Explain why.",
    "Compute the sum of the integers from 1 to 250 and explain the trick you used.",
    "If a population doubles every 6 years, how long until it grows by a factor of 10?",
    "Explain what a matrix eigenvector is, with a 2x2 example.",
    "A rectangle has a perimeter of 34 cm and an area of 60 cm^2. Find its sides.",
    "What is the probability of rolling at least one six in four throws of a die?",
    "Explain the Monty Hall problem and why switching wins two thirds of the time.",
    "Integrate 1 / (1 + x^2) from 0 to 1 and explain the result.",
    "A car travels 150 km at 60 km/h and returns at 90 km/h. What is its average speed?",
    "Explain modular arithmetic using a clock, then compute 7^100 mod 5.",
    "What is a prime number? List the primes below 60 and describe the sieve of Eratosthenes.",
    "Convert 0.375 and 2/7 to binary fractions; which one terminates and why?",
    # Code
    "Write a Python function that returns the n-th Fibonacci number in O(log n) time.",
    "Write a C++ class for a fixed-size ring buffer with push, pop and size.",
    "Explain the difference between a process and a thread, with an example in Python.",
    "Write a SQL query that returns the top 3 customers by total order value in 2024.",
    "Write a bash script that finds the 10 largest files under a directory.",
    "Implement binary search in Rust and explain its edge cases.",
    "Write a JavaScript function that debounces another function.",
    "Explain what a race condition is and show how a mutex prevents it in C++.",
    "Write a Python script that reads a CSV file and prints the average of each numeric column.",
    "Review this code and suggest improvements: def f(l): r=[]; [r.append(x*2) for x in l if x%2==0]; return r",
    "Explain Big-O notation and give the complexity of quicksort in the best and worst case.",
    "Write a Go HTTP server with one endpoint that returns the current time as JSON.",
    "How does garbage collection in Java differ from reference counting in Python?",
    "Write a regular expression that matches IPv4 addresses and explain each part.",
    "Write unit tests with pytest for a function that validates email addresses.",
    "Explain how git rebase differs from git merge, with a small example history.",
    "Implement a LRU cache in Python with O(1) get and put.",
    "Write a CUDA-free matrix multiplication in C that is cache friendly, and explain the loop order.",
    "Explain what a Docker image layer is and how to keep images small.",
    "Write a TypeScript interface for a blog post with comments, and a function that counts words.",
    "Translate this Python to C++: squares = {x: x * x for x in range(10) if x % 3 == 0}",
    "What does the following C code print and why? int a = 5; printf(\"%d %d\", a++, ++a);",
    "Write a Dockerfile for a small Flask application and explain each line.",
    "Explain how a hash map handles collisions, comparing chaining and open addressing.",
    # Writing, creativity
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Write a haiku about autumn rain, then explain the imagery.",
    "Write a polite email asking a professor for an extension on an assignment.",
    "Write a product description for a waterproof hiking backpack.",
    "Write a limerick about a cat who learned to code.",
    "Draft a cover letter for a junior data analyst position.",
    "Write the opening paragraph of a mystery novel set in Venice.",
    "Write a persuasive paragraph arguing that cities should plant more trees.",
    "Write a dialogue between a teacher and a student who is afraid of failing.",
    "Write a speech for a friend's wedding, warm and a little funny.",
    "Describe a busy market in Marrakech using all five senses.",
    "Write a bedtime story about a dragon who is afraid of the dark.",
    "Rewrite this sentence to be more concise: In order to be able to achieve our goals, it is necessary that we "
    "work together.",
    "Write a sonnet about the ocean.",
    "Summarize the plot of Romeo and Juliet in five sentences.",
    # Advice, practical
    "How can I improve my sleep? Give practical, evidence-based tips.",
    "Plan a three-day trip to Kyoto for someone who loves temples and food.",
    "What should I consider when buying a used car?",
    "How do I start running if I have never exercised before?",
    "Give me a weekly vegetarian meal plan with a shopping list.",
    "How can a small team run effective meetings?",
    "Explain how compound interest works and why starting to save early matters.",
    "How do I prepare for a job interview at a software company?",
    "What are good strategies for learning a new language as an adult?",
    "How should I organize my desk to be more productive?",
    "My tomato plants have yellow leaves. What could be wrong?",
    "How do I negotiate a higher salary without damaging the relationship?",
    "Give me a recipe for a simple bread that needs no kneading.",
    "How do I explain to my parents that I want to change careers?",
    # History, society
    "What were the main causes of the First World War?",
    "Describe the rise and fall of the Roman Republic.",
    "Who was Ada Lovelace and why is she remembered?",
    "Explain the significance of the printing press in European history.",
    "What was the Silk Road and what was traded along it?",
    "Summarize the history of the Internet from ARPANET to today.",
    "What were the main achievements of the Tang dynasty?",
    "Explain the causes and effects of the Industrial Revolution in Britain.",
    "Who was Mansa Musa and why is he famous?",
    "Describe how the Apollo 11 mission reached the Moon.",
    "What is the difference between a democracy and a republic?",
    "Explain inflation and how central banks try to control it.",
    "What are the arguments for and against a universal basic income?",
    "Compare the economic systems of capitalism and socialism.",
    # Structured output, tools
    "Return a JSON object describing a book with fields title, author, year and a list of genres.",
    "Make a markdown table comparing Python, Java and Go on speed, typing and typical use.",
    "Extract the names, dates and amounts from this text as JSON: On 3 March, Anna paid Ben 45 euros; on 7 March "
    "Ben paid Carla 12.50 euros.",
    "List the planets of the solar system in a table with their distance from the Sun in AU.",
    "Convert this to YAML: {\"server\": {\"port\": 8080, \"hosts\": [\"a\", \"b\"]}, \"debug\": false}",
    "Write a step-by-step checklist for deploying a web application.",
    "Classify these reviews as positive, negative or neutral: 'Great value', 'Broke after a day', 'It is a phone'.",
    "Create a JSON schema for a user profile with name, email, age and an optional list of interests.",
    "Give me a CSV with 8 rows of fictional employees: name, department, salary.",
    "Outline a presentation about renewable energy in 6 slides with bullet points.",
    # Translation, other languages
    "Translate into French: The meeting has been moved to Thursday afternoon because of the strike.",
    "Translate into German: Could you please send me the invoice by the end of the week?",
    "Translate into Spanish and explain any idioms: It is raining cats and dogs, so let's call it a day.",
    "Translate into Japanese: Thank you for your help yesterday. I learned a lot.",
    "Translate into Chinese: Artificial intelligence is changing how we work and learn.",
    "Explica en español cómo funciona la fotosíntesis.",
    "Écris un court poème sur la mer en français.",
    "Erkläre auf Deutsch, wie ein Elektroauto funktioniert.",
    "Spiega in italiano la differenza tra il caffè espresso e il caffè americano.",
    "Explique em português como economizar dinheiro todos os meses.",
    "请用中文介绍一下长城的历史。",
    "请写一首关于春天的短诗。",
    "日本の四季について日本語で説明してください。",
    "Расскажи по-русски о Санкт-Петербурге.",
    "اشرح باللغة العربية فوائد القراءة اليومية.",
    "हिंदी में बताइए कि योग के क्या फायदे हैं।",
    "한국어로 김치 만드는 방법을 설명해 주세요.",
    "Türkçe olarak İstanbul'un tarihini kısaca anlat.",
    "Leg in het Nederlands uit hoe je een fiets onderhoudt.",
    "Wyjaśnij po polsku, czym jest fotosynteza.",
    "Giải thích bằng tiếng Việt tại sao cần ngủ đủ giấc.",
    "Jelaskan dalam bahasa Indonesia cara membuat nasi goreng.",
    # Analysis, comparison, opinion
    "Compare electric cars and hybrid cars for someone who drives 50 km a day.",
    "What are the pros and cons of remote work for companies and employees?",
    "Analyze the strengths and weaknesses of nuclear power as a climate solution.",
    "Is it better to rent or buy a home? Explain the factors that matter.",
    "Compare SQL and NoSQL databases, with examples of when to use each.",
    "What makes a good scientific experiment? Discuss controls and sample size.",
    "Critique this argument: Every time I wash my car it rains, so washing my car causes rain.",
    "Compare the leadership styles of a coach and a manager.",
    "Discuss the ethics of using AI to grade student essays.",
    "What are the trade-offs of microservices compared to a monolith?",
    # Long-form, multi-part
    "I am building a mobile app for tracking habits. Suggest features, a data model and a monetization plan.",
    "Explain how a large language model is trained, from data collection to fine-tuning, for a non-expert.",
    "Write a lesson plan for teaching fractions to 9-year-olds, with activities and an assessment.",
    "Help me write a project proposal for a community garden: goals, budget, timeline and risks.",
    "Explain the full process of making chocolate from cacao beans.",
    "Design a database schema for a library with books, members and loans, and write the SQL to create it.",
    "Walk me through debugging a web page that loads slowly, from the network tab to the server.",
    "Explain the water cycle, then write three quiz questions about it with answers.",
    "Describe the architecture of a modern CPU: pipelines, caches, branch prediction and out-of-order execution.",
    "Create a 4-week study plan for passing a beginner statistics exam.",
    # Short, conversational
    "Hi! How are you today?",
    "Tell me a fun fact about octopuses.",
    "What's a good name for a golden retriever puppy?",
    "Can you recommend three classic science fiction novels?",
    "What is the capital of Australia?",
    "How many minutes are there in a week?",
    "Give me a riddle and its answer.",
    "What's the weather usually like in Iceland in July?",
    "Suggest a quick 10-minute workout I can do at my desk.",
    "What does 'serendipity' mean? Use it in a sentence.",
]

TOPICS = [
    "the city of Prague", "the Amazon rainforest", "the history of the bicycle", "the Byzantine Empire",
    "the composer Johann Sebastian Bach", "the invention of the telephone", "the Great Barrier Reef",
    "the Meiji Restoration in Japan", "the chemical element carbon", "the painter Frida Kahlo", "the Sahara desert",
    "the history of the Olympic Games", "the economy of Brazil", "the Hubble Space Telescope", "the French Revolution",
    "the river Danube", "the mathematician Emmy Noether", "the history of jazz", "the city of Lagos",
    "the immune system", "the Ottoman Empire", "the game of chess", "the Antarctic Treaty", "the novel Don Quixote",
    "the history of coffee", "volcanoes of Iceland", "the Mughal Empire", "the physicist Marie Curie",
    "the Panama Canal", "the history of printing in China", "the city of Buenos Aires", "the honeybee",
    "the Industrial Revolution in Germany", "the Andes mountains", "the history of vaccination",
    "the Maya civilization",
    "the planet Jupiter", "the sport of cricket", "the Hanseatic League", "the poet Rumi", "the Mediterranean diet",
    "the history of the steam engine", "the city of Mumbai", "plate tectonics", "the Renaissance in Florence",
    "the African elephant", "the history of the euro", "the Trans-Siberian Railway", "the writer Chinua Achebe",
    "the Roman aqueducts", "the city of Istanbul", "the history of photography", "the Dead Sea", "the Inca road system",
    "the theory of evolution", "the Korean alphabet Hangul", "the history of the piano", "the Galapagos Islands",
    "the Apollo program", "the city of Kyoto", "the history of banking in Italy", "the blue whale",
    "the Taj Mahal", "the history of football", "the Swiss Confederation", "the Black Death",
    "the Nile",
]

CODE = [
    "Write a well-commented Python module that parses a log file, counts errors per hour and prints a report.",
    "Write a well-commented C++17 program that reads a CSV of temperatures and prints the monthly averages.",
    "Write a well-commented JavaScript module implementing a small event emitter with on, off and emit.",
    "Write a well-commented Rust program that walks a directory tree and prints the total size of each folder.",
    "Write a well-commented Python class for a bank account with deposits, withdrawals and a transaction history.",
    "Write a well-commented SQL schema and queries for a small online shop: products, orders and customers.",
    "Write a well-commented Go program that downloads three URLs concurrently and prints their sizes.",
    "Write a well-commented Java class implementing a thread-safe bounded queue.",
    "Write a well-commented Python script that trains a linear regression with gradient descent using numpy.",
    "Write a well-commented C function that parses an integer from a string and reports errors.",
    "Write a well-commented TypeScript React component for a to-do list with add and remove.",
    "Write a well-commented bash script that backs up a directory into a dated tar archive and keeps the last 7.",
    "Write a well-commented Python implementation of Dijkstra's shortest path algorithm with an example graph.",
    "Write a well-commented Kotlin data class and functions for parsing and validating a user registration form.",
    "Write a well-commented C++ template for a matrix class with addition, multiplication and transpose.",
    "Write a well-commented Python asyncio server that echoes lines back to each client.",
]

CODE_PROMPTS = [
    "Write a well-commented Python module that parses a log file, counts errors per hour and prints a report.",
    "Write a well-commented C++17 program that reads a CSV of temperatures and prints the monthly averages.",
    "Write a well-commented JavaScript module implementing a small event emitter with on, off and emit.",
    "Write a well-commented Rust program that walks a directory tree and prints the total size of each folder.",
    "Write a well-commented Python class for a bank account with deposits, withdrawals and a transaction history.",
    "Write a well-commented SQL schema and queries for a small online shop: products, orders and customers.",
    "Write a well-commented Go program that downloads three URLs concurrently and prints their sizes.",
    "Write a well-commented Java class implementing a thread-safe bounded queue.",
    "Write a well-commented Python script that trains a linear regression with gradient descent using numpy.",
    "Write a well-commented C function that parses an integer from a string and reports errors.",
    "Write a well-commented TypeScript React component for a to-do list with add and remove.",
    "Write a well-commented bash script that backs up a directory into a dated tar archive and keeps the last 7.",
    "Write a well-commented Python implementation of Dijkstra's shortest path algorithm with an example graph.",
    "Write a well-commented Kotlin data class and functions for parsing and validating a user registration form.",
    "Write a well-commented C++ template for a matrix class with addition, multiplication and transpose.",
    "Write a well-commented Python asyncio server that echoes lines back to each client.",
]

TEXT_PROMPTS = [f"Write an encyclopedia article about {t}: several plain paragraphs, no headings or lists."
                for t in TOPICS] + CODE_PROMPTS


def reply(port, prompt, max_tokens):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0.7, "top_p": 0.9, "seed": 7,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]["content"].strip()


def ask(port, prompt):
    return {"user": prompt, "assistant": reply(port, prompt, 450)}


def interleave(chats, texts):
    out = []
    for i in range(max(len(chats), len(texts))):
        out += chats[i:i + 1] + [{"text": t["text"]} for t in texts[i:i + 1]]
    return out


def write(chats):
    """The JSON as adjacent raw string literals of at most 100 bytes a line (cut between characters)."""
    data = json.dumps(chats, ensure_ascii=False).encode()
    lines, start = [], 0
    while start < len(data):
        end = min(start + 100, len(data))
        while end < len(data) and (data[end] & 0xC0) == 0x80:  # not inside a character
            end -= 1
        piece = data[start:end].decode()
        assert ")xs\"" not in piece
        lines.append('R"xs(' + piece + ')xs"')
        start = end
    head = "// Written by tests/parity/quant/make_calibration_chats.py; do not edit.\n"
    OUT.write_text(head + "\n".join(lines) + "\n")
    print(f"wrote {OUT}: {len(chats)} entries, {len(data)} bytes")


def main():
    if sys.argv[1].endswith(".json"):  # the replies of an earlier run
        chats = [{"user": c["user"], "assistant": c["assistant"]} for c in json.load(open(sys.argv[1]))]
        return write(interleave(chats, json.load(open(sys.argv[2]))))
    port = sys.argv[1]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        chats = list(pool.map(lambda p: ask(port, p), PROMPTS))
        texts = list(pool.map(lambda p: {"text": reply(port, p, 600)}, TEXT_PROMPTS))
    write(interleave(chats, texts))


if __name__ == "__main__":
    main()
