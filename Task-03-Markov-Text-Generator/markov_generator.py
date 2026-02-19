import random
import re
from collections import defaultdict

# ===== LOAD AND CLEAN TRAINING DATA =====
with open("data.txt", "r", encoding="utf-8") as file:
    text = file.read().lower()

# Remove punctuation
text = re.sub(r'[^\w\s]', '', text)

words = text.split()

# ===== BUILD 2-WORD MARKOV CHAIN =====
markov_chain = defaultdict(list)

for i in range(len(words) - 2):
    key = (words[i], words[i + 1])
    next_word = words[i + 2]
    markov_chain[key].append(next_word)


# ===== GENERATE RESPONSE FUNCTION =====
def generate_text(user_input, length=50):
    user_words = user_input.lower().split()

    # Try to use last 2 words from user input
    if len(user_words) >= 2:
        key = (user_words[-2], user_words[-1])
    else:
        key = random.choice(list(markov_chain.keys()))

    # If key not found, choose random start
    if key not in markov_chain:
        key = random.choice(list(markov_chain.keys()))

    result = [key[0], key[1]]

    for _ in range(length - 2):
        next_words = markov_chain.get(key)

        if not next_words:
            break

        next_word = random.choice(next_words)
        result.append(next_word)

        key = (key[1], next_word)

    return " ".join(result)


# ===== MAIN PROGRAM =====
print("=====================================")
print("   SMART MARKOV TEXT GENERATOR")
print("=====================================")

while True:
    user_input = input("\nEnter any text (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    generated_text = generate_text(user_input)

    print("\nGenerated Response:\n")
    print(generated_text)
