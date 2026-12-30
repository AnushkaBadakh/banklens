"""Complaint triage eval: rules baseline, current prompt, prompt with category definitions.

Put this in the BankLens root, start Ollama, then run:  python eval_llm.py
Uses llama3.2:3b unless BANKLENS_OLLAMA_MODEL is set.
"""

import os

from banklens.genai import ComplaintAnalyser, OllamaBackend, RuleBasedBackend

DEFINITIONS = """Category guide:
fraud = someone else took or tried to take money, card details or identity, including scams.
billing = the bank's own charges, fees, interest, refunds or payment posting are wrong.
account_access = the customer cannot get into or use their account or card.
service = staff behaviour, delays or lack of response, with no other problem above.
other = general questions and requests."""

# (complaint, category, priority). Priority follows the guide in prompts.py.
CASES = [
    ("Money left my account to a person I have never heard of.", "fraud", "high"),
    (
        "A caller pretending to be from your bank got my OTP and emptied my savings.",
        "fraud",
        "high",
    ),
    (
        "There are three purchases from another country and I have never been there.",
        "fraud",
        "high",
    ),
    ("Someone opened a loan in my name that I never applied for.", "fraud", "high"),
    (
        "I paid for a phone through a link in a text message and it was a fake shop.",
        "fraud",
        "high",
    ),
    ("My wallet was taken on the bus and the card has been used since.", "fraud", "high"),
    ("The same electricity payment was taken from my account two times.", "billing", "medium"),
    (
        "You added an annual fee although the card was sold to me as free for life.",
        "billing",
        "medium",
    ),
    (
        "I returned the item weeks ago but the money is still not back on my card.",
        "billing",
        "medium",
    ),
    ("I paid my bill before the due date and still got a penalty.", "billing", "medium"),
    ("The interest on my loan this month is higher than the agreed rate.", "billing", "medium"),
    ("The ATM did not give me cash but the amount was deducted.", "billing", "medium"),
    ("The app keeps saying my PIN is wrong and now I cannot get in.", "account_access", "medium"),
    ("My account was frozen without warning and I cannot pay my rent.", "account_access", "medium"),
    ("The one time code never reaches my phone so I cannot sign in.", "account_access", "medium"),
    (
        "I changed my number and now net banking will not let me through.",
        "account_access",
        "medium",
    ),
    (
        "My debit card is declined everywhere even though I have enough balance.",
        "account_access",
        "medium",
    ),
    ("Your system blocked my card while I am travelling.", "account_access", "medium"),
    ("The staff at the branch spoke to me as if I was wasting their time.", "service", "low"),
    ("I have emailed four times and nobody has replied.", "service", "low"),
    ("I waited two hours at the counter to update my address.", "service", "low"),
    ("The helpline keeps transferring me and then the call drops.", "service", "low"),
    ("The manager promised a call back last week and it never came.", "service", "low"),
    ("The chat assistant repeats the same answer and will not connect a person.", "service", "low"),
    ("How do I add a nominee to my savings account?", "other", "low"),
    ("Please tell me the documents needed to open a joint account.", "other", "low"),
    ("Do you offer education loans for studying abroad?", "other", "low"),
    ("I would like a copy of my interest certificate for tax filing.", "other", "low"),
    ("What is the minimum balance for a salary account?", "other", "low"),
    ("Can I change my home branch to another city?", "other", "low"),
]


class WithoutDefinitions(OllamaBackend):
    def complete(self, prompt):
        return super().complete(prompt.replace("\n\n" + DEFINITIONS, ""))


class WithDefinitions(OllamaBackend):
    def complete(self, prompt):
        return super().complete(prompt)


def evaluate(name, backend):
    analyser = ComplaintAnalyser(backend)
    category = priority = fallback = 0
    misses = []
    for text, want_category, want_priority in CASES:
        r = analyser.analyze(text)
        fallback += r.fallback_used
        # A fallback answer comes from the rules, so it does not count for the LLM.
        if not r.fallback_used:
            category += r.category == want_category
            priority += r.priority == want_priority
        if r.fallback_used or (r.category, r.priority) != (want_category, want_priority):
            got = "fallback" if r.fallback_used else f"{r.category}/{r.priority}"
            misses.append(f"  want {want_category}/{want_priority}, got {got}: {text}")
    n = len(CASES)
    print(f"\n{name}: category {category}/{n} | priority {priority}/{n} | fallback {fallback}/{n}")
    print("\n".join(misses))


if __name__ == "__main__":
    model = os.getenv("BANKLENS_OLLAMA_MODEL", "llama3.2:3b")
    evaluate("RULES", RuleBasedBackend())
    evaluate("BEFORE", WithoutDefinitions(model=model))
    evaluate("AFTER", WithDefinitions(model=model))
