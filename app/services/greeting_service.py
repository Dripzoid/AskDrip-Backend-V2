import random
import re

GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hi askdrip",
    "hello askdrip",
    "hey askdrip",
    "good morning",
    "good afternoon",
    "good evening",
    "yo",
    "sup",
    "what's up",
    "whats up",
    "hola",
    "greetings",
    "askdrip",
    "hi there",
    "hello there",
    "hey there",
    "hii",
    "helloo",
}

_GREETING_PATTERN = re.compile(
    r"^(?:" + "|".join(re.escape(g) for g in sorted(GREETINGS, key=len, reverse=True)) + r")[\s!.,?]*$",
    re.IGNORECASE,
)

_LEAD_GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|hey|yo|sup|hola|greetings|hii|helloo)\b[\s,!.]*(?:there|askdrip)?[\s,!.]*$",
    re.IGNORECASE,
)

GREETING_RESPONSES = [
    "Hey! I'm AskDrip. Need an outfit recommendation or styling tip today?",
    "Welcome to AskDrip! Tell me your style, occasion, or vibe and I'll help you build the perfect fit.",
    "Hey there! Ask me about streetwear, outfits, fashion trends, or Dripzoid products.",
    "Hi! Looking for outfit inspiration? AskDrip has you covered.",
    "Welcome back! Let's build your next drip-worthy outfit.",
    "Hey! From casual college looks to streetwear fits, I'm here to help.",
    "What's up! Tell me what you're wearing or where you're going, and I'll suggest an outfit.",
    "Hello! Need help matching colors, sneakers, cargos, or oversized tees?",
    "Yo! Ready to upgrade your style? Ask away.",
    "Hey fashion enthusiast! What kind of look are you going for today?",
]


def is_greeting(prompt: str) -> bool:
    """
    Detect standalone greetings using whole-phrase/word-boundary matching.
    Prevents substring false positives like 'white shirt' or 'black chinos'.
    """
    cleaned = prompt.strip().lower()
    if not cleaned:
        return False

    if cleaned in GREETINGS:
        return True

    if _GREETING_PATTERN.match(cleaned) or _LEAD_GREETING_PATTERN.match(cleaned):
        return True

    return False


def get_greeting_response() -> str:
    return random.choice(GREETING_RESPONSES)
