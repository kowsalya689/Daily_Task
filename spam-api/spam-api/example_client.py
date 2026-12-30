"""Example: call the running API from Python.   Usage: python example_client.py [base_url]"""
import sys

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

messages = [
    "WINNER!! You have won a free prize. Call 09061701461 now to claim.",
    "Are we still meeting for lunch today?",
    "URGENT! Your mobile number has won 2000 pounds. Text CLAIM to 81010",
]

response = requests.post(f"{BASE}/predict/batch", json={"texts": messages}, timeout=10)
response.raise_for_status()
for text, result in zip(messages, response.json()):
    print(f"{result['label']:4s} {result['spam_probability']:.0%}  {text[:55]}")
