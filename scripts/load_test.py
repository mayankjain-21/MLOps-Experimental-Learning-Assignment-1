"""Send randomised prediction traffic to the API (for monitoring demos).

Usage:
    python scripts/load_test.py --url http://localhost:8000 -n 200
"""
import argparse
import random
import time

import requests


def random_patient() -> dict:
    return {
        "age": random.randint(30, 77), "sex": random.randint(0, 1),
        "cp": random.randint(1, 4), "trestbps": random.randint(95, 190),
        "chol": random.randint(130, 400), "fbs": random.randint(0, 1),
        "restecg": random.randint(0, 2), "thalach": random.randint(80, 200),
        "exang": random.randint(0, 1), "oldpeak": round(random.uniform(0, 5), 1),
        "slope": random.randint(1, 3), "ca": random.randint(0, 3),
        "thal": random.choice([3, 6, 7]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--delay", type=float, default=0.05)
    ap.add_argument("--invalid-rate", type=float, default=0.05,
                    help="fraction of deliberately invalid requests")
    args = ap.parse_args()

    stats = {}
    for _ in range(args.n):
        body = random_patient()
        if random.random() < args.invalid_rate:
            body["age"] = -1
        r = requests.post(f"{args.url}/predict", json=body, timeout=10)
        stats[r.status_code] = stats.get(r.status_code, 0) + 1
        time.sleep(args.delay)
    print("status code counts:", stats)
