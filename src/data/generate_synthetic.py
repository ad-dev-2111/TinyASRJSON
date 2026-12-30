"""Synthetic inline-tagged utterance generator for TinyASRJSON (LLD 01).

Pure Python stdlib module providing:
- ``TemplateGenerator``: deterministic offline backend covering 6 domains and
  all 12 universal tags (with Indian + international entities).
- ``OpenAICompatibleLLMGenerator``: optional HTTP backend configured via
  ``LLM_API_KEY``, ``LLM_BASE_URL``, and ``LLM_MODEL`` environment variables.

Every generated utterance is validated with ``validate_tagged_text``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.common.tags import UNIVERSAL_TAG_NAMES, normalize_tag_whitespace
from src.data.validate_tags import validate_tagged_text

DEFAULT_DOMAINS: tuple[str, ...] = (
    "healthcare",
    "banking",
    "food_delivery",
    "travel",
    "reminders",
    "customer_support",
)

# ---------------------------------------------------------------------------
# Slot pools (Indian + international)
# ---------------------------------------------------------------------------

_FIRST_NAMES: tuple[str, ...] = (
    "Rahul", "Priya", "Ananya", "Arjun", "Kavita", "Vikram", "Neha", "Rohan",
    "Sneha", "Amit", "Meera", "Rajesh", "Sunita", "Kabir", "Divya", "Karan",
    "Pooja", "Siddharth", "Nikhil", "Aditi", "Varun", "Ishita", "Deepak",
    "Ritu", "Suresh", "Lakshmi", "Farhan", "Ayesha", "Sarah", "Michael",
    "Elena", "David", "Hannah", "Thomas", "Fatima", "Omar", "Liam", "Maya",
    "Noah", "Sophia", "Daniel", "Grace", "Kenji", "Mei",
)

_LAST_NAMES: tuple[str, ...] = (
    "Sharma", "Nair", "Iyer", "Patel", "Rao", "Mehta", "Kulkarni", "Deshmukh",
    "Reddy", "Joshi", "Krishnan", "Gupta", "Bose", "Malhotra", "Verma",
    "Singh", "Chopra", "Bansal", "Menon", "Pillai", "Chatterjee", "Kapoor",
    "Jenkins", "Chen", "Rodriguez", "Kim", "Williams", "Brown", "Khan",
    "Farooq", "Tanaka", "Sato", "Garcia", "Miller",
)

_TITLES: tuple[str, ...] = ("Dr.", "Prof.", "Mr.", "Ms.")

_ORGS_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "healthcare": (
        "Apollo Clinic", "City Hospital", "Fortis Healthcare", "Max Hospital",
        "Tata 1mg", "Manipal Hospital", "AIIMS", "Mayo Clinic",
        "Narayana Health", "Medanta", "Aster Clinic", "Mount Sinai",
    ),
    "banking": (
        "HDFC Bank", "ICICI Bank", "State Bank of India", "Axis Bank",
        "Kotak Mahindra Bank", "Yes Bank", "Razorpay", "Paytm Payments Bank",
        "Chase Bank", "Citibank", "HSBC", "Barclays", "Stripe",
    ),
    "food_delivery": (
        "Swiggy", "Zomato", "Dominos", "Haldirams", "Saravana Bhavan",
        "MTR", "Burger King", "Starbucks", "DoorDash", "Uber Eats",
        "Biryani Blues", "Chai Point", "FreshMenu", "Pizza Hut",
    ),
    "travel": (
        "IndiGo", "Air India", "Vistara", "SpiceJet", "MakeMyTrip",
        "IRCTC", "Uber", "Ola", "Taj Hotels", "Marriott",
        "Delta Air Lines", "Singapore Airlines", "Emirates", "Booking.com",
    ),
    "reminders": (
        "Google Calendar", "Acme Corp", "Infosys", "TCS", "Wipro",
        "Freshworks", "Zoho", "Apex Solutions", "Sunrise Academy",
        "Metro Gym", "Greenleaf Dental", "Northstar Labs",
    ),
    "customer_support": (
        "Amazon", "Flipkart", "Reliance Digital", "Croma", "Airtel",
        "JioFiber", "Apple Support", "Dell Care", "Blue Dart", "Delhivery",
        "Urban Company", "Acme Corp", "FedEx", "DHL",
    ),
}

_LOCS: tuple[str, ...] = (
    "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Chennai", "Kolkata",
    "Jaipur", "Ahmedabad", "Kochi", "Chandigarh", "Lucknow", "Indore", "Goa",
    "Indiranagar", "Koramangala", "Bandra West", "Andheri East", "Whitefield",
    "Connaught Place", "MG Road", "Jayanagar", "Salt Lake", "Hitec City",
    "London", "New York", "Singapore", "San Francisco", "Toronto", "Dubai",
    "Tokyo", "Sydney", "Berlin", "Paris",
)

_DATES: tuple[str, ...] = (
    "today", "tomorrow", "yesterday", "next Monday", "next Tuesday",
    "next Wednesday", "next Thursday", "next Friday", "this Saturday",
    "this Sunday", "15th January", "22nd March", "3rd May", "10th April",
    "18th August", "25th December", "1st February", "14th June",
    "2nd October", "9th November", "every Monday", "the 1st of next month",
    "the 15th of this month", "2027-01-20", "2027-03-14", "2026-12-31",
)

_TIMES: tuple[str, ...] = (
    "8 am", "9:30 AM", "10 o'clock", "10:15 AM", "11:45 AM", "noon",
    "1:30 PM", "2:00 PM", "3:15 PM", "4 pm", "5 pm", "6:30 PM", "7:00 PM",
    "8:45 PM", "9:15 PM", "10 pm", "midnight", "quarter past four",
    "half past seven", "6 in the evening", "8 in the morning",
)

_MONEY_UNITS: tuple[tuple[str, str], ...] = (
    ("rupees", "post"),
    ("INR", "post"),
    ("Rs.", "pre"),
    ("dollars", "post"),
    ("$", "pre"),
    ("euros", "post"),
    ("pounds", "post"),
)

_ITEMS_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "healthcare": (
        "paracetamol tablets", "blood test report", "prescription",
        "MRI scan", "dental checkup", "vaccination dose", "vitamin D capsules",
        "ECG report", "consultation slip", "health checkup package",
        "cough syrup", "insulin pens", "eye exam",
    ),
    "banking": (
        "debit card", "credit card", "checkbook", "bank statement",
        "fixed deposit", "loan EMI", "savings account", "forex card",
        "monthly installment", "cheque", "KYC document", "FASTag balance",
    ),
    "food_delivery": (
        "masala dosa", "paneer butter masala", "chicken biryani",
        "cold coffee", "margherita pizza", "veg thali", "garlic naan",
        "filter coffee", "idli sambar", "butter chicken", "chole bhature",
        "samosa platter", "chocolate brownie", "iced latte", "pasta bowl",
    ),
    "travel": (
        "flight ticket", "train ticket", "boarding pass", "cab", "hotel room",
        "airport shuttle", "round trip ticket", "passport", "visa application",
        "luggage tag", "metro card", "suite booking", "economy ticket",
    ),
    "reminders": (
        "electricity bill", "rent invoice", "project deck", "water filter",
        "dentist form", "birthday gift", "grocery list", "library book",
        "insurance policy", "meeting notes", "gym membership", "tax filing",
    ),
    "customer_support": (
        "wireless headphones", "laptop charger", "bluetooth speaker",
        "order invoice", "warranty card", "router", "smartwatch",
        "parcel", "refund receipt", "replacement battery", "phone screen",
        "mechanical keyboard", "washing machine",
    ),
}

_ACTIONS_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "healthcare": (
        "book", "schedule", "reschedule", "cancel", "confirm", "send",
        "pick up", "collect", "email", "verify", "renew", "share",
    ),
    "banking": (
        "transfer", "pay", "deposit", "approve", "verify", "cancel",
        "block", "activate", "download", "send", "update", "renew",
    ),
    "food_delivery": (
        "order", "deliver", "cancel", "track", "prepare", "send",
        "pack", "pick up", "refund", "repeat", "add",
    ),
    "travel": (
        "book", "cancel", "reschedule", "confirm", "upgrade", "check in",
        "send", "email", "reserve", "modify", "verify", "pick up",
    ),
    "reminders": (
        "remind", "pay", "call", "email", "submit", "send", "review",
        "schedule", "buy", "renew", "finish", "upload",
    ),
    "customer_support": (
        "refund", "replace", "track", "cancel", "escalate", "verify",
        "ship", "email", "call", "send", "activate", "return",
    ),
}

_MISC_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "healthcare": (
        "fasting required", "urgent", "follow-up visit", "senior citizen",
        "OPD token 14", "lab ID 4092", "cashless claim", "teleconsultation",
    ),
    "banking": (
        "NEFT", "IMPS", "UPI", "OTP", "auto-debit", "urgent", "verified KYC",
        "priority account", "zero balance", "reference 7741",
    ),
    "food_delivery": (
        "extra spicy", "no onions", "gluten free", "vegetarian",
        "contactless delivery", "express delivery", "Jain preparation",
        "extra cutlery", "less sugar",
    ),
    "travel": (
        "window seat", "aisle seat", "economy class", "business class",
        "flight AI 202", "flight 6E 514", "early check-in", "PNR K9P4X2",
        "non-stop", "refundable fare",
    ),
    "reminders": (
        "high priority", "VIP", "urgent", "recurring", "before lunch",
        "team sync", "quarterly review", "family dinner",
    ),
    "customer_support": (
        "VIP", "urgent", "warranty claim", "order 98421", "ticket 5531",
        "express shipping", "cod payment", "broken seal", "priority support",
    ),
}

_EMAIL_DOMAINS: tuple[str, ...] = (
    "gmail.com", "outlook.com", "yahoo.com", "apollo.in", "hdfcbank.com",
    "acme.co", "company.org", "example.com", "workmail.in", "fastmail.com",
)

_LEAD_INS: tuple[str, ...] = (
    "", "", "", "Hey, ", "Please ", "Can you ", "Kindly ", "Could you ",
    "Remember to ", "Hi, please ", "I need to ", "Just a note to ",
)

_ENDINGS: tuple[str, ...] = (".", ".", ".", "!", "?", "")


def _tag(name: str, value: str) -> str:
    return f"[{name}] {value} [/{name}]"


def _random_person(rng: random.Random, *, doctor_bias: bool = False) -> str:
    first = rng.choice(_FIRST_NAMES)
    if doctor_bias and rng.random() < 0.7:
        return f"Dr. {rng.choice(_LAST_NAMES)}"
    if rng.random() < 0.15:
        return f"{rng.choice(_TITLES)} {first} {rng.choice(_LAST_NAMES)}"
    if rng.random() < 0.65:
        return f"{first} {rng.choice(_LAST_NAMES)}"
    return first


def _random_phone(rng: random.Random) -> str:
    style = rng.randrange(4)
    if style == 0:
        return f"{rng.choice(('9', '8', '7'))}{rng.randint(100000000, 999999999)}"
    if style == 1:
        return f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    if style == 2:
        return f"555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    return f"+1 {rng.randint(200, 989)} {rng.randint(200, 989)} {rng.randint(1000, 9999)}"


def _random_email(rng: random.Random) -> str:
    """Generate spoken ASR-style email text (no '@' or '.' that become <unk>)."""
    first = rng.choice(_FIRST_NAMES).lower()
    last = rng.choice(_LAST_NAMES).lower()
    dom_spoken = rng.choice(_EMAIL_DOMAINS).replace(".", " dot ")
    if rng.random() < 0.25:
        role = rng.choice(("support", "billing", "care", "info", "help"))
        return f"{role} at {dom_spoken}"
    suffix = f" {rng.randint(1, 99)}" if rng.random() < 0.3 else ""
    style = rng.randrange(3)
    if style == 0:
        return f"{first}{suffix} at {dom_spoken}"
    if style == 1:
        return f"{first} dot {last}{suffix} at {dom_spoken}"
    return f"{first} {last}{suffix} at {dom_spoken}"


def _random_money(rng: random.Random) -> str:
    style = rng.randrange(5)
    if style == 0:
        amt = rng.choice((150, 250, 499, 500, 750, 899, 1200, 1500, 2500, 4500, 15000, 45000))
        return f"{amt} rupees"
    if style == 1:
        lakh_amt: int | float = rng.choice((1, 2, 3, 5, 1.5, 2.5, 3.5, 10, 12))
        return f"{lakh_amt} lakh rupees"
    if style == 2:
        amt = rng.randint(10, 950)
        return f"{amt} {rng.choice(('rupees', 'dollars', 'euros', 'pounds', 'INR'))}"
    if style == 3:
        amt = rng.choice((100, 250, 500, 1000, 2200, 12500))
        return f"Rs. {amt}"
    amt = rng.choice((25, 45, 79, 120, 350, 999, 1500))
    return f"${amt}"


def _random_num(rng: random.Random) -> str:
    return str(rng.choice((1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 24, 30, 42, 50, 100, 500)))


def _make_slots(domain: str, rng: random.Random) -> dict[str, str]:
    return {
        "PER": _random_person(rng, doctor_bias=(domain == "healthcare")),
        "ORG": rng.choice(_ORGS_BY_DOMAIN[domain]),
        "LOC": rng.choice(_LOCS),
        "DATE": rng.choice(_DATES),
        "TIME": rng.choice(_TIMES),
        "MONEY": _random_money(rng),
        "NUM": _random_num(rng),
        "PHONE": _random_phone(rng),
        "EMAIL": _random_email(rng),
        "ITEM": rng.choice(_ITEMS_BY_DOMAIN[domain]),
        "ACTION": rng.choice(_ACTIONS_BY_DOMAIN[domain]),
        "MISC": rng.choice(_MISC_BY_DOMAIN[domain]),
    }


_DOMAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "healthcare": (
        "{action} my appointment with {per} at {org} in {loc} on {date} at {time}",
        "I paid {money} for {num} {item} at {org}, {misc}",
        "Call {org} on {phone} to {action} my {item} for {date}",
        "Send the {item} to {email} before {time} on {date}",
        "{per} asked me to {action} {num} {item} in {loc} ({misc})",
        "My consultation with {per} at {org} costs {money} on {date} at {time}",
        "Can we {action} the {item} at {org} in {loc} and text {phone}",
        "Forward the {item} from {org} to {per} at {email}",
    ),
    "banking": (
        "{action} {money} to {per} at {org} before {time} on {date}",
        "I need to {action} my {item} with {org} in {loc}, ref {misc}",
        "Call {org} at {phone} to {action} the {money} {misc} transfer",
        "Email the {item} for account {num} to {email} by {date}",
        "Did {org} {action} the {money} payment for {per} on {date}",
        "Set up {num} {item} payments of {money} via {misc} at {org}",
        "Please {action} my {item} in {loc} and confirm via {phone}",
        "Send {per} {money} from {org} by {time} ({misc})",
    ),
    "food_delivery": (
        "{action} {num} {item} from {org} in {loc} for {money} ({misc})",
        "{action} my {item} from {org} by {time} on {date}",
        "Tell {per} at {phone} to {action} {num} {item} with {misc}",
        "Send the {org} receipt for {money} to {email}",
        "We want to {action} {num} {item} in {loc} from {org} around {time}",
        "Please {action} my {item} order worth {money}, note {misc}",
        "{per} ordered {num} {item} from {org} on {date} at {time}",
        "Refund {money} for {item} from {org} and email {email}",
    ),
    "travel": (
        "{action} {num} {item} on {org} to {loc} for {date} at {time}",
        "My {org} {item} costs {money} with {misc} from {loc}",
        "Email the {item} for {per} to {email} before {date}",
        "Call {per} at {phone} to {action} the {org} {item} ({misc})",
        "{action} my {org} booking in {loc} on {date} for {money}",
        "We need {num} {item} to {loc} on {date} at {time}, {misc}",
        "Check with {org} on {phone} about {per} and the {item}",
        "Please {action} a {misc} {item} in {loc} under {money}",
    ),
    "reminders": (
        "{action} me to {action_verb} {per} on {date} at {time}",
        "Do not forget to {action} the {item} worth {money} by {date}",
        "Call {per} on {phone} about the {item} at {org} in {loc}",
        "Send the {item} to {email} before {time}, marked {misc}",
        "{action} {num} copies of the {item} for {org} by {date}",
        "Meet {per} at {org} in {loc} on {date} at {time} ({misc})",
        "Pay {money} for the {item} on {date} via {org}",
        "Follow up with {per} at {email} or {phone} on {date}",
    ),
    "customer_support": (
        "{action} my {org} {item} worth {money}, marked {misc}",
        "Call {phone} to {action} {num} {item} delivered to {loc}",
        "Email the {item} details for {per} to {email} by {date}",
        "I want to {action} my {item} from {org} bought on {date} for {money}",
        "Reach {per} at {org} in {loc} on {phone} about {misc}",
        "Please {action} {num} {item} before {time} on {date}",
        "My ticket with {org} for {item} ({misc}) needs a {money} update",
        "Send confirmation to {email} after you {action} the {item} at {time}",
    ),
}


class UtteranceGenerator(ABC):
    """Abstract pluggable backend for synthetic tagged utterance generation."""

    @abstractmethod
    def generate_one(self, domain: str, rng: random.Random) -> str:
        """Generate a single inline-tagged utterance for ``domain``."""


class TemplateGenerator(UtteranceGenerator):
    """Deterministic seeded template generator across domains and all 12 tags."""

    def generate_one(self, domain: str, rng: random.Random) -> str:
        if domain not in _DOMAIN_TEMPLATES:
            raise ValueError(
                f"Unsupported domain {domain!r}. Choose from {sorted(_DOMAIN_TEMPLATES)}"
            )
        slots = _make_slots(domain, rng)
        template = rng.choice(_DOMAIN_TEMPLATES[domain])
        tagged_slots = {k.lower(): _tag(k, v) for k, v in slots.items()}
        if "{action_verb}" in template:
            verb = rng.choice(("call", "email", "pay", "meet", "update", "confirm", "ping"))
            tagged_slots["action_verb"] = _tag("ACTION", verb)
            tagged_slots["action"] = _tag("ACTION", "remind")

        body = template.format(**tagged_slots)
        # Optionally apply a natural conversational lead-in (keep casing sane).
        lead = rng.choice(_LEAD_INS)
        if lead and body.startswith(
            ("[PER]", "I ", "We ", "My ", "Did ", "Can ", "Please ", "Do not ")
        ):
            lead = ""
        ending = rng.choice(_ENDINGS)
        if lead:
            if body and body[0].isupper():
                body = body[0].lower() + body[1:]
            text = f"{lead}{body}{ending}"
        else:
            if body and body[0].islower():
                body = body[0].upper() + body[1:]
            text = f"{body}{ending}"

        return normalize_tag_whitespace(text)


class OpenAICompatibleLLMGenerator(UtteranceGenerator):
    """Optional HTTP generator backend compatible with OpenAI chat completions."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 30,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.base_url = (
            base_url
            if base_url is not None
            else os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = (
            model if model is not None else os.environ.get("LLM_MODEL", "gpt-4o-mini")
        )
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def generate_one(self, domain: str, rng: random.Random) -> str:
        if not self.api_key:
            raise RuntimeError(
                "LLM_API_KEY environment variable is required for OpenAICompatibleLLMGenerator"
            )
        tag_list = ", ".join(UNIVERSAL_TAG_NAMES)
        prompt = (
            f"Generate ONE realistic conversational ASR utterance in the '{domain}' domain "
            f"(seed hint {rng.randint(1, 10**6)}). Include natural Indian or international "
            f"entities wrapped inline using ONLY these tags: {tag_list}. "
            "Use format `[TAG] span [/TAG]` with single spaces outside tags except before "
            "closing punctuation. Return ONLY the single tagged utterance, no quotes or extra text."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You output a single inline-tagged ASR utterance."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.9,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LLM generation request failed: {exc}") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response schema: {exc}") from exc
        return str(content).strip()


def generate_dataset(
    generator: UtteranceGenerator,
    count: int,
    seed: int = 42,
    domains: Sequence[str] | None = None,
    valid_ratio: float = 0.05,
    max_attempts: int | None = None,
    deduplicate: bool = True,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Generate and validate ``count`` tagged utterances with deterministic splits."""
    if count < 0:
        raise ValueError("count must be >= 0")
    if not (0.0 <= valid_ratio <= 1.0):
        raise ValueError("valid_ratio must be between 0.0 and 1.0")

    active_domains = list(domains) if domains else list(DEFAULT_DOMAINS)
    if not active_domains:
        raise ValueError("At least one domain must be specified")

    rng = random.Random(seed)
    attempt_limit = max_attempts if max_attempts is not None else max(count * 5, 50)

    records: list[dict[str, object]] = []
    seen_texts: set[str] = set()
    rejected = 0
    duplicates_skipped = 0
    attempts = 0
    domain_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()

    while len(records) < count and attempts < attempt_limit:
        domain = active_domains[attempts % len(active_domains)]
        attempts += 1
        raw_tagged = generator.generate_one(domain, rng)
        res = validate_tagged_text(raw_tagged, check_whitespace=True)
        if not res.valid:
            rejected += 1
            for err in res.errors:
                rejection_reasons[err.split(" at index ")[0]] += 1
            continue

        if deduplicate and raw_tagged in seen_texts:
            duplicates_skipped += 1
            continue
        seen_texts.add(raw_tagged)

        idx = len(records) + 1
        records.append(
            {
                "id": f"synth_{idx:06d}",
                "domain": domain,
                "text": raw_tagged,
                "clean_text": res.clean_text,
                "spans": [[t, s] for t, s in res.spans],
                "split": "train",
            }
        )
        domain_counts[domain] += 1
        for tag_name, _ in res.spans:
            tag_counts[tag_name] += 1

    # Deterministic train/valid split assignment.
    n_records = len(records)
    n_valid = round(n_records * valid_ratio)
    if n_valid == 0 and valid_ratio > 0 and n_records >= 2:
        n_valid = 1
    if n_valid >= n_records > 0 and valid_ratio < 1.0:
        n_valid = n_records - 1

    indices = list(range(n_records))
    split_rng = random.Random(seed + 10_003)
    split_rng.shuffle(indices)
    valid_indices = set(indices[:n_valid])

    split_counts: Counter[str] = Counter()
    for i, rec in enumerate(records):
        split = "valid" if i in valid_indices else "train"
        rec["split"] = split
        split_counts[split] += 1

    summary: dict[str, object] = {
        "requested": count,
        "accepted": len(records),
        "rejected": rejected,
        "duplicates_skipped": duplicates_skipped,
        "attempts": attempts,
        "seed": seed,
        "domains": dict(sorted(domain_counts.items())),
        "splits": dict(sorted(split_counts.items())),
        "tag_counts": dict(sorted(tag_counts.items())),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
    }
    return records, summary


def write_jsonl(records: Sequence[dict[str, object]], output_path: Path) -> None:
    """Write JSONL records cleanly, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.data.generate_synthetic",
        description="Generate validated inline-tagged synthetic ASR utterances (LLD 01).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL path (e.g. tinyasr_work/data/raw_synthetic/metadata.jsonl).",
    )
    parser.add_argument("--count", type=int, default=100, help="Number of utterances to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--backend",
        choices=("template", "llm"),
        default="template",
        help="Generation backend (default: template).",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help=f"Optional subset of domains. Default: {', '.join(DEFAULT_DOMAINS)}",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.05,
        help="Fraction of records assigned to valid split (default: 0.05).",
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional path to write summary JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.backend == "template":
        generator: UtteranceGenerator = TemplateGenerator()
    else:
        generator = OpenAICompatibleLLMGenerator()

    try:
        records, summary = generate_dataset(
            generator=generator,
            count=args.count,
            seed=args.seed,
            domains=args.domains,
            valid_ratio=args.valid_ratio,
        )
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    output_path = Path(args.output)
    write_jsonl(records, output_path)
    summary["output"] = str(output_path)

    if args.summary_out:
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
