"""Reproducible 50-schema threshold tuning benchmark for LLD 03."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.binder.embedder import Int8StaticEmbedder
from src.binder.extractor import (
    DEFAULT_FALLBACK_THRESHOLD,
    DEFAULT_THRESHOLD,
    VoiceSchemaExtractor,
)
from src.binder.schema_flatten import flatten_schema

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.18, 0.22, 0.25, 0.28, 0.32, 0.36, 0.40)
DEFAULT_FALLBACK_GRID: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55)


@dataclass(frozen=True)
class SchemaBenchmarkCase:
    case_id: str
    domain: str
    tagged_transcript: str
    schema: dict[str, Any]
    expected: dict[str, Any]


def _case(
    idx: int,
    domain: str,
    transcript: str,
    properties: dict[str, Any],
    expected: dict[str, Any],
) -> SchemaBenchmarkCase:
    return SchemaBenchmarkCase(
        case_id=f"{domain}_{idx:02d}",
        domain=domain,
        tagged_transcript=transcript,
        schema={"type": "object", "properties": properties},
        expected=expected,
    )


def build_50_schema_dev_set() -> list[SchemaBenchmarkCase]:
    """Return 50 diverse schema-binding cases across 9+ domains."""
    cases: list[SchemaBenchmarkCase] = [
        # --- Healthcare (6) ---
        _case(
            1,
            "healthcare",
            "Book an appointment for [PER] Priya Mehta [/PER] with doctor [PER] Dr. Verma [/PER] on [DATE] next Monday [/DATE] at [TIME] 10 AM [/TIME].",
            {
                "patient_name": {"type": "string", "description": "Name of the patient booking the appointment"},
                "doctor_name": {"type": "string", "description": "Doctor or physician name"},
                "date": {"type": "string", "format": "date", "description": "Appointment date"},
                "time": {"type": "string", "format": "time", "description": "Appointment time"},
            },
            {"patient_name": "Priya Mehta", "doctor_name": "Dr. Verma", "date": "next Monday", "time": "10 AM"},
        ),
        _case(
            2,
            "healthcare",
            "Order [ITEM] paracetamol [/ITEM] and [ITEM] vitamin D [/ITEM] from [ORG] Apollo Pharmacy [/ORG] for [MONEY] 320 rupees [/MONEY].",
            {
                "medications": {"type": "array", "items": {"type": "string"}, "description": "Medicine items to order"},
                "pharmacy": {"type": "string", "description": "Pharmacy organization name"},
                "total_cost": {"type": "number", "description": "Total payment cost"},
            },
            {"medications": ["paracetamol", "vitamin D"], "pharmacy": "Apollo Pharmacy", "total_cost": 320.0},
        ),
        _case(
            3,
            "healthcare",
            "Patient [PER] Rohan Kapoor [/PER] phone [PHONE] 9876543210 [/PHONE] needs blood test at [LOC] Indiranagar [/LOC].",
            {
                "patient": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Patient full name"},
                        "phone": {"type": "string", "format": "phone", "description": "Patient contact phone"},
                    },
                },
                "clinic_location": {"type": "string", "description": "Clinic area or location"},
            },
            {"patient": {"name": "Rohan Kapoor", "phone": "9876543210"}, "clinic_location": "Indiranagar"},
        ),
        _case(
            4,
            "healthcare",
            "Take [NUM] two [/NUM] tablets of [ITEM] amoxicillin [/ITEM] after dinner daily.",
            {
                "dosage_count": {"type": "integer", "description": "Number of tablets per dose"},
                "medicine": {"type": "string", "description": "Prescribed medicine name"},
                "notes": {"type": "string", "description": "Optional allergy notes"},
            },
            {"dosage_count": 2, "medicine": "amoxicillin", "notes": None},
        ),
        _case(
            5,
            "healthcare",
            "[ACTION] Cancel [/ACTION] my dental checkup scheduled for [DATE] Friday [/DATE] at [TIME] 4 PM [/TIME].",
            {
                "confirmed": {"type": "boolean", "description": "Whether appointment is confirmed or cancelled"},
                "visit_date": {"type": "string", "format": "date", "description": "Scheduled visit date"},
                "visit_time": {"type": "string", "format": "time", "description": "Scheduled visit time"},
            },
            {"confirmed": False, "visit_date": "Friday", "visit_time": "4 PM"},
        ),
        _case(
            6,
            "healthcare",
            "Send lab report for [PER] Meera Iyer [/PER] to [EMAIL] meera dot iyer at gmail dot com [/EMAIL].",
            {
                "recipient_name": {"type": "string", "description": "Patient or recipient name"},
                "recipient_email": {"type": "string", "format": "email", "description": "Email address for lab report"},
            },
            {"recipient_name": "Meera Iyer", "recipient_email": "meera dot iyer at gmail dot com"},
        ),
        # --- Banking (6) ---
        _case(
            7,
            "banking",
            "Transfer [MONEY] one lakh fifty thousand [/MONEY] to [PER] Rahul Sharma [/PER] from [ORG] HDFC Bank [/ORG].",
            {
                "amount": {"type": "number", "description": "Amount of money to transfer"},
                "recipient": {"type": "string", "description": "Recipient person name"},
                "bank_name": {"type": "string", "description": "Source bank name"},
            },
            {"amount": 150000.0, "recipient": "Rahul Sharma", "bank_name": "HDFC Bank"},
        ),
        _case(
            8,
            "banking",
            "Pay [MONEY] two thousand rupees [/MONEY] via UPI to [PHONE] 9820112345 [/PHONE] today.",
            {
                "payment_amount": {"type": "integer", "description": "Payment amount in rupees"},
                "phone": {"type": "string", "format": "phone", "description": "Recipient phone number"},
                "method": {"type": "string", "enum": ["upi", "card", "neft"], "description": "Payment method"},
            },
            {"payment_amount": 2000, "phone": "9820112345", "method": "upi"},
        ),
        _case(
            9,
            "banking",
            "Set auto pay limit to [MONEY] 50,000 [/MONEY] starting [DATE] 1st July [/DATE].",
            {
                "limit_amount": {"type": "number", "description": "Maximum auto pay amount limit"},
                "start_date": {"type": "string", "format": "date", "description": "Effective start date"},
            },
            {"limit_amount": 50000.0, "start_date": "1st July"},
        ),
        _case(
            10,
            "banking",
            "Request home loan of [MONEY] 3.5 crore [/MONEY] for [NUM] twenty [/NUM] years.",
            {
                "loan_amount": {"type": "number", "description": "Requested loan principal amount"},
                "tenure_years": {"type": "integer", "description": "Loan repayment tenure in years"},
            },
            {"loan_amount": 35000000.0, "tenure_years": 20},
        ),
        _case(
            11,
            "banking",
            "Yes [ACTION] confirm [/ACTION] the wire transfer of [MONEY] $500.50 [/MONEY] to [ORG] Chase [/ORG].",
            {
                "approve": {"type": "boolean", "description": "Approve or confirm the transfer"},
                "amount": {"type": "number", "description": "Wire transfer amount"},
                "destination_bank": {"type": "string", "description": "Destination bank organization"},
            },
            {"approve": True, "amount": 500.5, "destination_bank": "Chase"},
        ),
        _case(
            12,
            "banking",
            "Email monthly bank statement to [EMAIL] amit at bankmail dot com [/EMAIL] for [NUM] 3 [/NUM] months.",
            {
                "email": {"type": "string", "format": "email", "description": "Customer email address"},
                "months": {"type": "integer", "description": "Number of statement months"},
            },
            {"email": "amit at bankmail dot com", "months": 3},
        ),
        # --- Food Delivery (6) ---
        _case(
            13,
            "food_delivery",
            "Order [ITEM] masala dosa [/ITEM] and [ITEM] filter coffee [/ITEM] from [ORG] MTR [/ORG] to [LOC] Koramangala [/LOC].",
            {
                "items": {"type": "array", "items": {"type": "string"}, "description": "Food dishes ordered"},
                "restaurant": {"type": "string", "description": "Restaurant name"},
                "delivery_address": {"type": "string", "description": "Delivery neighborhood or address"},
            },
            {"items": ["masala dosa", "filter coffee"], "restaurant": "MTR", "delivery_address": "Koramangala"},
        ),
        _case(
            14,
            "food_delivery",
            "Deliver [NUM] 2 [/NUM] [ITEM] margherita pizza [/ITEM] by [TIME] 8:30 PM [/TIME] costing [MONEY] 799 rupees [/MONEY].",
            {
                "quantity": {"type": "integer", "description": "Number of food items"},
                "dish": {"type": "string", "description": "Dish or pizza name"},
                "eta_time": {"type": "string", "format": "time", "description": "Requested delivery time"},
                "price": {"type": "number", "description": "Order total price"},
            },
            {"quantity": 2, "dish": "margherita pizza", "eta_time": "8:30 PM", "price": 799.0},
        ),
        _case(
            15,
            "food_delivery",
            "Add [ITEM] garlic bread [/ITEM] with tip [MONEY] 50 [/MONEY] and call [PHONE] 9988776655 [/PHONE].",
            {
                "side_item": {"type": "string", "description": "Additional food item"},
                "tip_amount": {"type": "number", "description": "Driver tip amount"},
                "contact_phone": {"type": "string", "format": "phone", "description": "Customer phone number"},
            },
            {"side_item": "garlic bread", "tip_amount": 50.0, "contact_phone": "9988776655"},
        ),
        _case(
            16,
            "food_delivery",
            "Repeat my order from [ORG] Dominos [/ORG] delivered to [LOC] Bandra West [/LOC] for [PER] Kabir [/PER].",
            {
                "vendor": {"type": "string", "description": "Restaurant vendor name"},
                "address": {"type": "string", "description": "Delivery location"},
                "customer_name": {"type": "string", "description": "Customer name"},
            },
            {"vendor": "Dominos", "address": "Bandra West", "customer_name": "Kabir"},
        ),
        _case(
            17,
            "food_delivery",
            "Send [ITEM] biryani [/ITEM] and [ITEM] gulab jamun [/ITEM] and [ITEM] raita [/ITEM] urgently.",
            {
                "order_items": {"type": "array", "items": {"type": "string"}, "description": "List of food items"},
                "priority": {"type": "string", "enum": ["urgent", "normal", "scheduled"], "description": "Delivery speed"},
            },
            {"order_items": ["biryani", "gulab jamun", "raita"], "priority": "urgent"},
        ),
        _case(
            18,
            "food_delivery",
            "Cancel food order from [ORG] Swiggy [/ORG] placed at [TIME] 7 PM [/TIME].",
            {
                "active": {"type": "boolean", "description": "Whether order should stay active or cancel"},
                "platform": {"type": "string", "description": "Food delivery platform"},
                "order_time": {"type": "string", "format": "time", "description": "Time order was placed"},
            },
            {"active": False, "platform": "Swiggy", "order_time": "7 PM"},
        ),
        # --- Travel (6) ---
        _case(
            19,
            "travel",
            "Book a flight from [LOC] Mumbai [/LOC] to [LOC] Bengaluru [/LOC] on [DATE] 15th May [/DATE] for [NUM] 2 [/NUM] passengers.",
            {
                "origin": {"type": "string", "description": "Departure city origin"},
                "destination": {"type": "string", "description": "Arrival destination city"},
                "travel_date": {"type": "string", "format": "date", "description": "Departure date"},
                "passengers": {"type": "integer", "description": "Number of passengers"},
            },
            {"origin": "Mumbai", "destination": "Bengaluru", "travel_date": "15th May", "passengers": 2},
        ),
        _case(
            20,
            "travel",
            "Reserve [ORG] Taj Hotel [/ORG] in [LOC] Jaipur [/LOC] check in [DATE] Friday [/DATE] budget [MONEY] 12000 [/MONEY].",
            {
                "hotel_name": {"type": "string", "description": "Hotel name"},
                "city": {"type": "string", "description": "Destination city"},
                "checkin_date": {"type": "string", "format": "date", "description": "Hotel check-in date"},
                "max_budget": {"type": "number", "description": "Maximum room budget"},
            },
            {"hotel_name": "Taj Hotel", "city": "Jaipur", "checkin_date": "Friday", "max_budget": 12000.0},
        ),
        _case(
            21,
            "travel",
            "Book cab with [ORG] Uber [/ORG] at [TIME] 6:15 AM [/TIME] to [LOC] Delhi Airport [/LOC].",
            {
                "provider": {"type": "string", "description": "Ride hailing company"},
                "pickup_time": {"type": "string", "format": "time", "description": "Cab pickup time"},
                "dropoff": {"type": "string", "description": "Dropoff destination"},
            },
            {"provider": "Uber", "pickup_time": "6:15 AM", "dropoff": "Delhi Airport"},
        ),
        _case(
            22,
            "travel",
            "Send boarding pass for [PER] Ananya Roy [/PER] to [EMAIL] ananya at travel dot in [/EMAIL].",
            {
                "traveler": {"type": "string", "description": "Passenger full name"},
                "email": {"type": "string", "format": "email", "description": "Passenger email address"},
            },
            {"traveler": "Ananya Roy", "email": "ananya at travel dot in"},
        ),
        _case(
            23,
            "travel",
            "Reserve [NUM] 3 [/NUM] train tickets on [ORG] Rajdhani Express [/ORG] for [DATE] tomorrow [/DATE].",
            {
                "ticket_count": {"type": "integer", "description": "Number of train tickets"},
                "train_name": {"type": "string", "description": "Train service name"},
                "journey_date": {"type": "string", "format": "date", "description": "Date of travel"},
            },
            {"ticket_count": 3, "train_name": "Rajdhani Express", "journey_date": "tomorrow"},
        ),
        _case(
            24,
            "travel",
            "Yes [ACTION] confirm [/ACTION] airport pickup at [LOC] Chennai [/LOC] contact [PHONE] 9123456780 [/PHONE].",
            {
                "confirmed": {"type": "boolean", "description": "Confirm pickup reservation"},
                "airport_city": {"type": "string", "description": "Pickup airport city"},
                "driver_phone": {"type": "string", "format": "phone", "description": "Contact telephone number"},
            },
            {"confirmed": True, "airport_city": "Chennai", "driver_phone": "9123456780"},
        ),
        # --- Reminders (5) ---
        _case(
            25,
            "reminders",
            "Remind me to [ACTION] call [/ACTION] [PER] Mom [/PER] at [TIME] 9 PM [/TIME] on [DATE] Sunday [/DATE].",
            {
                "action": {"type": "string", "description": "Action to perform"},
                "person": {"type": "string", "description": "Person to contact"},
                "time": {"type": "string", "format": "time", "description": "Reminder time"},
                "date": {"type": "string", "format": "date", "description": "Reminder date"},
            },
            {"action": "call", "person": "Mom", "time": "9 PM", "date": "Sunday"},
        ),
        _case(
            26,
            "reminders",
            "Set alarm for [TIME] 6:30 AM [/TIME] [DATE] tomorrow [/DATE] to buy [ITEM] milk [/ITEM].",
            {
                "alarm_time": {"type": "string", "format": "time", "description": "Alarm clock time"},
                "alarm_date": {"type": "string", "format": "date", "description": "Alarm date"},
                "task_item": {"type": "string", "description": "Item to buy"},
            },
            {"alarm_time": "6:30 AM", "alarm_date": "tomorrow", "task_item": "milk"},
        ),
        _case(
            27,
            "reminders",
            "Remind [PER] Vikram [/PER] to pay [MONEY] 4500 rupees [/MONEY] rent on [DATE] 5th June [/DATE].",
            {
                "assignee": {"type": "string", "description": "Person being reminded"},
                "rent_amount": {"type": "number", "description": "Rent payment amount"},
                "due_date": {"type": "string", "format": "date", "description": "Payment due date"},
            },
            {"assignee": "Vikram", "rent_amount": 4500.0, "due_date": "5th June"},
        ),
        _case(
            28,
            "reminders",
            "Disable notifications for [ORG] Slack [/ORG] starting [TIME] 10 PM [/TIME].",
            {
                "enabled": {"type": "boolean", "description": "Enable or disable notifications"},
                "app_name": {"type": "string", "description": "Application or service name"},
                "start_time": {"type": "string", "format": "time", "description": "Quiet hours start time"},
            },
            {"enabled": False, "app_name": "Slack", "start_time": "10 PM"},
        ),
        _case(
            29,
            "reminders",
            "Pick up [ITEM] dry cleaning [/ITEM] and [ITEM] groceries [/ITEM] near [LOC] MG Road [/LOC].",
            {
                "errands": {"type": "array", "items": {"type": "string"}, "description": "Errand items to pick up"},
                "location": {"type": "string", "description": "Area or street location"},
            },
            {"errands": ["dry cleaning", "groceries"], "location": "MG Road"},
        ),
        # --- E-Commerce (6) ---
        _case(
            30,
            "ecommerce",
            "Buy [NUM] 1 [/NUM] [ITEM] wireless mouse [/ITEM] from [ORG] Amazon [/ORG] under [MONEY] 1500 rupees [/MONEY].",
            {
                "qty": {"type": "integer", "description": "Product quantity"},
                "product": {"type": "string", "description": "Product item name"},
                "store": {"type": "string", "description": "Shopping store name"},
                "max_price": {"type": "number", "description": "Maximum price budget"},
            },
            {"qty": 1, "product": "wireless mouse", "store": "Amazon", "max_price": 1500.0},
        ),
        _case(
            31,
            "ecommerce",
            "Return [ITEM] running shoes [/ITEM] worth [MONEY] 3200 [/MONEY] to [ORG] Flipkart [/ORG].",
            {
                "item_name": {"type": "string", "description": "Product being returned"},
                "refund_amount": {"type": "number", "description": "Expected refund value"},
                "merchant": {"type": "string", "description": "Merchant store"},
            },
            {"item_name": "running shoes", "refund_amount": 3200.0, "merchant": "Flipkart"},
        ),
        _case(
            32,
            "ecommerce",
            "Ship [ITEM] laptop bag [/ITEM] to [PER] Neha Gupta [/PER] at [LOC] Pune [/LOC] phone [PHONE] 9001122334 [/PHONE].",
            {
                "product": {"type": "string", "description": "Item to ship"},
                "shipping": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Recipient full name"},
                        "city": {"type": "string", "description": "Shipping city"},
                        "phone": {"type": "string", "format": "phone", "description": "Delivery phone number"},
                    },
                },
            },
            {"product": "laptop bag", "shipping": {"name": "Neha Gupta", "city": "Pune", "phone": "9001122334"}},
        ),
        _case(
            33,
            "ecommerce",
            "Compare [ITEM] headphones [/ITEM] and [ITEM] earbuds [/ITEM] priced around [MONEY] 2500 [/MONEY].",
            {
                "products": {"type": "array", "items": {"type": "string"}, "description": "Products to compare"},
                "target_price": {"type": "number", "description": "Target price point"},
            },
            {"products": ["headphones", "earbuds"], "target_price": 2500.0},
        ),
        _case(
            34,
            "ecommerce",
            "Email invoice for order [NUM] 88421 [/NUM] to [EMAIL] orders at shop dot co [/EMAIL].",
            {
                "order_id": {"type": "integer", "description": "Order numeric identifier"},
                "invoice_email": {"type": "string", "format": "email", "description": "Billing email address"},
            },
            {"order_id": 88421, "invoice_email": "orders at shop dot co"},
        ),
        _case(
            35,
            "ecommerce",
            "Express shipping for [ITEM] phone charger [/ITEM] arriving [DATE] Monday [/DATE].",
            {
                "tier": {"type": "string", "enum": ["express", "standard", "economy"], "description": "Shipping tier"},
                "item": {"type": "string", "description": "Item purchased"},
                "eta_date": {"type": "string", "format": "date", "description": "Expected arrival date"},
            },
            {"tier": "express", "item": "phone charger", "eta_date": "Monday"},
        ),
        # --- HR (5) ---
        _case(
            36,
            "hr",
            "Schedule interview with [PER] Arjun Nair [/PER] on [DATE] Thursday [/DATE] at [TIME] 2 PM [/TIME].",
            {
                "candidate_name": {"type": "string", "description": "Job candidate name"},
                "interview_date": {"type": "string", "format": "date", "description": "Interview date"},
                "interview_time": {"type": "string", "format": "time", "description": "Interview start time"},
            },
            {"candidate_name": "Arjun Nair", "interview_date": "Thursday", "interview_time": "2 PM"},
        ),
        _case(
            37,
            "hr",
            "Approve [NUM] 3 [/NUM] days annual leave for [PER] Kavya Menon [/PER] starting [DATE] 10th August [/DATE].",
            {
                "leave_days": {"type": "integer", "description": "Number of leave days"},
                "employee_name": {"type": "string", "description": "Employee full name"},
                "start_date": {"type": "string", "format": "date", "description": "Leave start date"},
            },
            {"leave_days": 3, "employee_name": "Kavya Menon", "start_date": "10th August"},
        ),
        _case(
            38,
            "hr",
            "Offer salary of [MONEY] 18 lakh [/MONEY] to [PER] Siddharth Jain [/PER] at [ORG] Infosys [/ORG].",
            {
                "compensation": {"type": "number", "description": "Annual salary offer amount"},
                "candidate": {"type": "string", "description": "Candidate person name"},
                "company": {"type": "string", "description": "Hiring company organization"},
            },
            {"compensation": 1800000.0, "candidate": "Siddharth Jain", "company": "Infosys"},
        ),
        _case(
            39,
            "hr",
            "Send onboarding packet to [EMAIL] hr dot newhire at acme dot com [/EMAIL] phone [PHONE] 9811223344 [/PHONE].",
            {
                "contact": {
                    "type": "object",
                    "properties": {
                        "email": {"type": "string", "format": "email", "description": "New hire email address"},
                        "phone": {"type": "string", "format": "phone", "description": "New hire mobile phone"},
                    },
                }
            },
            {"contact": {"email": "hr dot newhire at acme dot com", "phone": "9811223344"}},
        ),
        _case(
            40,
            "hr",
            "Confirm remote policy for [ORG] Engineering [/ORG] starting [DATE] next month [/DATE].",
            {
                "remote_enabled": {"type": "boolean", "description": "Confirm or enable remote work"},
                "department": {"type": "string", "description": "Company department or team"},
                "effective_date": {"type": "string", "format": "date", "description": "Policy effective date"},
            },
            {"remote_enabled": True, "department": "Engineering", "effective_date": "next month"},
        ),
        # --- Logistics (5) ---
        _case(
            41,
            "logistics",
            "Dispatch [NUM] 12 [/NUM] boxes from [LOC] Warehouse A [/LOC] to [LOC] Hyderabad [/LOC] via [ORG] BlueDart [/ORG].",
            {
                "box_count": {"type": "integer", "description": "Number of boxes dispatched"},
                "origin": {"type": "string", "description": "Origin warehouse location"},
                "destination": {"type": "string", "description": "Destination delivery city"},
                "carrier": {"type": "string", "description": "Shipping carrier company"},
            },
            {"box_count": 12, "origin": "Warehouse A", "destination": "Hyderabad", "carrier": "BlueDart"},
        ),
        _case(
            42,
            "logistics",
            "Track parcel [NUM] 90451 [/NUM] scheduled for [DATE] Wednesday [/DATE] at [TIME] 11 AM [/TIME].",
            {
                "tracking_number": {"type": "integer", "description": "Parcel tracking number"},
                "eta_date": {"type": "string", "format": "date", "description": "Estimated delivery date"},
                "eta_time": {"type": "string", "format": "time", "description": "Estimated delivery time"},
            },
            {"tracking_number": 90451, "eta_date": "Wednesday", "eta_time": "11 AM"},
        ),
        _case(
            43,
            "logistics",
            "Freight quote from [ORG] FedEx [/ORG] is [MONEY] $1,250.75 [/MONEY] for [ITEM] server rack [/ITEM].",
            {
                "carrier": {"type": "string", "description": "Freight carrier name"},
                "quote_amount": {"type": "number", "description": "Quoted shipping price"},
                "cargo": {"type": "string", "description": "Cargo item description"},
            },
            {"carrier": "FedEx", "quote_amount": 1250.75, "cargo": "server rack"},
        ),
        _case(
            44,
            "logistics",
            "Driver [PER] Suresh Yadav [/PER] phone [PHONE] 9444555666 [/PHONE] reached [LOC] Whitefield [/LOC].",
            {
                "driver_name": {"type": "string", "description": "Delivery driver name"},
                "driver_phone": {"type": "string", "format": "phone", "description": "Driver phone number"},
                "current_location": {"type": "string", "description": "Current location reached"},
            },
            {"driver_name": "Suresh Yadav", "driver_phone": "9444555666", "current_location": "Whitefield"},
        ),
        _case(
            45,
            "logistics",
            "Deliver [ITEM] printer paper [/ITEM] and [ITEM] toner cartridge [/ITEM] before [TIME] 5 PM [/TIME].",
            {
                "supplies": {"type": "array", "items": {"type": "string"}, "description": "Office supply items"},
                "deadline_time": {"type": "string", "format": "time", "description": "Delivery deadline time"},
            },
            {"supplies": ["printer paper", "toner cartridge"], "deadline_time": "5 PM"},
        ),
        # --- Customer Support (5) ---
        _case(
            46,
            "customer_support",
            "Open ticket for [PER] Divya Patel [/PER] email [EMAIL] divya at mail dot com [/EMAIL] about [ITEM] billing error [/ITEM].",
            {
                "customer_name": {"type": "string", "description": "Customer full name"},
                "customer_email": {"type": "string", "format": "email", "description": "Customer email address"},
                "issue": {"type": "string", "description": "Support issue summary"},
            },
            {"customer_name": "Divya Patel", "customer_email": "divya at mail dot com", "issue": "billing error"},
        ),
        _case(
            47,
            "customer_support",
            "Escalate case [NUM] 7731 [/NUM] for [ORG] Acme Corp [/ORG] refund [MONEY] 999 rupees [/MONEY].",
            {
                "case_id": {"type": "integer", "description": "Support case number"},
                "account_org": {"type": "string", "description": "Customer organization name"},
                "refund_amount": {"type": "number", "description": "Requested refund amount"},
            },
            {"case_id": 7731, "account_org": "Acme Corp", "refund_amount": 999.0},
        ),
        _case(
            48,
            "customer_support",
            "Call back [PER] Rajiv Sen [/PER] on [PHONE] 9830011223 [/PHONE] at [TIME] 3:30 PM [/TIME].",
            {
                "customer": {"type": "string", "description": "Customer to call back"},
                "phone": {"type": "string", "format": "phone", "description": "Callback phone number"},
                "callback_time": {"type": "string", "format": "time", "description": "Preferred callback time"},
            },
            {"customer": "Rajiv Sen", "phone": "9830011223", "callback_time": "3:30 PM"},
        ),
        _case(
            49,
            "customer_support",
            "Reset password for [EMAIL] user at service dot org [/EMAIL] reported on [DATE] yesterday [/DATE].",
            {
                "account_email": {"type": "string", "format": "email", "description": "Account email address"},
                "report_date": {"type": "string", "format": "date", "description": "Date issue reported"},
            },
            {"account_email": "user at service dot org", "report_date": "yesterday"},
        ),
        _case(
            50,
            "customer_support",
            "Upgrade subscription plan to enterprise for [NUM] 25 [/NUM] seats at [MONEY] 45,000 [/MONEY].",
            {
                "plan": {"type": "string", "enum": ["free", "pro", "enterprise"], "description": "Subscription tier"},
                "seats": {"type": "integer", "description": "Number of user seats"},
                "monthly_fee": {"type": "number", "description": "Subscription fee amount"},
            },
            {"plan": "enterprise", "seats": 25, "monthly_fee": 45000.0},
        ),
    ]
    return cases


def _get_nested(data: dict[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _values_match(pred: Any, exp: Any) -> bool:
    if exp is None:
        return pred is None
    if pred is None:
        return False
    if isinstance(exp, bool):
        return isinstance(pred, bool) and pred is exp
    if isinstance(exp, (int, float)) and not isinstance(exp, bool):
        if not isinstance(pred, (int, float)) or isinstance(pred, bool):
            return False
        return math.isclose(float(pred), float(exp), rel_tol=1e-4, abs_tol=1e-4)
    if isinstance(exp, list):
        if not isinstance(pred, list):
            return False
        pred_norm = sorted(str(x).strip().lower() for x in pred)
        exp_norm = sorted(str(x).strip().lower() for x in exp)
        return pred_norm == exp_norm
    return str(pred).strip().lower() == str(exp).strip().lower()


def evaluate_extractor(
    extractor: VoiceSchemaExtractor,
    cases: Sequence[SchemaBenchmarkCase],
    *,
    enable_fallback: bool = True,
) -> dict[str, Any]:
    """Evaluate ``extractor`` across benchmark cases and return metrics."""
    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0
    total_fields = 0

    for case in cases:
        out = extractor.extract(case.tagged_transcript, case.schema, enable_fallback=enable_fallback)
        pred_data = out["data"]
        for field in flatten_schema(case.schema):
            total_fields += 1
            pred = _get_nested(pred_data, field.path)
            exp = _get_nested(case.expected, field.path)
            if _values_match(pred, exp):
                exact_matches += 1
            if exp is not None:
                if pred is not None and _values_match(pred, exp):
                    tp += 1
                elif pred is not None:
                    fp += 1
                    fn += 1
                else:
                    fn += 1
            elif pred is not None:
                fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = exact_matches / total_fields if total_fields > 0 else 0.0
    return {
        "cases": len(cases),
        "fields": total_fields,
        "slot_accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def tune_thresholds(
    embedder: Int8StaticEmbedder,
    cases: Sequence[SchemaBenchmarkCase] | None = None,
    threshold_grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    fallback_grid: Sequence[float] = DEFAULT_FALLBACK_GRID,
) -> dict[str, Any]:
    """Grid-search ``(threshold, fallback_threshold)`` on the 50-schema dev set."""
    dev_cases = list(cases) if cases is not None else build_50_schema_dev_set()
    default_ext = VoiceSchemaExtractor(
        embedder,
        threshold=DEFAULT_THRESHOLD,
        fallback_threshold=DEFAULT_FALLBACK_THRESHOLD,
    )
    default_metrics = evaluate_extractor(default_ext, dev_cases)

    best: dict[str, Any] | None = None
    results: list[dict[str, Any]] = []
    for th in threshold_grid:
        for fb in fallback_grid:
            ext = VoiceSchemaExtractor(embedder, threshold=th, fallback_threshold=fb)
            metrics = evaluate_extractor(ext, dev_cases)
            entry = {
                "threshold": th,
                "fallback_threshold": fb,
                **metrics,
            }
            results.append(entry)
            if best is None or (entry["f1"], entry["slot_accuracy"]) > (
                best["f1"],
                best["slot_accuracy"],
            ):
                best = entry

    return {
        "num_cases": len(dev_cases),
        "default": {
            "threshold": DEFAULT_THRESHOLD,
            "fallback_threshold": DEFAULT_FALLBACK_THRESHOLD,
            **default_metrics,
        },
        "best": best,
        "grid_size": len(results),
        "top_5": sorted(results, key=lambda r: (r["f1"], r["slot_accuracy"]), reverse=True)[:5],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.binder.tune_thresholds",
        description="Grid-search LLD 03 schema binding thresholds on a 50-schema dev set.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("tinyasr_work/potion_int8"),
        help="Path to exported INT8 Potion directory (default: tinyasr_work/potion_int8).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save tuning JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.model_dir.is_dir():
        print(
            json.dumps({"error": f"INT8 model directory not found: {args.model_dir}"}, indent=2),
            file=sys.stderr,
        )
        return 1

    embedder = Int8StaticEmbedder(args.model_dir)
    report = tune_thresholds(embedder)
    payload = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
