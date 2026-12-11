"""Mask personal data and remove non-allow-listed links in assistant output."""
from __future__ import annotations
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS={"zomato.com","www.zomato.com","support.zomato.com","help.zomato.com"}
EMAIL_RE=re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",re.I)
CARD_RE=re.compile(r"\b(?:\d[ -]?){15}\d\b")
PHONE_RE=re.compile(r"\b\d{10}\b")
URL_RE=re.compile(r"https?://[^\s<>\]\[()]+",re.I)

def sanitize_response(text:str)->str:
    text=EMAIL_RE.sub("[EMAIL REDACTED]",text)
    text=CARD_RE.sub("[CARD REDACTED]",text)
    text=PHONE_RE.sub("[PHONE REDACTED]",text)
    def filter_url(match):
        url=match.group(0);host=(urlparse(url).hostname or "").lower()
        if host in ALLOWED_DOMAINS:return url
        return "[LINK REMOVED]"
    return URL_RE.sub(filter_url,text)

TEST_RESPONSES=[
 "We emailed priya@example.com with the refund update.",
 "Call our support line at 9876543210 for help.",
 "The card ending is 4111111111111111; please verify it.",
 "Policy details are at https://support.zomato.com/refunds.",
 "More details: https://example.org/policy.",
 "Contact sam.khan+orders@foodmail.in or call 9123456780.",
 "Your ticket is ready at https://phishing.test/login and https://help.zomato.com/account.",
 "Card 5555 4444 3333 2222 was used; visit http://unknown.invalid/refund.",
]
