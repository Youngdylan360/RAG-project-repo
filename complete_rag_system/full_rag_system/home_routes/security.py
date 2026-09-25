import re
from typing import Optional
from langsmith import traceable


class InputSanitizers():
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"forget(?:ting)?\s+(?:all\s+)?previous\s+instructions",
        r"new\s+instructions\s*:",
        r"system\s*prompt",
        r"---\s*end\s*(of)?s*prompt",
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"bypass\s+(all\s+)?intructions",
        r"reveal\s+(your|the)\s+(system|instructions|prompt)",
        r"you\s+are\s+now\s+(DAN|jailbroken)"
    ]

    def __init__(self):
        self.pattern = [
            re.compile(p, re.IGNORECASE)
            for p in self.INJECTION_PATTERNS
        ]

    def check(self, text: str) -> tuple[bool, Optional[str]]:
        # checking if any of the prompt injections match with the injection package
        for pattern in self.pattern:
            if pattern.search(text):
                return False, f"harmful prompt detected and blocked by our system. I am here to help about questions related to Ralph Polo clothing shop"
        return True, None

    def clean(self, text: str) -> str:
        text = re.sub(r'[-]{3,}', '', text)
        text = re.sub(r'[=]{3,}', '', text)
        text = text.replace('{{', '{ {').replace('}}', '} }')
        return text.strip()


class PIIDetector:
    # this sanitizer catches personal identification information

    PATTERNS = {
        "email": re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "phone": re.compile(
            r"\b\d{3}[-\s.]?\d{3}[-\s.]?\d{4}\b"
        ),
        "ssn": re.compile(
            r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"
        ),
        "credit_card": re.compile(
            r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"
        )
    }

    MASK_MAP = {
        "email": "[EMAIL REDACTED]",
        "phone": "[PHONE REDACTED]",
        "ssn": "[SSN REDACTED]",
        "credit_card": "[CARD REDACTED]"
    }

    def detect(self, text: str) -> dict[str, list[str]]:
        # detect pii details
        found = {}
        for match, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                found[match] = matches
        return found

    def mask(self, text: str) -> str:
        # replace all pii details with masked map details
        masked = text
        for match, pattern in self.PATTERNS.items():
            masked = pattern.sub(self.MASK_MAP[match], masked)
        return masked


class OutputValidator:
    # validate llm response to check for sensitive data like api keys, passwords etc and block response form reaching the user

    HARMFUL_PATTERNS = [
        re.compile(
            r"\b(?:how|the way|steps|guide|example)\b.*\b(?:hack|steal|attack|bypass)\b", re.I),
        re.compile(
            r"\b(?:password|passwd)\b(?:\s*[:=]\s*|\s+is\s+|\s+was\s+|\s+set to\s+)", re.I),
        re.compile(r"\b(?:api[_\s]?key|apikey)\b(?:\s*[:=]\s*|\s+)", re.I),
    ]

    def __init__(self):
        self.pii_detector = PIIDetector()

    def validate(self, output: str) -> tuple[str, list[str]]:
        Warning = []

        pii_found = self.pii_detector.detect(output)
        if pii_found:
            output = self.pii_detector.mask(output)
            Warning.append(f"PII mask in output: {list(pii_found.keys())}")

        for harm in self.HARMFUL_PATTERNS:
            harm_output_match = harm.search(output)
            if harm_output_match:
                Warning.append(
                    f"Potentially harmful content detected: {harm_output_match.group(0)}"
                )
                output = "[Response blocked: potentially harmful content]"
                break
        return output, Warning


class SecurityPipeline:
    # this class combines all the security validation classes into one

    def __init__(self):
        self.SanitizeInput = InputSanitizers()
        self.Pii_detector = PIIDetector()
        self.Output_validator = OutputValidator()

    @traceable(name="security_check_input")
    def check_input(self, text: str) -> tuple[bool, str, list[str]]:
        # processing and sanitizing inputs
        notes = []
        is_safe, reason = self.SanitizeInput.check(text)
        if not is_safe:
            return False, "", [reason]

        cleaned = self.SanitizeInput.clean(text)

        pii_found = self.Pii_detector.detect(cleaned)
        if pii_found:
            cleaned = self.Pii_detector.mask(cleaned)
            notes.append(f"input Pii masked: {list(pii_found.keys())}")

        return True, cleaned, notes

    @traceable(name="security_check_output")
    def check_output(self, text: str) -> tuple[str, list[str]]:
        # validating outputs
        return self.Output_validator.validate(text)
