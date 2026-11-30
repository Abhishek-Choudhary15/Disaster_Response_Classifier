"""Preprocessing functions for Disaster Response Classifier inference."""

import html
import re
from typing import Optional

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
RETWEET_PREFIX_PATTERN = re.compile(
    r"^(?:\s*RT\s+@[A-Za-z0-9_]+:?\s*)+",
    re.IGNORECASE,
)
WHITESPACE_PATTERN = re.compile(r"\s+")
MOJIBAKE_PATTERN = re.compile(r"\x89Û.?|\x89|åÊ|å_|Ì[¢¤Ñ_]|ã¢")


def unescape_html(text: str) -> str:
    """Unescape HTML entities until stable."""
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def fix_mojibake(text: str) -> str:
    """Replace known encoding-damage sequences with a space."""
    return MOJIBAKE_PATTERN.sub(" ", text)


def _base_clean(text: Optional[str]) -> str:
    """Apply the original shared cleaning steps in the original order."""
    if text is None:
        return ""
    text = unescape_html(str(text))
    text = fix_mojibake(text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return RETWEET_PREFIX_PATTERN.sub("", text)


def prepare_tweet_for_transformer(text: Optional[str]) -> str:
    """Original BERTweet transformer preprocessing."""
    return WHITESPACE_PATTERN.sub(" ", _base_clean(text)).strip()


def prepare_cardiff_tweet(text: Optional[str]) -> str:
    """Original preprocessing plus B11-specific replacements."""
    text = prepare_tweet_for_transformer(text)
    text = re.sub(r"@[A-Za-z0-9_]+", "@user", text)
    text = re.sub(r"https?://\S+|www\.\S+", "http", text)
    return text
