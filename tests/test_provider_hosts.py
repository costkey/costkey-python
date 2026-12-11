"""A provider's website is not its API.

On 2026-12-10 a merchant-logo job fetched eleven logo paths from rumik.ai and
each was captured as a Rumik voice call. Only API hosts are captured.
"""

import pytest

from costkey.providers import match_provider

WEBSITE_REQUESTS = [
    "https://rumik.ai/",
    "https://rumik.ai/logo.png",
    "https://rumik.ai/logo.svg",
    "https://rumik.ai/assets/logo.png",
    "https://rumik.ai/assets/logo.svg",
    "https://rumik.ai/assets/images/logo.png",
    "https://rumik.ai/assets/images/logo.svg",
    "https://rumik.ai/brand/logo.png",
    "https://rumik.ai/brand/logo.svg",
    "https://rumik.ai/brand/logo-dark.png",
    "https://rumik.ai/brand/logo-light.png",
    "https://www.rumik.ai/favicon.ico",
    "https://elevenlabs.io/logo.png",
    "https://www.elevenlabs.io/favicon.ico",
    "https://help.elevenlabs.io/hc/en-us",
]

API_REQUESTS = [
    ("https://silk-api.rumik.ai/v1/tts", "rumik"),
    ("https://api.elevenlabs.io/v1/text-to-speech/voice/with-timestamps", "elevenlabs"),
    ("https://api.us.elevenlabs.io/v1/text-to-speech/voice", "elevenlabs"),
    ("https://api.eu.residency.elevenlabs.io/v1/speech-to-text", "elevenlabs"),
]


@pytest.mark.parametrize("url", WEBSITE_REQUESTS)
def test_a_website_request_is_not_captured(url):
    assert match_provider(url) is None


@pytest.mark.parametrize(("url", "provider"), API_REQUESTS)
def test_an_api_request_keeps_its_provider(url, provider):
    assert match_provider(url) == provider
