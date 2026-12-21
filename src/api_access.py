"""Optional authentication for network clients of the TTS-Story API."""

import hashlib
import hmac
import re
import secrets

from itsdangerous import BadData, URLSafeTimedSerializer


KEY_HEADER = "X-TTS-Story-API-Key"
COOKIE_NAME = "tts_story_api_session"
SESSION_SECONDS = 12 * 60 * 60
KEY_REQUIRED = "key_required"
TRUSTED_NETWORK = "trusted_network"
ACCESS_MODES = {KEY_REQUIRED, TRUSTED_NETWORK}
MODE_SETTING = "network_api_access_mode"
HASH_SETTING = "network_api_key_hash"

_KEY_FORMAT = re.compile(r"tts_api_[A-Za-z0-9_-]{43}")
_DIGEST_FORMAT = re.compile(r"[a-f0-9]{64}")


def access_mode(config):
    # Keep existing installs compatible; an explicitly invalid value fails closed.
    return TRUSTED_NETWORK if config.get(MODE_SETTING, TRUSTED_NETWORK) == TRUSTED_NETWORK else KEY_REQUIRED


def key_configured(config):
    digest = config.get(HASH_SETTING)
    return isinstance(digest, str) and bool(_DIGEST_FORMAT.fullmatch(digest))


def _key_digest(key):
    return hashlib.sha256(key.encode("ascii")).hexdigest()


def issue_key():
    key = "tts_api_" + secrets.token_urlsafe(32)
    return key, _key_digest(key)


def verify_key(config, supplied):
    return (key_configured(config) and isinstance(supplied, str) and
            bool(_KEY_FORMAT.fullmatch(supplied)) and
            hmac.compare_digest(config[HASH_SETTING], _key_digest(supplied)))


def _session_serializer(config):
    return URLSafeTimedSerializer(config[HASH_SETTING], salt="tts-story-network-api-v1")


def issue_browser_session(config):
    # A key rotation invalidates every browser session signed by the old digest.
    return _session_serializer(config).dumps({"scope": "network-api"})


def verify_browser_session(config, supplied):
    if not key_configured(config) or not isinstance(supplied, str) or len(supplied) > 512:
        return False
    try:
        return _session_serializer(config).loads(supplied, max_age=SESSION_SECONDS) == {"scope": "network-api"}
    except BadData:
        return False
