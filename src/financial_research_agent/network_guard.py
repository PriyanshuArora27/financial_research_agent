"""Network policy enforcement — all connections must target localhost."""

import urllib.parse


class NetworkPolicyViolationError(Exception):
    """Raised when an outbound connection to a non-localhost host is attempted."""


class NetworkGuard:
    """Validates URLs to ensure all connections stay on localhost."""

    ALLOWED_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1"})

    @classmethod
    def validate_url(cls, url: str) -> None:
        """Raise NetworkPolicyViolationError if url targets a non-localhost host."""
        parsed = urllib.parse.urlparse(url)
        if parsed.hostname not in cls.ALLOWED_HOSTS:
            raise NetworkPolicyViolationError(
                f"Outbound connection to {parsed.hostname!r} is not permitted. "
                "All LLM and embedding calls must target localhost."
            )
