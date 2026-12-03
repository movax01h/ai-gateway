from functools import lru_cache
from typing import Optional, Union

from gitlab_cloud_connector import TokenAuthority
from jose import jwk
from jose.backends.base import Key
from jose.exceptions import JWKError

__all__ = ["load_signing_key"]


@lru_cache(maxsize=1)
def load_signing_key(pem: Optional[str]) -> Union[Key, str, None]:
    """Load the PEM key that signs self-issued tokens, one time for each process.

    `jwt.encode` loads and checks a PEM key again on each call. For a 2048-bit RSA key, that takes about 25 ms of CPU
    time on the event loop. A loaded key signs in less than 1 ms.

    A value that is not a valid key is returned unchanged. `jwt.encode` then raises the error, as it does for a PEM.
    """
    try:
        return jwk.construct(pem, TokenAuthority.ALGORITHM)
    except JWKError:
        return pem
