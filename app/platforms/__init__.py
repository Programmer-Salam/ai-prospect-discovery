"""Registry of discovery platforms.

To add a platform: implement ``DiscoveryPlatform`` in a new module and add it to
``build_platforms``. Nothing else in the pipeline changes.
"""

import httpx

from app.config import Settings
from app.platforms.base import DiscoveryPlatform
from app.platforms.email_contacts import EmailPlatform
from app.platforms.facebook import FacebookPlatform
from app.platforms.google import GooglePlatform
from app.platforms.instagram import InstagramPlatform
from app.platforms.linkedin import LinkedInPlatform
from app.platforms.threads import ThreadsPlatform
from app.platforms.whatsapp import WhatsAppPlatform
from app.platforms.x_platform import XPlatform
from app.platforms.youtube import YouTubePlatform
from app.services.search_service import SearchService


def build_platforms(
    http: httpx.AsyncClient, settings: Settings, search: SearchService | None
) -> list[DiscoveryPlatform]:
    return [
        GooglePlatform(search),
        LinkedInPlatform(search),
        XPlatform(search),
        YouTubePlatform(http, settings, search),
        InstagramPlatform(search),
        WhatsAppPlatform(search),
        FacebookPlatform(search),
        EmailPlatform(search),
        ThreadsPlatform(search),
    ]


__all__ = ["DiscoveryPlatform", "build_platforms"]
