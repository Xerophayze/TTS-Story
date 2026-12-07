"""Discover the private Docker bridge used by a loopback-published service."""

import socket
from pathlib import Path


def ipv4_default_gateway(route_file=Path('/proc/net/route')):
    """Read the locally configured bridge gateway, never HTTP proxy headers."""
    try:
        for line in route_file.read_text(encoding='ascii').splitlines()[1:]:
            _, destination, gateway, flags, *_ = line.split()
            if destination == '00000000' and int(flags, 16) & 0x3 == 0x3:
                if gateway != '00000000':
                    return socket.inet_ntoa(bytes.fromhex(gateway)[::-1])
    except (OSError, ValueError):
        pass
    return None
