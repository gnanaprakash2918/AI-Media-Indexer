class Unavailable(Exception):
    """A caller lacks a usable, current authorization or resource."""


class Conflict(Exception):
    """The command arrived against an obsolete version."""
