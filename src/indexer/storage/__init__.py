from indexer.db.session import settings

from .local import Local
from .s3 import S3


def store() -> Local | S3:
    return Local(settings.media_root) if settings.object_backend == "local" else S3(settings)
