from contextlib import closing

from indexer.telemetry import tracked

from .base import bounds, check_range, new_key, validate


class S3:
    def __init__(self, config):
        import boto3
        from botocore.config import Config

        self.bucket = config.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=config.s3_endpoint,
            aws_access_key_id=config.s3_access_key,
            aws_secret_access_key=config.s3_secret_key,
            region_name="us-east-1",
            config=Config(
                connect_timeout=3,
                read_timeout=10,
                retries={"max_attempts": 2},
                s3={"addressing_style": "path"},
            ),
        )

    @tracked
    def put_staged(self, stream, *, key=None):
        key = new_key() if key is None else validate(key, "stage")
        self.client.upload_fileobj(stream, self.bucket, key)
        return key

    @tracked
    def stat(self, key):
        result = self.client.head_object(Bucket=self.bucket, Key=validate(key))
        return result["ContentLength"], result["ETag"]

    @tracked
    def promote(self, key, kind="derived", *, target=None):
        target = validate(new_key(kind)) if target is None else validate(target, kind)
        source = {"Bucket": self.bucket, "Key": validate(key, "stage")}
        size, etag = self.stat(key)
        self.client.copy(source, self.bucket, target, ExtraArgs={"CopySourceIfMatch": etag})
        if self.stat(target)[0] != size:
            raise ValueError("Incomplete copy")
        self.client.delete_object(**source)
        return target

    @tracked
    def exists(self, key):
        from botocore.exceptions import ClientError

        try:
            self.stat(key)
            return True
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
                return False
            raise

    @tracked
    def read_range(self, key, start, end, version):
        size, actual = self.stat(key)
        bounds(start, end, size)
        if version != actual:
            raise ValueError("Stale version")
        result = self.client.get_object(
            Bucket=self.bucket, Key=key, IfMatch=version, Range=f"bytes={start}-{end - 1}"
        )
        with closing(result["Body"]) as stream:
            check_range(start, end, size, result["ContentLength"], result.get("ContentRange"))
            if result["ETag"] != version or result["ResponseMetadata"]["HTTPStatusCode"] != 206:
                raise ValueError("Stale or incomplete range")
            data = stream.read(end - start)
            if len(data) != end - start:
                raise ValueError("Truncated range")
            return data

    @tracked
    def delete_derivative(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=validate(key, "derived"))
