import os
import logging
from pathlib import Path

# Try to import boto3, but don't fail immediately if not installed
# so that the rest of the app doesn't break if S3 is not configured.
try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False

log = logging.getLogger("uvicorn.error")

def upload_run_to_s3(run_dir: str | Path) -> None:
    """
    Uploads important transcript files from a run directory to S3 (DigitalOcean Spaces).
    Fails silently (with log warning/error) if configuration is missing or upload fails.
    """
    run_path = Path(run_dir)
    run_id = run_path.name
    
    s3_endpoint = os.environ.get("S3_ENDPOINT_URL")
    s3_region = os.environ.get("S3_REGION")
    s3_bucket = os.environ.get("S3_BUCKET")
    s3_access_key = os.environ.get("S3_ACCESS_KEY")
    s3_secret_key = os.environ.get("S3_SECRET_KEY")

    if not all([s3_endpoint, s3_region, s3_bucket, s3_access_key, s3_secret_key]):
        log.info("S3 configuration is incomplete. Skipping S3 upload.")
        return

    if not BOTO3_AVAILABLE:
        log.warning("S3 credentials found, but 'boto3' is not installed. Skipping S3 upload.")
        return

    try:
        session = boto3.session.Session()
        client = session.client(
            's3',
            region_name=s3_region,
            endpoint_url=s3_endpoint,
            aws_access_key_id=s3_access_key,
            aws_secret_access_key=s3_secret_key
        )
        
        # Files to upload if they exist
        target_files = [
            "transcript.json",
            "transcript.srt",
            "transcript.vtt",
            "transcript.txt",
            "metadata.json"
        ]
        
        log.info(f"Uploading run '{run_id}' to S3 bucket '{s3_bucket}'...")
        
        for filename in target_files:
            file_path = run_path / filename
            if file_path.is_file():
                s3_key = f"runs/{run_id}/{filename}"
                try:
                    client.upload_file(str(file_path), s3_bucket, s3_key)
                    log.info(f"  -> Uploaded {filename} to {s3_key}")
                except (BotoCoreError, ClientError) as e:
                    log.error(f"  -> Failed to upload {filename}: {e}")
                    
        log.info(f"Finished S3 upload for run '{run_id}'.")
                    
    except Exception as e:
        log.error(f"Unexpected error during S3 upload for run '{run_id}': {e}")
