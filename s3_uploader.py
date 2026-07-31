import os
import json
import logging
import re
from pathlib import Path

# Try to import boto3, but don't fail immediately if not installed
# so that the rest of the app doesn't break if S3 is not configured.
try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False

_SAFE_RUN_ID = re.compile(r"^run_\d{8}_\d{6}$")
_SAFE_FILENAME = re.compile(r"^[\w.\-]+$")

log = logging.getLogger("uvicorn.error")

def _get_s3_client():
    if not BOTO3_AVAILABLE: return None, None
    s3_endpoint = os.environ.get("S3_ENDPOINT_URL")
    s3_region = os.environ.get("S3_REGION")
    s3_bucket = os.environ.get("S3_BUCKET")
    s3_access_key = os.environ.get("S3_ACCESS_KEY")
    s3_secret_key = os.environ.get("S3_SECRET_KEY")

    if not all([s3_endpoint, s3_region, s3_bucket, s3_access_key, s3_secret_key]):
        return None, None
    try:
        session = boto3.session.Session()
        client = session.client(
            's3',
            region_name=s3_region,
            endpoint_url=s3_endpoint,
            aws_access_key_id=s3_access_key,
            aws_secret_access_key=s3_secret_key
        )
        return client, s3_bucket
    except Exception:
        return None, None

def upload_run_to_s3(run_dir: str | Path, original_file_name: str | None = None) -> bool:
    """
    Uploads transcripts and media files from a run directory to S3 (DigitalOcean Spaces).
    Returns True if upload succeeds, False otherwise.
    """
    client, s3_bucket = _get_s3_client()
    if not client:
        log.info("S3 configuration is incomplete or boto3 missing. Skipping S3 upload.")
        return False
        
    run_path = Path(run_dir)
    run_id = run_path.name

    try:
        target_files = [
            "transcript.json",
            "transcript.srt",
            "transcript.vtt",
            "transcript.txt",
            "metadata.json"
        ]
        
        log.info(f"Uploading run '{run_id}' to S3 bucket '{s3_bucket}'...")
        
        # Upload Transcripts
        for filename in target_files:
            file_path = run_path / filename
            if file_path.is_file():
                s3_key = f"runs/{run_id}/transcripts/{filename}"
                client.upload_file(str(file_path), s3_bucket, s3_key)
                
        # Upload Media
        media_files = ["preprocessed.wav"]
        if original_file_name:
            media_files.append(original_file_name)
            
        for filename in set(media_files):
            file_path = run_path / filename
            if file_path.is_file():
                s3_key = f"runs/{run_id}/media/{filename}"
                client.upload_file(str(file_path), s3_bucket, s3_key)
                
        # Upload Summaries
        summaries_dir = run_path / "summaries"
        if summaries_dir.is_dir():
            for summary_file in summaries_dir.iterdir():
                if summary_file.is_file():
                    s3_key = f"runs/{run_id}/transcripts/summaries/{summary_file.name}"
                    client.upload_file(str(summary_file), s3_bucket, s3_key)

        log.info(f"Finished S3 upload for run '{run_id}'.")
        return True
                    
    except Exception as e:
        log.error(f"Unexpected error during S3 upload for run '{run_id}': {e}")
        return False

def list_runs_from_s3() -> list[dict] | None:
    """Scan S3 for completed run folders and fetch metadata.json into memory."""
    client, s3_bucket = _get_s3_client()
    if not client: return None
    
    try:
        paginator = client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=s3_bucket, Prefix="runs/")
        
        runs_metadata = {}
        for page in pages:
            if 'Contents' in page:
                for obj in page['Contents']:
                    key = obj['Key']
                    if key.endswith("/transcripts/metadata.json"):
                        parts = key.split("/")
                        if len(parts) >= 4:
                            run_id = parts[1]
                            runs_metadata[run_id] = key
                            
        jobs = []
        for run_id, meta_key in runs_metadata.items():
            try:
                response = client.get_object(Bucket=s3_bucket, Key=meta_key)
                content = response['Body'].read().decode('utf-8')
                meta = json.loads(content)
                meta.setdefault("job_id", run_id)
                meta["s3_prefix"] = f"runs/{run_id}/"
                jobs.append(meta)
            except Exception as e:
                log.error(f"Failed to load metadata for {run_id}: {e}")
                
        # Sort by created_at descending
        jobs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return jobs
    except Exception as e:
        log.error(f"Error listing runs from S3: {e}")
        return None

def get_presigned_url(s3_key: str, expires_in: int = 3600) -> str | None:
    """Generate secure Boto3 presigned URLs for streaming audio/video and downloading artifacts directly from cloud storage."""
    # Validate s3_key to prevent key injection
    if ".." in s3_key:
        log.error(f"Path traversal detected in S3 key: {s3_key}")
        return None
    # Cap expiration at 1 hour max
    expires_in = max(60, min(expires_in, 3600))

    client, s3_bucket = _get_s3_client()
    if not client: return None
    try:
        url = client.generate_presigned_url(
            'get_object',
            Params={'Bucket': s3_bucket, 'Key': s3_key},
            ExpiresIn=expires_in
        )
        return url
    except Exception as e:
        log.error(f"Error generating presigned url for {s3_key}: {e}")
        return None

def fetch_transcript_from_s3(run_id: str, filename: str) -> str | None:
    """Fetch raw string content of subtitles or JSON transcripts into memory for UI display."""
    # Validate inputs to prevent S3 key injection / path traversal
    if not _SAFE_RUN_ID.match(run_id):
        log.error(f"Invalid run_id format: {run_id}")
        return None
    if not _SAFE_FILENAME.match(filename) or ".." in filename:
        log.error(f"Invalid filename: {filename}")
        return None

    client, s3_bucket = _get_s3_client()
    if not client: return None
    s3_key = f"runs/{run_id}/transcripts/{filename}"
    try:
        response = client.get_object(Bucket=s3_bucket, Key=s3_key)
        return response['Body'].read().decode('utf-8')
    except Exception as e:
        log.error(f"Error fetching {s3_key} from S3: {e}")
        return None
