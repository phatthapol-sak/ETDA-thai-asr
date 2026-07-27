#!/usr/bin/env python3

import os
import time
import argparse
import requests

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

WHISPER_BASE_URL = os.getenv(
    "WHISPER_BASE_URL",
    "http://10.8.0.6:7898/v1",
)

WHISPER_API_KEY = os.getenv(
    "WHISPER_API_KEY",
    "EMPTY",
)

WHISPER_MODEL = os.getenv(
    "WHISPER_MODEL",
    "whisper-pathumma",
)

WHISPER_LANGUAGE = os.getenv(
    "WHISPER_LANGUAGE",
    "th",
)

DIARIZATION_BASE_URL = os.getenv(
    "DIARIZATION_BASE_URL",
    "http://10.8.0.6:7899",
)

REQUEST_TIMEOUT = int(
    os.getenv(
        "REQUEST_TIMEOUT",
        "1800",
    )
)


client = OpenAI(
    base_url=WHISPER_BASE_URL,
    api_key=WHISPER_API_KEY,
    timeout=REQUEST_TIMEOUT,
)


def test_models():

    print("=" * 80)
    print("AVAILABLE MODELS")
    print("=" * 80)

    models = client.models.list()

    for m in models.data:
        print(m.id)


def transcribe(audio):

    print()
    print("=" * 80)
    print("WHISPER TEST")
    print("=" * 80)

    start = time.time()

    with open(audio, "rb") as f:

        result = client.audio.transcriptions.create(
            model=WHISPER_MODEL,
            file=f,
            language=WHISPER_LANGUAGE,
        )

    elapsed = time.time() - start

    print()
    print("Time : %.2f sec" % elapsed)
    print()

    print(result.text)

    return result.text


def diarize(audio):

    print()
    print("=" * 80)
    print("DIARIZATION TEST")
    print("=" * 80)

    url = DIARIZATION_BASE_URL.rstrip("/") + "/diarize"

    with open(audio, "rb") as f:

        r = requests.post(
            url,
            files={
                "audio": f
            },
            timeout=REQUEST_TIMEOUT,
        )

    print("HTTP:", r.status_code)

    try:
        print(r.json())
    except:
        print(r.text)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        default="test.wav",
    )

    parser.add_argument(
        "--models",
        action="store_true",
    )

    parser.add_argument(
        "--stt",
        action="store_true",
    )

    parser.add_argument(
        "--diarization",
        action="store_true",
    )

    args = parser.parse_args()

    if args.models:
        test_models()

    if args.stt:
        transcribe(args.audio)

    if args.diarization:
        diarize(args.audio)


if __name__ == "__main__":
    main()