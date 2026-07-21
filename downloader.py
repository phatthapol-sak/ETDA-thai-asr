#!/usr/bin/env python3
import argparse
import sys
import subprocess
import requests
import tempfile
import re
import time
import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class DownloadError(Exception):
    """Raised when a download operation fails."""
    pass

def extract_video_id(url: str) -> str:
    """ดึงรหัส Video ID จากลิงก์ YouTube"""
    match = re.search(r"(?:v=|/)([0-9A-Za-z_-]{11}).*", url)
    if match:
        return match.group(1)
    return url if len(url) == 11 else None

def sanitize_filename(name: str) -> str:
    """ลบอักขระพิเศษที่ห้ามตั้งเป็นชื่อไฟล์ออก เพื่อป้องกัน Error ตอนเซฟ"""
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()

def download_audio(youtube_url: str, output_path: str):
    video_id = extract_video_id(youtube_url)
    if not video_id:
        raise DownloadError("ลิงก์ YouTube ไม่ถูกต้อง / ไม่พบ Video ID")

    print(f"\n{'─' * 60}")
    print(f"  🚀 Bypassing YouTube via RapidAPI (Opachi)")
    print(f"  Video ID : {video_id}")
    print(f"{'─' * 60}")

    # 🔑 API Key จาก .env (ตั้งค่า RAPIDAPI_KEY ในไฟล์ .env)
    RAPIDAPI_KEY = os.environ.get("RAPIDAPI_KEY")
    if not RAPIDAPI_KEY:
        raise DownloadError("ไม่พบ RAPIDAPI_KEY — กรุณาตั้งค่าในไฟล์ .env")
    RAPIDAPI_HOST = "youtube-mp4-mp3-downloader.p.rapidapi.com"

    headers = {
        "x-rapidapi-key": RAPIDAPI_KEY,
        "x-rapidapi-host": RAPIDAPI_HOST
    }

    # Fetch original title via YouTube OEmbed to prevent English translation
    video_title = "Unknown_Title"
    try:
        oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
        oembed_res = requests.get(oembed_url, timeout=10)
        if oembed_res.status_code == 200:
            video_title = oembed_res.json().get("title", "Unknown_Title")
    except Exception:
        pass

    # ────────────────────────────────────────────────────────────
    # ขั้นตอนที่ 1: ขอ "บัตรคิว (progressId)" และ "ชื่อคลิป (title)"
    # ────────────────────────────────────────────────────────────
    print("  📥 [1/3] กำลังส่งคำสั่งดาวน์โหลดไปที่เซิร์ฟเวอร์...")
    download_api_url = f"https://{RAPIDAPI_HOST}/api/v1/download"
    querystring = {
        "format": "mp3",
        "id": video_id,
        "audioQuality": "128",
        "addInfo": "false"
    }

    try:
        response = requests.get(download_api_url, headers=headers, params=querystring, timeout=20)
        response.raise_for_status()
        data = response.json()
        
        progress_id = data.get("progressId")
        if not progress_id:
            raise DownloadError(f"ไม่พบบัตรคิวจาก API Response: {data}")
            
        # ใช้ชื่อคลิปจาก RapidAPI เป็นตัวสำรองเท่านั้น
        api_title = data.get("title")
        if video_title == "Unknown_Title" and api_title:
            video_title = api_title
        print(f"  🎬 ชื่อคลิป: {video_title}")
        print(f"  ✅ ได้รับบัตรคิวแล้ว (ID: {progress_id})")
        
    except Exception as e:
        raise DownloadError(f"Failed to initiate download: {e}")

    # ────────────────────────────────────────────────────────────
    # ขั้นตอนที่ 2: วนลูปเช็กสถานะการแปลงไฟล์
    # ────────────────────────────────────────────────────────────
    print("  ⏳ [2/3] กำลังรอเซิร์ฟเวอร์ประมวลผลไฟล์ (อาจใช้เวลา 10-30 วินาที หรือนานกว่านั้นสำหรับคลิปยาว)...")
    progress_api_url = f"https://{RAPIDAPI_HOST}/api/v1/progress"
    
    download_url = None
    max_retries = 120 # รอได้สูงสุด 120 รอบ (รอบละ 3 วินาที = ประมาณ 6 นาที)
    
    for attempt in range(max_retries):
        try:
            prog_res = requests.get(progress_api_url, headers=headers, params={"id": progress_id}, timeout=10)
            prog_data = prog_res.json()
            
            # ดึงลิงก์ดาวน์โหลด
            download_url = prog_data.get("downloadUrl") or prog_data.get("url") or prog_data.get("link")
            
            if download_url:
                print("\n  ✅ เซิร์ฟเวอร์แปลงไฟล์เสร็จเรียบร้อย! ได้ลิงก์ดาวน์โหลดแล้ว")
                break
                
            status_text = prog_data.get("msg") or prog_data.get("status") or "Processing..."
            print(f"     > สถานะ: {status_text} (พยายามครั้งที่ {attempt+1}/{max_retries})")
            time.sleep(3)
            
        except Exception as e:
            print(f"     > ⚠️ API Error ระหว่างรอ: {e}")
            time.sleep(3)
            
    if not download_url:
        raise DownloadError("หมดเวลารอ (Timeout) เซิร์ฟเวอร์ประมวลผลนานเกินไป")

    # ────────────────────────────────────────────────────────────
    # ขั้นตอนที่ 3: โหลดไฟล์ .mp3 ลงเครื่อง
    # ────────────────────────────────────────────────────────────
    print("  ⬇️ [3/3] กำลังดาวน์โหลดไฟล์เสียงเข้าเครื่อง...")
    
    # ถ้า output_path เป็นโฟลเดอร์ ให้เซฟด้วยชื่อคลิป
    out_path = Path(output_path)
    if out_path.is_dir():
        safe_title = sanitize_filename(video_title)
        final_path = str(out_path / f"{safe_title}.mp3")
    else:
        if output_path == "test_audio.wav":
            safe_title = sanitize_filename(video_title)
            final_path = f"{safe_title}.mp3"
        else:
            final_path = str(out_path.with_suffix(".mp3"))

    try:
        audio_res = requests.get(download_url, stream=True, timeout=30)
        audio_res.raise_for_status()
        with open(final_path, 'wb') as f:
            for chunk in audio_res.iter_content(chunk_size=8192):
                f.write(chunk)
                
        size_mb = Path(final_path).stat().st_size / (1024 * 1024)
        print(f"\n{'═' * 60}")
        print(f"  ✅ Ready for ASR Pipeline!")
        print(f"  File : {final_path}")
        print(f"  Size : {size_mb:.1f} MB")
        print(f"{'═' * 60}\n")
        print(f"FINAL_PATH:{final_path}")
        meta = {"platform": "YouTube (RapidAPI)", "source_url": youtube_url, "title": video_title, "video_id": video_id}
        print(f"META: {json.dumps(meta)}")
    except Exception as e:
        Path(final_path).unlink(missing_ok=True)
        raise DownloadError(f"Download failed: {e}")

def download_direct(url: str, output_path: str):
    import urllib.parse
    parsed = urllib.parse.urlparse(url)
    filename = Path(parsed.path).name or "downloaded_file.mp3"
    
    out_path = Path(output_path)
    if out_path.is_dir():
        final_path = str(out_path / filename)
    else:
        final_path = str(out_path)

    print(f"  ⬇️ กำลังดาวน์โหลดไฟล์จากลิงก์ตรง: {url}")
    try:
        res = requests.get(url, stream=True, timeout=30)
        res.raise_for_status()
        with open(final_path, 'wb') as f:
            for chunk in res.iter_content(chunk_size=8192):
                f.write(chunk)
                
        size_mb = Path(final_path).stat().st_size / (1024 * 1024)
        print(f"FINAL_PATH:{final_path}")
        meta = {"platform": "Direct Link", "source_url": url, "title": Path(final_path).stem}
        print(f"META: {json.dumps(meta)}")
    except Exception as e:
        Path(final_path).unlink(missing_ok=True)
        raise DownloadError(f"Download failed: {e}")

def download_gdrive(url: str, output_path: str):
    try:
        import gdown
    except ImportError:
        raise DownloadError("ไม่พบไลบรารี gdown กรุณารันคำสั่ง pip install gdown")
        
    out_path = Path(output_path)
    if out_path.is_dir():
        final_path = str(out_path / "gdrive_audio.mp3") 
    else:
        final_path = str(out_path)

    print(f"  ⬇️ กำลังดาวน์โหลดไฟล์จาก Google Drive: {url}")
    try:
        output = gdown.download(url, final_path, quiet=False, fuzzy=True)
        if not output:
            raise Exception("gdown returned None")
            
        final_path = output
        size_mb = Path(final_path).stat().st_size / (1024 * 1024)
        print(f"FINAL_PATH:{final_path}")
        meta = {"platform": "Google Drive", "source_url": url, "title": Path(final_path).stem}
        print(f"META: {json.dumps(meta)}")
    except Exception as e:
        raise DownloadError(f"Google Drive download failed: {e}. Make sure the link is public.")

def download_social(url: str, output_path: str):
    try:
        import yt_dlp
    except ImportError:
        raise DownloadError("ไม่พบไลบรารี yt-dlp กรุณารันคำสั่ง pip install yt-dlp")

    out_path = Path(output_path)
    out_dir = out_path if out_path.is_dir() else out_path.parent

    print(f"  ⬇️ กำลังดาวน์โหลดจากโซเชียลมีเดียด้วย yt-dlp: {url}")
    
    ydl_opts = {
        'format': 'bestvideo[vcodec*=h264][ext=mp4]+bestaudio[ext=m4a]/best[vcodec*=h264][ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'merge_output_format': 'mp4',
        'outtmpl': str(out_dir / '%(extractor_key)s_%(id)s.%(ext)s'),
        'restrictfilenames': True,
        'noplaylist': True,
        'quiet': False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info_dict)
            final_path = str(Path(filename).with_suffix('.mp4'))
            
            # Convert audio to standard AAC for browser compatibility
            import subprocess
            tmp_aac = str(Path(final_path).with_suffix('.tmp_aac.mp4'))
            subprocess.run([
                'ffmpeg', '-y', '-i', final_path,
                '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k',
                tmp_aac
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            Path(final_path).unlink()
            Path(tmp_aac).rename(final_path)
            
            size_mb = Path(final_path).stat().st_size / (1024 * 1024)
            print(f"FINAL_PATH:{final_path}")
            platform_name = info_dict.get("extractor_key", "Social Media").title()
            
            raw_title = info_dict.get("title", "")
            desc = info_dict.get("description", "")
            
            # ถ้าเป็น Facebook, TikTok, หรือได้ชื่อปลอม ให้ใช้ description แทนถ้ามี
            if not raw_title or str(raw_title).strip().lower() in ["", "na", "none", "null"] \
               or "_views_" in str(raw_title) or "_reactions_" in str(raw_title) \
               or platform_name.lower() in ["tiktok", "instagram"] \
               or str(raw_title).endswith("..."):
                raw_title = desc if desc else raw_title
                
            if not raw_title or str(raw_title).strip() == "":
                raw_title = f"{platform_name} Video {info_dict.get('id', '')}".strip()
                
            raw_title = str(raw_title).strip().split("\n")[0]
            if len(raw_title) > 200:
                raw_title = raw_title[:197] + "..."
                
            meta = {
                "platform": platform_name,
                "source_url": url,
                "title": raw_title
            }
            print(f"META: {json.dumps(meta)}")
    except Exception as e:
        raise DownloadError(f"Social media download failed: {e}")

def route_download(url: str, output_path: str):
    if "youtube.com" in url or "youtu.be" in url:
        download_audio(url, output_path)
    elif "drive.google.com" in url:
        download_gdrive(url, output_path)
    elif any(domain in url for domain in ["facebook.com", "fb.watch", "tiktok.com", "twitter.com", "x.com", "instagram.com"]):
        download_social(url, output_path)
    else:
        download_direct(url, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal Downloader")
    parser.add_argument("url", type=str, help="URL of the media to download")
    parser.add_argument("-o", "--output", type=str, default="test_audio.wav", help="Output filename or directory (optional)")
    args = parser.parse_args()

    try:
        route_download(args.url, args.output)
    except DownloadError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)