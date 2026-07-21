# ใช้ Base Image ของ NVIDIA ที่มี CUDA 12.4 มาให้แล้ว (เข้ากับ requirements.txt ของเราพอดี)
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# ตั้งค่าไม่ให้ระบบถามคอนเฟิร์ม (Y/n) ระหว่างติดตั้ง
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ติดตั้งโปรแกรมพื้นฐาน: Python 3.10, pip, และ FFmpeg สำหรับแปลงไฟล์เสียง
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# บังคับให้คำสั่ง python ชี้ไปที่ python3.10
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# กำหนดโฟลเดอร์หลักในเซิร์ฟเวอร์
WORKDIR /app

# ขั้นตอนสำคัญ: ติดตั้ง PyTorch (CUDA 12.4) แยกต่างหากก่อน ตามกฎในเอกสารโปรเจกต์
RUN pip3 install --no-cache-dir torch==2.4.1+cu124 torchaudio==2.4.1+cu124 --extra-index-url https://download.pytorch.org/whl/cu124

# คัดลอก requirements.txt และติดตั้งเครื่องมือที่เหลือ
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# คัดลอกไฟล์โค้ด (.py, .md, .yml) ของเราทั้งหมดเข้าไปในเซิร์ฟเวอร์
COPY . .

# สร้างโฟลเดอร์ output เตรียมไว้ให้ระบบเซฟไฟล์
RUN mkdir -p output/runs output/uploads

# สร้าง user ที่ไม่ใช่ root เพื่อความปลอดภัย
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# เปิดประตูพอร์ต 7860 (สำหรับหน้าเว็บ) และ 8000 (สำหรับ MCP) และ 8002 (สำหรับ API)
EXPOSE 7860 8000 8002