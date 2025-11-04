#!/bin/bash
# =============================================================
# العرّاب — وكيل ذكي محلي مستقل (v3.0)
# =============================================================

echo "🔧 تثبيت الأدوات المطلوبة..."
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

brew install python@3.11 portaudio ffmpeg sox node
brew install --cask raycast hammerspoon bettertouchtool swiftbar
brew install ollama

echo "⚙️ إنشاء بيئة العمل..."
/opt/homebrew/bin/python3.11 -m venv ~/.alarab
source ~/.alarab/bin/activate
pip install --upgrade pip
pip install faster-whisper openwakeword sounddevice numpy langchain-community rich

mkdir -p ~/AlArabAgent
cd ~/AlArabAgent

cat > alarab_agent.py <<'EOF'
#!/usr/bin/env python3
import os, queue, subprocess, json, time
import sounddevice as sd, numpy as np
from faster_whisper import WhisperModel
from openwakeword import Model as WakeWordModel
from rich import print

SAMPLE_RATE = 16000
BLOCK_DUR = 0.5
WAKE_WORDS = ["alarab"]
OLLAMA_MODEL = "llama3.1:8b"
CONFIRM_EXEC = True

print("[cyan]🔮 تحميل نماذج العرّاب...[/cyan]")
ww = WakeWordModel(wakeword_models=WAKE_WORDS)
asr = WhisperModel("small", device="cpu", compute_type="int8")
audio_q = queue.Queue()

def record_cb(indata, frames, time_info, status):
    audio_q.put(np.mean(indata, axis=1).astype(np.float32))

def listen(duration=6):
    data=[]
    for _ in range(int(duration/BLOCK_DUR*2)):
        try: data.append(audio_q.get(timeout=2))
        except queue.Empty: pass
    return np.concatenate(data) if data else None

def transcribe(audio):
    segs,_=asr.transcribe(audio,language="ar",vad_filter=True)
    return "".join([s.text for s in segs]).strip()

def think(text):
    prompt=f"""
تحليل أمر المستخدم بالعربية:
{text}
أعِد JSON يحتوي على:
- intent: الفكرة
- shell: أمر لتنفيذه على macOS
- reason: التفسير
"""
    result=subprocess.run(["ollama","run",OLLAMA_MODEL],input=prompt.encode(),stdout=subprocess.PIPE)
    out=result.stdout.decode()
    try:
        js=json.loads(out[out.index("{"):out.rindex("}")+1])
    except:
        js={"intent":"غير معروف","shell":"echo '❌ لم أفهم'","reason":"تحليل فشل"}
    return js

def execute(cmd):
    print(f"[cyan]🔧 تنفيذ:[/cyan] {cmd}")
    if CONFIRM_EXEC:
        c=input("تنفيذ؟ (y/n): ").strip().lower()
        if c!="y": return
    out=subprocess.run(cmd,shell=True,text=True,capture_output=True)
    print(out.stdout or out.stderr)

def main():
    print("[bold green]🟢 العرّاب يستمع... قل 'العرّاب' ثم أمرك.[/bold green]")
    with sd.InputStream(channels=1,samplerate=SAMPLE_RATE,callback=record_cb):
        while True:
            buf=[]
            for _ in range(2): buf.append(audio_q.get())
            chunk=np.concatenate(buf)
            score=ww.predict(chunk,SAMPLE_RATE)
            if any(v>0.7 for v in score.values()):
                print("[magenta]🎧 تم استدعاء العرّاب[/magenta]")
                audio=listen(6)
                if not audio: continue
                txt=transcribe(audio)
                print(f"[yellow]📜 الأمر:[/yellow] {txt}")
                plan=think(txt)
                print("[blue]🔍 التحليل:[/blue]",plan.get("reason"))
                execute(plan.get("shell"))

if __name__=="__main__":
    main()
EOF

chmod +x alarab_agent.py
source ~/.alarab/bin/activate
python alarab_agent.py
