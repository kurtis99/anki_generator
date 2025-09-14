import whisper
import torch
import sys
from yt_dlp import YoutubeDL
from tqdm import tqdm
import torchaudio

def download_audio(url, out='video_audio.mp3'):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': out,
        'quiet': True,
        'overwrites' : True
    }
    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out

def get_audio_duration(audio_path):
    info = torchaudio.info(audio_path)
    return info.num_frames / info.sample_rate

def transcribe_with_progress(audio_path, model_name="turbo", language="de"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=device)

    print("⏳ Transcribing... This may take a few minutes.\n")
    result = model.transcribe(audio_path, language=language, verbose=False)

    total_duration = get_audio_duration(audio_path)

    with open("transcript.txt", "w+", encoding="utf-8") as f:
        for segment in tqdm(result["segments"], desc="🔁 Progress", unit="segment"):
            start = segment["start"]
            end = segment["end"]
            text = segment["text"]

            # Optional: Print each line with timestamps
            print(f"[{start:6.1f} → {end:6.1f}] {text}")

            f.write(text + "\n")

    print("\n✅ Transcript saved to transcript.txt")

def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe_youtube.py <YouTube_URL>")
        sys.exit(1)

    url = sys.argv[1]
    audio_path = download_audio(url, out="video_audio.mp3")
    transcribe_with_progress(audio_path)


if __name__ == "__main__":
    main()
