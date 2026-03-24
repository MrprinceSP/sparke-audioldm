import torch
import numpy as np
import scipy.io.wavfile
import os
import sys
# --- ULTIMATE WINDOWS STABILITY PATCH ---
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import huggingface_hub.file_download
original_chmod_and_replace = huggingface_hub.file_download._chmod_and_replace

def patched_chmod_and_replace(src, dst):
    # Removes illegal quotes and prevents Windows filename errors
    clean_dst = dst.replace('"', '')
    return original_chmod_and_replace(src, clean_dst)

# Overwrite the internal methods
huggingface_hub.file_download._chmod_and_replace = patched_chmod_and_replace

# Disable file locks globally
try:
    from filelock import FileLock
    FileLock.acquire = lambda self, *args, **kwargs: None
    print("🔓 Windows stability patches applied (Filenames + Locks).")
except ImportError:
    pass
# ---------------------------------------

# 1. IMPORT THE SPARKE PIPELINE
# The package should be installed in the active environment (pip install -e ../sparke-audioldm)
try:
    from audioldm_sparke import SPARKEGuidedAudioLDMPipeline
    print("✅ SPARKE Pipeline module found!")
except Exception as e:
    print("❌ ERROR: Failed to import SPARKE pipeline module.")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 2. SETUP PIPELINE
model_id = r"C:\Users\sepan\audioldm_weights"
print("📦 Loading SPARKE-Guided AudioLDM to RTX 4070...")

# Initialize with your specific diversity config
pipe = SPARKEGuidedAudioLDMPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    resume_download=True,  # Add this to help finish the interrupted files
    rke_guidance_config={
        "guidance_scale": 1.0, 
        "diversity_weight": 0.1,
        "temporal_weight": 0.3,
        "spectral_weight": 0.7,
    }
)
# Move to GPU
pipe.to(device="cuda", dtype=torch.float32)

# ADDED SAFETY PATCH: Fixes the 'Long and Float' dtype mismatch error
if hasattr(pipe.unet.config, "num_class_embeds"):
    pipe.unet.config.num_class_embeds = None
# 3. PROMPTS

prompts = [
    "1920s swing jazz, scratchy vinyl record, upbeat brass section, fast tempo",
    "1950s bebop, high-speed acoustic bass and frantic saxophone improvisation",
    "Modern jazz fusion, electric guitar with chorus effect, tight funk drumming",
    "Smooth lounge jazz, very slow tempo, smoky atmosphere, 1960s recording",
    "Contemporary cinematic jazz, deep reverb, melancholic piano melody",
    "Solo jazz piano, complex chords, stride style, no other instruments",
    "Jazz drum solo, focus on cymbals and snares, rhythmic complexity",
    "Acoustic jazz trio, double bass, piano, and brushed drums",
    "Big band jazz, massive horn section, loud and energetic",
    "Solo gypsy jazz guitar, fast picking, acoustic wood body sound",
    "Dark, noir jazz, solo trumpet with heavy reverb, rainy street atmosphere",
    "Upbeat Bossa Nova, nylon string guitar, light percussion, sunny feel",
    "Avant-garde free jazz, dissonant piano, chaotic rhythms, experimental",
    "Soul-jazz, groovy Hammond organ, bluesy electric guitar",
    "Ethereal vocal jazz, scat singing, soft background accompaniment",
    "Jazz band playing in a massive stone cathedral, long echo tails",
    "Intimate jazz club recording, sounds of clinking glasses and distant chatter",
    "Street performer playing a saxophone in a subway tunnel, metallic echoes",
    "Jazz quintet, very wide stereo separation, professional studio mastering",
    "Low-fidelity bedroom jazz, muffled sound, warm tape hiss"
]

negative_prompt = "distorted, clipping, muffled, noise, static"

output_dir = "jazz_diversity_sparke_test"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"🚀 Generating {len(prompts)} SPARKE-enhanced files...")

# 4. GENERATION LOOP
for i, p in enumerate(prompts):
    print(f"\n🎬 [{i+1}/20] Sparking: {p[:50]}...")
    
    # Generate with SPARKE guidance (no negative_prompt support in this pipeline)
    result = pipe(
        prompt=p,
        audio_length_in_s=20.0,
        num_inference_steps=35,
        guidance_scale=4.5,
        diversity_guidance_scale=1.0, 
        num_waveforms_per_prompt=1
    )
    
    # Access the audio from result
    audio = result.audio
    
    # Ensure it's in the right format for saving
    if torch.is_tensor(audio):
        audio = audio.cpu().numpy()
    
    # Handle multi-dimensional output if necessary (squeeze to 1D)
    if audio.ndim > 1:
        audio = audio.flatten()

    filename = os.path.join(output_dir, f"sparke_jazz_{i+1:02d}.wav")
    scipy.io.wavfile.write(filename, rate=16000, data=audio)
    print(f"✅ Saved {filename}")

print("\n✨ FINISHED! Your SPARKE jazz library is ready.")