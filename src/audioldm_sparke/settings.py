"""
Configuration settings for SPARKE AudioLDM generation.
Adjust paths to your local model and dataset directories.
"""

# Model Paths - AudioLDM Models
AUDIOLDM_SMALL_MODEL = "/media/student/data/models/AudioLDM/audioldm-s-full/"
AUDIOLDM_MEDIUM_MODEL = "/media/student/data/models/AudioLDM/audioldm-m-full/"
AUDIOLDM_LARGE_MODEL = "/media/student/data/models/AudioLDM/audioldm-l-full/"
AUDIOLDM_FULL_VOCALS_MODEL = "/media/student/data/models/AudioLDM/audioldm-full-vocals/"

# Default model checkpoints (Hugging Face model IDs)
VAE_MODEL_PATH = "cvssp/audioldm"  # used by AudioLDMVAE if no path supplied
UNET_MODEL_PATH = "cvssp/audioldm"  # used by AudioLDMDiffusionUNet if no path supplied

# Feature Extractor & Encoders
CLAP_MODEL_PATH = "laion/clap-htsat-fused"
CLAP_TOKENIZER_PATH = "laion/clap-htsat-fused"

# AudioLDM text embedding dimension (project CLAP embeddings into this size)
TEXT_EMBEDDING_DIM = 768  # adjust if your AudioLDM model uses a different embedding size

# VAE Configuration
VAE_LATENT_DIM = 64
VAE_DOWNSAMPLE_FACTOR = 320  # AudioLDM VAE compression factor

# Dataset Paths
DATASET_DIR = '/media/student/data/datasets/audio/'
AUDIO_DATA_INDEX = f'{DATASET_DIR}index.csv'
GENERATED_AUDIO_DIR = './generated_audio/'

# Audio Configuration
SAMPLE_RATE = 16000
CHANNELS = 1
MAX_DURATION = 10.24  # seconds (AudioLDM default)
MIN_DURATION = 2.56   # seconds
AUDIO_FORMAT = "wav"
BIT_DEPTH = 16

# Mel-Spectrogram Configuration (for latent representations)
N_FFT = 1024
N_MELS = 64
HOP_LENGTH = 160
WIN_LENGTH = 1024
FMIN = 0
FMAX = 8000

# RKE Guidance Configuration
DEFAULT_KERNEL = "gaussian"
DEFAULT_SIGMA_LATENT = 0.8
DEFAULT_SIGMA_TEXT = 0.35
DEFAULT_GUIDANCE_FREQ = 10

# CLAP Text Embedding Configuration
MAX_TEXT_LENGTH = 512
CLAP_EMBEDDING_DIM = 512

# Diffusion Configuration
NUM_INFERENCE_STEPS = 200  # AudioLDM default
GUIDANCE_SCALE = 3.5       # AudioLDM default

# Proxy Configuration (if behind corporate firewall)
proxies = {
    "http": "http://proxy.cse.cuhk.edu.hk:8000",
    "https": "http://proxy.cse.cuhk.edu.hk:8000",
}

# Audio Categories for conditioning
AUDIO_CATEGORIES = {
    'nature': ['rain', 'wind', 'thunder', 'ocean', 'forest', 'birds'],
    'urban': ['traffic', 'city', 'construction', 'crowd', 'vehicles'],
    'music': ['piano', 'guitar', 'drums', 'orchestra', 'electronic', 'jazz'],
    'human': ['speech', 'laughter', 'footsteps', 'applause', 'singing'],
    'mechanical': ['engine', 'machinery', 'tools', 'appliances', 'vehicles'],
}

# Device Configuration
USE_GPU = True
DEVICE = "cuda" if USE_GPU else "cpu"
TORCH_DTYPE = "float16" if USE_GPU else "float32"

# Benchmark Configuration
BENCHMARK_OUTPUT_DIR = "./benchmark_results/"
BENCHMARK_BATCH_SIZES = [1, 2, 4]
BENCHMARK_DURATIONS = [5.12, 10.24]
BENCHMARK_MODELS = ["audioldm-s-full", "audioldm-m-full", "audioldm-l-full"]

# Logging Configuration
LOG_DIR = "./logs/"
LOG_LEVEL = "INFO"
SAVE_INTERMEDIATES = False  # Save intermediate audio during generation

# Generation Configuration
DEFAULT_NUM_SAMPLES = 4
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = 250
DEFAULT_TOP_P = 0.8

# Quality Metrics
COMPUTE_FAD = True      # Fréchet Audio Distance
COMPUTE_KL = True       # KL Divergence between distributions
COMPUTE_IS = True       # Inception Score (audio version)
