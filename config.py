from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# Data Configuration
DATA_PATH = "dataset/PMC-Patients.csv"
OUTPUT_DIR = "outputs"
REPORTS_DIR = "outputs/reports"
CHARTS_DIR = "outputs/charts"

# Model Configuration
MODEL_NAME = "gemini-2.0-flash-exp"
MODEL_PROVIDER = "google_genai"
TEMPERATURE = 0.7
MAX_TOKENS = 2048

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

# Analysis Configuration
TOP_CONDITIONS = 10
SIMILARITY_THRESHOLD = 0.7
AGE_BINS = [0, 18, 35, 50, 65, 100]
AGE_LABELS = ['Pediatric', 'Young Adult', 'Adult', 'Senior', 'Elderly']