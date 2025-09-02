"""
Configuration settings for the Data Report Generator application.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

# Basic application information
APP_TITLE = "AI Data Report Generator"
APP_DESCRIPTION = """
Upload your data file or provide a URL to generate AI-powered analysis and downloadable reports. 
This tool can analyze CSVs, Excel files, PDFs, and data from URLs.
"""

SIDEBAR_INFO = """
This application uses AI to analyze data and generate comprehensive reports.

How it works:
1. Upload your data file or provide a URL
2. Specify what you want to analyze
3. Get AI-generated analysis and visualizations
4. Download a professional PDF report

Supported file types:
- CSV
- Excel (XLSX, XLS)
- PDF
- Data from URLs
"""

# Default file paths
DEFAULT_TEMP_DIR = Path("temp")
DEFAULT_REPORTS_DIR = Path("reports")

# Ensure directories exist
DEFAULT_TEMP_DIR.mkdir(exist_ok=True)
DEFAULT_REPORTS_DIR.mkdir(exist_ok=True)

# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DEFAULT_MODEL = "gemini-1.5-flash"
DEFAULT_TEMPERATURE = 0.5

# Maximum file sizes (in MB)
MAX_UPLOAD_SIZE_MB = 100
MAX_PDF_SIZE_MB = 50

# Code execution timeout (in seconds)
CODE_EXECUTION_TIMEOUT = 60

# Enable/disable features
ENABLE_CODE_EXECUTION = True
ENABLE_PDF_GENERATION = True
ENABLE_URL_FETCHING = True

# Security settings
ALLOWED_IMPORT_MODULES = [
    "pandas", "numpy", "matplotlib", "seaborn", "scipy", "statsmodels",
    "sklearn", "nltk", "re", "datetime", "time", "json", "math", "random",
    "collections", "itertools", "warnings", "plotly"
]

# File handling settings
FILE_HANDLERS = {
    "csv": {"function": "read_csv", "module": "pandas"},
    "xlsx": {"function": "read_excel", "module": "pandas"},
    "xls": {"function": "read_excel", "module": "pandas"},
    "json": {"function": "read_json", "module": "pandas"},
    "pdf": {"function": "extract_text_from_pdf", "module": "utils.file_handlers"}
}

# Agent settings
AGENT_SETTINGS = {
    "data_processor": {
        "model": DEFAULT_MODEL,
        "temperature": 0.3
    },
    "code_generator": {
        "model": DEFAULT_MODEL,
        "temperature": 0.4
    },
    "report_generator": {
        "model": DEFAULT_MODEL,
        "temperature": 0.7
    }
}

# Additional app settings
SESSION_STATE_KEYS = [
    "data", "data_source", "generated_code", "code_execution_result",
    "report_content", "pdf_data", "data_description", "processing_status"
]
