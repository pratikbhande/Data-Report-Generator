"""
Utility modules for the Data Report Generator.

This package contains utilities for file handling, code execution,
PDF generation, and data visualization.
"""

from .file_handlers import process_uploaded_file, process_url, extract_text_from_pdf, scrape_web_content
from .code_executor import execute_python_code, validate_code_safety
from .pdf_generator import generate_pdf
from .data_visualization import (
    create_basic_plots, 
    create_time_series_plots,
    create_categorical_analysis,
    figures_to_html,
    save_figures
)

__all__ = [
    'process_uploaded_file',
    'process_url',
    'extract_text_from_pdf',
    'scrape_web_content',
    'execute_python_code',
    'validate_code_safety',
    'generate_pdf',
    'create_basic_plots',
    'create_time_series_plots',
    'create_categorical_analysis',
    'figures_to_html',
    'save_figures'
]