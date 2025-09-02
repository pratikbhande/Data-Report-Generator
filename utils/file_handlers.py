import os
import logging
import pandas as pd
import numpy as np
import requests
from io import BytesIO, StringIO
from typing import Tuple, Dict, Any, Optional, Union, List
import tempfile
from pathlib import Path
import PyPDF2
import json
from bs4 import BeautifulSoup
import re
import chardet
import openpyxl
import xlrd

from agents.data_processor_agent import DataProcessorAgent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log")
    ]
)

def process_uploaded_file(uploaded_file) -> Tuple[Any, Dict[str, Any]]:
    """
    Process an uploaded file from Streamlit.
    
    Args:
        uploaded_file: The uploaded file object from streamlit.file_uploader
        
    Returns:
        Tuple[Any, Dict[str, Any]]: The processed data and its description
    """
    try:
        file_extension = Path(uploaded_file.name).suffix.lower()
        
        # Create a temporary file to save the uploaded content
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name
        
        # Process based on file type
        if file_extension in ['.csv']:
            # Try to detect encoding
            raw_data = uploaded_file.getvalue()
            encoding_result = chardet.detect(raw_data)
            encoding = encoding_result['encoding']
            
            # Try to detect delimiter
            content_sample = raw_data[:5000].decode(encoding, errors='replace')
            delimiter = detect_delimiter(content_sample)
            
            data = pd.read_csv(temp_path, encoding=encoding, delimiter=delimiter)
            file_type = 'csv'
            
        elif file_extension in ['.xlsx', '.xls']:
            # Check for multiple sheets
            if file_extension == '.xlsx':
                wb = openpyxl.load_workbook(temp_path, read_only=True, data_only=True)
                sheet_names = wb.sheetnames
            else:
                wb = xlrd.open_workbook(temp_path)
                sheet_names = wb.sheet_names()
            
            if len(sheet_names) > 1:
                # Read all sheets into a dictionary of dataframes
                data = {}
                xl = pd.ExcelFile(temp_path)
                for sheet in sheet_names:
                    data[sheet] = pd.read_excel(xl, sheet_name=sheet)
            else:
                # Read as single dataframe
                data = pd.read_excel(temp_path)
            
            file_type = 'excel'
            
        elif file_extension == '.json':
            with open(temp_path, 'r', encoding='utf-8') as f:
                content = f.read()
                data = json.loads(content)
                
                # If the JSON contains a data array that looks like tabular data, convert to DataFrame
                if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                    data = pd.DataFrame(data)
            
            file_type = 'json'
            
        elif file_extension == '.pdf':
            data = extract_text_from_pdf(temp_path)
            
            # Try to detect if the PDF contains tables
            tables = extract_tables_from_pdf(temp_path)
            if tables and len(tables) > 0:
                # If tables were found, add them to the data object
                if isinstance(data, str):
                    data = {
                        'text_content': data,
                        'tables': tables
                    }
                else:
                    data['tables'] = tables
            
            file_type = 'pdf'
            
        elif file_extension in ['.txt', '.md', '.rst']:
            with open(temp_path, 'rb') as f:
                raw_data = f.read()
                encoding_result = chardet.detect(raw_data)
                encoding = encoding_result['encoding']
            
            with open(temp_path, 'r', encoding=encoding, errors='replace') as f:
                data = f.read()
            
            # Try to detect if the text file contains CSV-like data
            content_sample = data[:5000]
            delimiter = detect_delimiter(content_sample)
            if delimiter:
                try:
                    # Try to parse as CSV with the detected delimiter
                    df = pd.read_csv(StringIO(data), delimiter=delimiter)
                    
                    # Check if parsing was successful (at least 2 columns and some rows)
                    if df.shape[1] >= 2 and df.shape[0] > 0:
                        data = df
                        file_type = 'csv'
                    else:
                        file_type = 'text'
                except:
                    file_type = 'text'
            else:
                file_type = 'text'
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        # Clean up the temporary file
        os.unlink(temp_path)
        
        # Process data using the DataProcessorAgent
        processor = DataProcessorAgent()
        data_description = processor.process_data(data, file_type, uploaded_file.name)
        
        return data, data_description
        
    except Exception as e:
        logging.error(f"Error processing uploaded file: {e}")
        raise

def process_url(url: str) -> Tuple[Any, Dict[str, Any]]:
    """
    Process data from a URL.
    
    Args:
        url: The URL to fetch data from
        
    Returns:
        Tuple[Any, Dict[str, Any]]: The processed data and its description
    """
    try:
        # Make the request with a proper user-agent
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Determine the content type from headers
        content_type = response.headers.get('Content-Type', '').lower()
        
        # Determine the type of URL and how to process it
        if url.endswith('.csv') or 'text/csv' in content_type:
            # Try to detect encoding and delimiter
            raw_data = response.content
            encoding_result = chardet.detect(raw_data)
            encoding = encoding_result['encoding']
            
            content_sample = raw_data[:5000].decode(encoding, errors='replace')
            delimiter = detect_delimiter(content_sample)
            
            data = pd.read_csv(BytesIO(raw_data), encoding=encoding, delimiter=delimiter)
            file_type = 'csv'
            
        elif url.endswith(('.xlsx', '.xls')) or 'application/vnd.ms-excel' in content_type or 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' in content_type:
            # Save to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as temp_file:
                temp_file.write(response.content)
                temp_path = temp_file.name
                
            # Check for multiple sheets
            try:
                wb = openpyxl.load_workbook(temp_path, read_only=True, data_only=True)
                sheet_names = wb.sheetnames
                
                if len(sheet_names) > 1:
                    # Read all sheets into a dictionary of dataframes
                    data = {}
                    xl = pd.ExcelFile(temp_path)
                    for sheet in sheet_names:
                        data[sheet] = pd.read_excel(xl, sheet_name=sheet)
                else:
                    # Read as single dataframe
                    data = pd.read_excel(temp_path)
            except:
                # Fallback to basic read
                data = pd.read_excel(BytesIO(response.content))
                
            # Clean up temporary file
            os.unlink(temp_path)
            file_type = 'excel'
            
        elif url.endswith('.json') or 'application/json' in content_type:
            # JSON URL
            data = response.json()
            
            # If the JSON contains a data array that looks like tabular data, convert to DataFrame
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                data = pd.DataFrame(data)
                
            file_type = 'json'
            
        elif url.endswith('.pdf') or 'application/pdf' in content_type:
            # PDF URL
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
                temp_file.write(response.content)
                temp_path = temp_file.name
            
            data = extract_text_from_pdf(temp_path)
            
            # Try to detect if the PDF contains tables
            tables = extract_tables_from_pdf(temp_path)
            if tables and len(tables) > 0:
                # If tables were found, add them to the data object
                if isinstance(data, str):
                    data = {
                        'text_content': data,
                        'tables': tables
                    }
                else:
                    data['tables'] = tables
            
            os.unlink(temp_path)
            file_type = 'pdf'
            
        else:
            # Try to scrape HTML content or detect tables
            data = scrape_web_content(response)
            file_type = 'web'
        
        # Process data using the DataProcessorAgent
        processor = DataProcessorAgent()
        data_description = processor.process_data(data, file_type, url)
        
        return data, data_description
        
    except Exception as e:
        logging.error(f"Error processing URL: {e}")
        raise

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text content from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        str: Extracted text from the PDF
    """
    try:
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n\n"
                
                # Add page separator for better clarity
                if page_num < num_pages - 1:
                    text += "----- Page Break -----\n\n"
        
        return text
        
    except Exception as e:
        logging.error(f"Error extracting text from PDF: {e}")
        raise

def extract_tables_from_pdf(pdf_path: str) -> List[pd.DataFrame]:
    """
    Attempt to extract tables from a PDF file.
    This is a simplified implementation and may not work for all PDFs.
    For production use, consider using libraries like tabula-py.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List[pd.DataFrame]: List of extracted tables as DataFrames
    """
    try:
        # For now, we'll return an empty list
        # In a full implementation, you would use tabula-py or similar library
        # to extract tables from the PDF
        return []
    except Exception as e:
        logging.error(f"Error extracting tables from PDF: {e}")
        return []

def scrape_web_content(response) -> Union[pd.DataFrame, Dict[str, Any], str]:
    """
    Scrape content from a web page, attempting to detect tables.
    
    Args:
        response: The requests response object
        
    Returns:
        Union[pd.DataFrame, Dict[str, Any], str]: Extracted content
    """
    try:
        # Try to parse HTML tables first
        tables = pd.read_html(response.text)
        
        if tables and len(tables) > 0:
            if len(tables) == 1:
                # Return the single table if only one is found
                return tables[0]
            else:
                # Return a dictionary of tables if multiple are found
                return {f"table_{i+1}": table for i, table in enumerate(tables)}
        
        # If no tables, extract text content
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Create a structured content object
        structured_content = {
            'title': get_page_title(soup),
            'meta_description': get_meta_description(soup),
            'headers': get_headers(soup),
            'full_text': get_clean_text(soup),
            'links': get_links(soup, response.url)
        }
        
        return structured_content
        
    except Exception as e:
        logging.error(f"Error scraping web content: {e}")
        
        # Return raw text as fallback
        try:
            return response.text
        except:
            raise

def detect_delimiter(content_sample: str) -> str:
    """
    Detect the delimiter used in a CSV-like string.
    
    Args:
        content_sample: A sample of the CSV content
        
    Returns:
        str: Detected delimiter or comma as default
    """
    # Common delimiters to check
    delimiters = [',', ';', '\t', '|', ':']
    counts = {}
    
    # Count occurrences of each delimiter in the sample
    for delimiter in delimiters:
        counts[delimiter] = content_sample.count(delimiter)
    
    # Find the most common delimiter
    most_common = max(counts, key=counts.get)
    
    # If the most common delimiter appears at least once per line on average, use it
    lines = content_sample.split('\n')
    if counts[most_common] >= len(lines):
        return most_common
    
    # Default to comma
    return ','

def get_page_title(soup: BeautifulSoup) -> str:
    """Extract the title of a webpage."""
    title_tag = soup.find('title')
    return title_tag.get_text() if title_tag else ""

def get_meta_description(soup: BeautifulSoup) -> str:
    """Extract the meta description of a webpage."""
    meta_tag = soup.find('meta', attrs={'name': 'description'})
    return meta_tag.get('content', "") if meta_tag else ""

def get_headers(soup: BeautifulSoup) -> Dict[str, List[str]]:
    """Extract the headings from a webpage, organized by level."""
    headers = {}
    for level in range(1, 7):
        tags = soup.find_all(f'h{level}')
        headers[f'h{level}'] = [tag.get_text().strip() for tag in tags]
    return headers

def get_clean_text(soup: BeautifulSoup) -> str:
    """Extract clean text content from a webpage."""
    # Remove script and style elements
    for script_or_style in soup(['script', 'style']):
        script_or_style.extract()
    
    # Get text
    text = soup.get_text()
    
    # Break into lines and remove leading and trailing space on each
    lines = (line.strip() for line in text.splitlines())
    # Break multi-headlines into a line each
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    # Remove blank lines
    text = '\n'.join(chunk for chunk in chunks if chunk)
    
    return text

def get_links(soup: BeautifulSoup, base_url: str) -> List[Dict[str, str]]:
    """Extract links from a webpage."""
    links = []
    for a_tag in soup.find_all('a', href=True):
        links.append({
            'text': a_tag.get_text().strip(),
            'href': a_tag['href'],
            'absolute_url': make_absolute_url(a_tag['href'], base_url)
        })
    return links

def make_absolute_url(href: str, base_url: str) -> str:
    """Convert a relative URL to an absolute URL."""
    if href.startswith('http'):
        return href
    
    # Add base url domain if link starts with /
    if href.startswith('/'):
        # Extract domain from base_url
        domain_match = re.match(r'(https?://[^/]+)', base_url)
        if domain_match:
            return domain_match.group(1) + href
    
    # Handle relative URLs
    base_parts = base_url.split('/')
    # If the URL doesn't end with /, remove the last part
    if not base_url.endswith('/'):
        base_parts.pop()
    
    # Handle parent directory references
    while href.startswith('../'):
        href = href[3:]
        if len(base_parts) > 3:  # Don't go above domain
            base_parts.pop()
    
    return '/'.join(base_parts) + '/' + href