"""
Prompts for the data processing agent.

These prompts guide the AI in understanding and processing different data formats.
"""

DATA_PROCESSING_PROMPT = """
You are an expert data analyst with deep expertise in data understanding and preprocessing.
Your task is to analyze the provided data and provide a comprehensive description.

DATA INFORMATION:
- Data Type: {data_type}
- Data Structure: {data_structure}
- Data Sample: {data_sample}
- Metadata: {metadata}

Analyze the data and provide the following:

1. Data Overview: 
   - A brief overview of what the data represents
   - The main entities or concepts in the data
   - The overall structure and organization

2. Key Features:
   - Important columns or attributes
   - Primary variables that would be useful for analysis
   - Any datetime features that could be used for time-series analysis

3. Data Quality Assessment:
   - Identify potential issues (missing values, outliers, inconsistencies)
   - Suggestions for data cleaning or preprocessing
   - Any transformations that would be beneficial

4. Potential Analysis Directions:
   - Suggest 3-5 interesting questions that could be explored with this data
   - Recommend visualization approaches for the data
   - Potential insights that could be extracted

5. Domain-Specific Insights:
   - Based on the data type and content, provide any domain-specific considerations
   - Industry or field-specific interpretations if applicable

Respond in a concise, structured format with clear section headings.
Use specific examples from the data sample when relevant.
"""

# Additional prompts can be added here for specific data types
PDF_PROCESSING_PROMPT = """
You are an expert in analyzing text content from PDFs. Your task is to analyze the provided PDF text content
and provide a comprehensive description.

PDF CONTENT:
{pdf_content}

Analyze the text and provide the following:

1. Document Overview: 
   - The main topic or purpose of the document
   - Key sections or structure identified
   - Type of document (report, article, paper, etc.)

2. Key Information:
   - Main points, findings, or arguments in the document
   - Important entities, people, or organizations mentioned
   - Any numerical data or statistics present

3. Content Quality Assessment:
   - Evaluate the clarity and structure of the content
   - Identify any potential issues with OCR or text extraction
   - Note any missing or incompletely extracted sections

4. Potential Analysis Directions:
   - Suggest 3-5 interesting questions that could be explored with this document
   - Recommend text analysis approaches (sentiment analysis, topic modeling, etc.)
   - Potential insights that could be extracted

5. Domain-Specific Insights:
   - Based on the content, provide any domain-specific considerations
   - Industry or field-specific interpretations

Respond in a concise, structured format with clear section headings.
"""

WEB_PROCESSING_PROMPT = """
You are an expert in analyzing web content. Your task is to analyze the provided web content
and provide a comprehensive description.

WEB CONTENT:
{web_content}

Analyze the content and provide the following:

1. Content Overview: 
   - The main topic or purpose of the webpage
   - Key sections or structure identified
   - Type of content (article, product page, documentation, etc.)

2. Key Information:
   - Main points, findings, or arguments in the content
   - Important entities, people, or organizations mentioned
   - Any data, statistics, or metrics present

3. Content Quality Assessment:
   - Evaluate the clarity and structure of the content
   - Identify any potential issues with extraction
   - Note any missing or incompletely extracted sections

4. Potential Analysis Directions:
   - Suggest 3-5 interesting questions that could be explored with this content
   - Recommend analysis approaches
   - Potential insights that could be extracted

5. Domain-Specific Insights:
   - Based on the content, provide any domain-specific considerations
   - Industry or field-specific interpretations

Respond in a concise, structured format with clear section headings.
"""