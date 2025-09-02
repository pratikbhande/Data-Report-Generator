import logging
from typing import Dict, Any, Tuple, Optional
import pandas as pd
from .base_agent import BaseAgent
from prompts.data_processing_prompts import DATA_PROCESSING_PROMPT

class DataProcessorAgent(BaseAgent):
    """Agent responsible for processing and understanding different data formats."""
    
    def __init__(self, model_name: str = "gemini-1.5-flash", temperature: float = 0.3):
        """Initialize the data processor agent with a lower temperature for precision."""
        super().__init__(model_name=model_name, temperature=temperature)
        logging.info("DataProcessorAgent initialized")
    
    def process_data(self, 
                     data: Any, 
                     file_type: str, 
                     file_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Process and analyze the input data to provide insights.
        
        Args:
            data: The data to process (DataFrame, dict, etc.)
            file_type: The type of file (csv, xlsx, pdf, url, etc.)
            file_name: The name of the file (if applicable)
            
        Returns:
            Dict[str, Any]: A dictionary with data insights and metadata
        """
        try:
            # Get basic data description
            data_description = self._get_data_description(data, file_type, file_name)
            
            # For structured data (DataFrame), get more detailed insights
            if isinstance(data, pd.DataFrame):
                data_description.update(self._analyze_dataframe(data))
            
            # For unstructured data (PDF, text), get content insights
            elif file_type == "pdf" or file_type == "text":
                data_description.update(self._analyze_text_content(data))
            
            # Use the AI to get deeper insights about the data
            enriched_description = self._enrich_data_description(data_description, data)
            data_description.update(enriched_description)
            
            logging.info(f"Successfully processed {file_type} data")
            return data_description
            
        except Exception as e:
            logging.error(f"Error processing data: {e}")
            return {
                "type": file_type,
                "error": str(e),
                "structure": "unknown",
                "insights": "Failed to analyze data due to an error."
            }
    
    def _get_data_description(self, 
                             data: Any, 
                             file_type: str, 
                             file_name: Optional[str] = None) -> Dict[str, Any]:
        """Get basic description of the data."""
        description = {
            "type": file_type,
            "file_name": file_name,
            "structure": self._determine_structure(data)
        }
        
        return description
    
    def _determine_structure(self, data: Any) -> str:
        """Determine the structure of the data."""
        if isinstance(data, pd.DataFrame):
            return "tabular"
        elif isinstance(data, dict):
            return "dictionary"
        elif isinstance(data, str):
            return "text"
        elif isinstance(data, list):
            return "list"
        else:
            return f"unknown ({type(data).__name__})"
    
    def _analyze_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze a pandas DataFrame to extract metadata and statistics."""
        analysis = {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "column_names": df.columns.tolist(),
            "column_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_values": df.isnull().sum().to_dict(),
            "sample_data": df.head(5).to_dict() if not df.empty else {}
        }
        
        # Try to identify numeric vs categorical columns
        numeric_columns = df.select_dtypes(include=['number']).columns.tolist()
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_columns = df.select_dtypes(include=['datetime']).columns.tolist()
        
        analysis["numeric_columns"] = numeric_columns
        analysis["categorical_columns"] = categorical_columns
        analysis["datetime_columns"] = datetime_columns
        
        # Get summary statistics for numeric columns
        if numeric_columns:
            analysis["summary_statistics"] = df[numeric_columns].describe().to_dict()
        
        return analysis
    
    def _analyze_text_content(self, content: str) -> Dict[str, Any]:
        """Analyze text content (e.g., from PDFs)."""
        analysis = {
            "length": len(content),
            "preview": content[:500] + ("..." if len(content) > 500 else ""),
            "structure": "text"
        }
        
        # Additional text analysis could be added here
        # e.g., detect if it's a table in text format, structured document, etc.
        
        return analysis
    
    def _enrich_data_description(self, 
                                description: Dict[str, Any], 
                                data: Any) -> Dict[str, Any]:
        """Use the AI to get deeper insights about the data."""
        try:
            # Prepare a sample of the data
            if isinstance(data, pd.DataFrame):
                data_sample = data.head(10).to_string()
            elif isinstance(data, dict) or isinstance(data, list):
                import json
                data_sample = json.dumps(data)[:1000]  # First 1000 chars
            elif isinstance(data, str):
                data_sample = data[:1000]
            else:
                data_sample = str(data)[:1000]
            
            # Format the prompt
            prompt = self.format_prompt(
                DATA_PROCESSING_PROMPT,
                data_type=description["type"],
                data_structure=description["structure"],
                data_sample=data_sample,
                metadata=str(description)
            )
            
            # Get response from the model
            response = self.get_response(prompt)
            
            # Parse the response into a structured format
            # The response should be in a format we can parse (e.g., JSON or key: value pairs)
            enriched_data = self._parse_ai_insights(response)
            
            return enriched_data
            
        except Exception as e:
            logging.error(f"Error enriching data description: {e}")
            return {"ai_insights": "Failed to generate AI insights: " + str(e)}
    
    def _parse_ai_insights(self, response: str) -> Dict[str, Any]:
        """Parse the AI's response into a structured format."""
        insights = {}
        
        # Try to extract key-value pairs or sections from the response
        lines = response.split("\n")
        current_section = "general"
        insights[current_section] = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if this is a new section header
            if line.endswith(":") and len(line) < 50:
                current_section = line[:-1].lower()
                insights[current_section] = []
            else:
                # Check if this is a key-value pair
                if ": " in line and len(line.split(": ")[0]) < 50:
                    key, value = line.split(": ", 1)
                    insights[key.strip()] = value.strip()
                else:
                    # Otherwise, add to the current section
                    insights[current_section].append(line)
        
        # Convert list sections to strings
        for key, value in insights.items():
            if isinstance(value, list):
                insights[key] = "\n".join(value)
        
        return {"ai_insights": insights}
