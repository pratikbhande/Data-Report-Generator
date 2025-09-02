import logging
from typing import Dict, Any, Optional, List
import pandas as pd
import json
from .base_agent import BaseAgent
from prompts.code_generation_prompts import CODE_GENERATION_PROMPT

class CodeGeneratorAgent(BaseAgent):
    """Agent responsible for generating Python code for data analysis."""
    
    def __init__(self, model_name: str = "gemini-1.5-flash", temperature: float = 0.4):
        """Initialize the code generator agent with a lower temperature for more precise code."""
        super().__init__(model_name=model_name, temperature=temperature)
        logging.info("CodeGeneratorAgent initialized")
    
    def generate_code(self, 
                      query: str, 
                      data_description: Dict[str, Any], 
                      data_sample: Any) -> str:
        """
        Generate Python code for analyzing the data based on the user's query.
        
        Args:
            query: The user's analysis request/query
            data_description: Metadata about the dataset
            data_sample: A sample of the data (first few rows or preview)
            
        Returns:
            str: Generated Python code for analysis
        """
        try:
            # Extract detailed column information if data_sample is a DataFrame
            column_info = self._extract_column_details(data_sample)
            
            # Format the prompt with the query, data information, and column details
            prompt = self.format_prompt(
                CODE_GENERATION_PROMPT,
                query=query,
                data_type=data_description.get("type", "unknown"),
                data_structure=data_description.get("structure", "unknown"),
                columns=column_info['column_details'],
                column_names=column_info['column_names'],
                column_dtypes=column_info['column_dtypes'],
                numeric_columns=column_info['numeric_columns'],
                categorical_columns=column_info['categorical_columns'],
                datetime_columns=column_info['datetime_columns'],
                sample_data=column_info['sample_data_str']
            )
            
            # Get response from the model
            response = self.get_response(prompt)
            
            # Extract the code from the response
            # Gemini sometimes wraps code in markdown code blocks
            code = self._extract_python_code(response)
            
            logging.info("Successfully generated analysis code")
            return code
            
        except Exception as e:
            logging.error(f"Error generating code: {e}")
            raise  # Re-raise the exception as per user request - no fallback code
    
    def _extract_column_details(self, data_sample: Any) -> Dict[str, Any]:
        """
        Extract detailed column information from a DataFrame.
        
        Args:
            data_sample: Data sample, potentially a DataFrame
            
        Returns:
            Dict[str, Any]: Dictionary containing detailed column information
        """
        result = {
            'column_details': "No column information available - data is not a DataFrame",
            'column_names': "[]",
            'column_dtypes': "{}",
            'numeric_columns': "[]",
            'categorical_columns': "[]", 
            'datetime_columns': "[]",
            'sample_data_str': str(data_sample)[:1000]
        }
        
        if isinstance(data_sample, pd.DataFrame):
            # Get column names and types
            column_names = data_sample.columns.tolist()
            column_types = {col: str(dtype) for col, dtype in zip(column_names, data_sample.dtypes)}
            
            # Identify column categories
            numeric_cols = data_sample.select_dtypes(include=['number']).columns.tolist()
            categorical_cols = data_sample.select_dtypes(include=['object', 'category']).columns.tolist()
            datetime_cols = data_sample.select_dtypes(include=['datetime']).columns.tolist()
            
            # Create detailed column information
            column_details = []
            for col in column_names:
                # Get column stats
                stats = {}
                try:
                    if col in numeric_cols:
                        stats = {
                            'min': float(data_sample[col].min()) if not data_sample[col].isna().all() else None,
                            'max': float(data_sample[col].max()) if not data_sample[col].isna().all() else None,
                            'mean': float(data_sample[col].mean()) if not data_sample[col].isna().all() else None,
                            'median': float(data_sample[col].median()) if not data_sample[col].isna().all() else None,
                            'std': float(data_sample[col].std()) if not data_sample[col].isna().all() else None,
                            'missing': int(data_sample[col].isna().sum()),
                            'missing_pct': float(data_sample[col].isna().sum() / len(data_sample))
                        }
                    elif col in categorical_cols:
                        # Get value counts for categorical columns (top 5)
                        value_counts = data_sample[col].value_counts().head(5).to_dict()
                        stats = {
                            'unique_values': int(data_sample[col].nunique()),
                            'top_values': value_counts,
                            'missing': int(data_sample[col].isna().sum()),
                            'missing_pct': float(data_sample[col].isna().sum() / len(data_sample))
                        }
                    elif col in datetime_cols:
                        stats = {
                            'min': str(data_sample[col].min()) if not data_sample[col].isna().all() else None,
                            'max': str(data_sample[col].max()) if not data_sample[col].isna().all() else None,
                            'missing': int(data_sample[col].isna().sum()),
                            'missing_pct': float(data_sample[col].isna().sum() / len(data_sample))
                        }
                except Exception as e:
                    # Handle any errors in stats calculation
                    stats = {'error': str(e)}
                
                # Create column detail
                column_details.append({
                    'name': col,
                    'dtype': str(data_sample[col].dtype),
                    'category': 'numeric' if col in numeric_cols else ('categorical' if col in categorical_cols else ('datetime' if col in datetime_cols else 'other')),
                    'stats': stats
                })
            
            # Format column details for prompt
            column_details_str = self._format_column_details(column_details)
            
            # Format sample data
            sample_data_str = data_sample.head(5).to_string()
            
            # Update result
            result.update({
                'column_details': column_details_str,
                'column_names': json.dumps(column_names),
                'column_dtypes': json.dumps(column_types),
                'numeric_columns': json.dumps(numeric_cols),
                'categorical_columns': json.dumps(categorical_cols),
                'datetime_columns': json.dumps(datetime_cols),
                'sample_data_str': sample_data_str
            })
        
        return result
    
    def _format_column_details(self, column_details: List[Dict[str, Any]]) -> str:
        """
        Format column details for the prompt.
        
        Args:
            column_details: List of column detail dictionaries
            
        Returns:
            str: Formatted column details
        """
        formatted_details = []
        
        for col in column_details:
            # Basic column info
            col_info = f"- {col['name']} ({col['dtype']}): {col['category']} column"
            
            # Add statistics based on column type
            if col['category'] == 'numeric':
                stats = col['stats']
                if 'error' not in stats:
                    stats_info = []
                    if stats['min'] is not None:
                        stats_info.append(f"min={stats['min']:.2f}")
                    if stats['max'] is not None:
                        stats_info.append(f"max={stats['max']:.2f}")
                    if stats['mean'] is not None:
                        stats_info.append(f"mean={stats['mean']:.2f}")
                    if stats['median'] is not None:
                        stats_info.append(f"median={stats['median']:.2f}")
                    if stats['missing'] > 0:
                        stats_info.append(f"missing={stats['missing']} ({stats['missing_pct']:.1%})")
                    
                    if stats_info:
                        col_info += f"\n  • Stats: {', '.join(stats_info)}"
            
            elif col['category'] == 'categorical':
                stats = col['stats']
                if 'error' not in stats:
                    col_info += f"\n  • Unique values: {stats['unique_values']}"
                    if stats['top_values']:
                        col_info += f"\n  • Top values: " + ", ".join([f"{k} ({v})" for k, v in list(stats['top_values'].items())[:3]])
                    if stats['missing'] > 0:
                        col_info += f"\n  • Missing: {stats['missing']} ({stats['missing_pct']:.1%})"
            
            elif col['category'] == 'datetime':
                stats = col['stats']
                if 'error' not in stats:
                    date_info = []
                    if stats['min'] is not None:
                        date_info.append(f"earliest={stats['min']}")
                    if stats['max'] is not None:
                        date_info.append(f"latest={stats['max']}")
                    if stats['missing'] > 0:
                        date_info.append(f"missing={stats['missing']} ({stats['missing_pct']:.1%})")
                    
                    if date_info:
                        col_info += f"\n  • Range: {', '.join(date_info)}"
            
            formatted_details.append(col_info)
        
        return "\n".join(formatted_details)
    
    def _extract_python_code(self, response: str) -> str:
        """Extract Python code from the model response, handling markdown code blocks."""
        # Check if the response contains Python code blocks
        if "```python" in response:
            # Extract code between Python code blocks
            code_blocks = response.split("```python")
            code = ""
            for block in code_blocks[1:]:  # Skip the part before the first ```python
                if "```" in block:
                    code += block.split("```")[0] + "\n"
                else:
                    code += block
            return code.strip()
        elif "```" in response:
            # Extract code between generic code blocks
            code_blocks = response.split("```")
            if len(code_blocks) > 1:
                return code_blocks[1].strip()
        
        # If no code blocks found, return the whole response
        # (filtering out any non-code instructions)
        return self._clean_response_for_code(response)
    
    def _clean_response_for_code(self, response: str) -> str:
        """Clean the response to keep only executable Python code."""
        lines = response.split("\n")
        code_lines = []
        in_code = False
        
        for line in lines:
            if line.strip().startswith("import ") or line.strip().startswith("from "):
                in_code = True
            
            if in_code:
                code_lines.append(line)
        
        # If no imports were found, return the original with a warning comment
        if not code_lines:
            return "# Note: No clear Python imports found in the generated code\n\n" + response
        
        return "\n".join(code_lines)