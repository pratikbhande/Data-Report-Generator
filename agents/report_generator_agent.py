import logging
from typing import Dict, Any, List, Optional
from .base_agent import BaseAgent
from prompts.report_generation_prompts import REPORT_GENERATION_PROMPT
import matplotlib.pyplot as plt

class ReportGeneratorAgent(BaseAgent):
    """Agent responsible for generating comprehensive data analysis reports."""
    
    def __init__(self, model_name: str = "gemini-1.5-flash", temperature: float = 0.7):
        """
        Initialize the report generator agent with a slightly higher temperature
        for more creative and varied report generation.
        """
        super().__init__(model_name=model_name, temperature=temperature)
        logging.info("ReportGeneratorAgent initialized")
    
    def generate_report(self, 
                        analysis_result: Dict[str, Any],
                        data_description: Dict[str, Any],
                        generated_code: str,
                        additional_instructions: str = "") -> Dict[str, Any]:
        """
        Generate a comprehensive report based on the analysis results.
        
        Args:
            analysis_result: The results from executing the analysis code
            data_description: Metadata about the dataset
            generated_code: The Python code that was used for analysis
            additional_instructions: Any additional instructions for the report
            
        Returns:
            Dict[str, Any]: A dictionary with report content in different formats
        """
        try:
            # Extract text output and figure descriptions from analysis result
            text_output = analysis_result.get('text_output', '')
            figure_descriptions = self._describe_figures(analysis_result.get('figures', []))
            
            # Format the prompt
            prompt = self.format_prompt(
                REPORT_GENERATION_PROMPT,
                data_description=str(data_description),
                analysis_code=generated_code,
                analysis_results=text_output,
                figure_descriptions=figure_descriptions,
                additional_instructions=additional_instructions
            )
            
            # Get response from the model
            response = self.get_response(prompt)
            
            # Parse the response to extract various components
            report_content = self._parse_report_content(response)
            
            logging.info("Successfully generated analysis report")
            return report_content
            
        except Exception as e:
            logging.error(f"Error generating report: {e}")
            return {
                "markdown": f"# Error Generating Report\n\nAn error occurred while generating the report: {str(e)}\n\n"
                           f"## Analysis Output\n\n```\n{analysis_result.get('text_output', '')}\n```",
                "sections": [],
                "summary": "Error generating report."
            }
    
    def _describe_figures(self, figures: List[Any]) -> str:
        """Generate descriptions of the figures for inclusion in the prompt."""
        descriptions = []
        
        for i, fig in enumerate(figures):
            # Get figure type and title if available
            fig_type = "Figure"
            fig_title = f"Figure {i+1}"
            
            if hasattr(fig, 'gca'):
                ax = fig.gca()
                if ax.get_title():
                    fig_title = ax.get_title()
                    
                # Try to determine chart type
                if len(ax.patches) > 0:
                    fig_type = "Bar Chart or Histogram"
                elif len(ax.lines) > 0:
                    fig_type = "Line Chart"
                elif len(ax.collections) > 0:
                    if any(isinstance(c, plt.collections.PathCollection) for c in ax.collections):
                        fig_type = "Scatter Plot"
                
                # Get axis labels
                x_label = ax.get_xlabel() or "X-axis"
                y_label = ax.get_ylabel() or "Y-axis"
                
                descriptions.append(f"{fig_type}: {fig_title} (X-axis: {x_label}, Y-axis: {y_label})")
            else:
                descriptions.append(f"{fig_type} {i+1}")
        
        if not descriptions:
            return "No figures were generated during analysis."
        
        return "\n".join(descriptions)
    
    def _parse_report_content(self, response: str) -> Dict[str, Any]:
        """Parse the generated report into various components."""
        # Extract sections from the markdown
        sections = self._extract_sections(response)
        
        # Extract summary if present
        summary = self._extract_summary(response)
        
        # Extract any insights or recommendations
        insights = self._extract_insights(response)
        recommendations = self._extract_recommendations(response)
        
        # Create the full report content structure
        report_content = {
            "markdown": response,
            "sections": sections,
            "summary": summary,
            "insights": insights,
            "recommendations": recommendations
        }
        
        return report_content
    
    def _extract_sections(self, markdown: str) -> List[Dict[str, str]]:
        """Extract the sections from the markdown content."""
        sections = []
        lines = markdown.split('\n')
        
        current_section = {"title": "", "content": []}
        
        for line in lines:
            if line.startswith('# '):
                # Top-level heading - create new section
                if current_section["title"]:
                    # Save the previous section if it exists
                    current_section["content"] = '\n'.join(current_section["content"])
                    sections.append(current_section)
                
                current_section = {"title": line[2:], "content": []}
            elif line.startswith('## '):
                # Second-level heading - create subsection
                if current_section["title"]:
                    # Add the heading to the current section content
                    current_section["content"].append(line)
                else:
                    # If no section exists, create one with the subsection title
                    current_section = {"title": line[3:], "content": []}
            else:
                # Add content to the current section
                current_section["content"].append(line)
        
        # Add the last section
        if current_section["title"]:
            current_section["content"] = '\n'.join(current_section["content"])
            sections.append(current_section)
        
        return sections
    
    def _extract_summary(self, markdown: str) -> str:
        """Extract the summary from the markdown content."""
        # Look for a summary section
        summary_markers = ["# Summary", "## Summary", "# Executive Summary", 
                         "## Executive Summary", "# Overview", "## Overview"]
        
        for marker in summary_markers:
            if marker in markdown:
                # Find the section content
                section_start = markdown.find(marker) + len(marker)
                
                # Find the next heading or end of text
                next_heading_pos = float('inf')
                for heading_marker in ["# ", "## "]:
                    pos = markdown.find(heading_marker, section_start)
                    if pos != -1 and pos < next_heading_pos:
                        next_heading_pos = pos
                
                if next_heading_pos == float('inf'):
                    # No more headings, use the rest of the text
                    summary = markdown[section_start:].strip()
                else:
                    summary = markdown[section_start:next_heading_pos].strip()
                
                return summary
        
        # If no dedicated summary section, use the first paragraph
        paragraphs = markdown.split('\n\n')
        for paragraph in paragraphs:
            # Skip headings and code blocks
            if not paragraph.startswith('#') and not paragraph.startswith('```'):
                return paragraph.strip()
        
        return ""
    
    def _extract_insights(self, markdown: str) -> List[str]:
        """Extract insights from the markdown content."""
        return self._extract_section_items(markdown, ["# Insights", "## Insights", 
                                                    "# Key Findings", "## Key Findings"])
    
    def _extract_recommendations(self, markdown: str) -> List[str]:
        """Extract recommendations from the markdown content."""
        return self._extract_section_items(markdown, ["# Recommendations", "## Recommendations", 
                                                    "# Next Steps", "## Next Steps"])
    
    def _extract_section_items(self, markdown: str, section_markers: List[str]) -> List[str]:
        """Extract items from a section specified by the markers."""
        items = []
        
        for marker in section_markers:
            if marker in markdown:
                # Find the section content
                section_start = markdown.find(marker) + len(marker)
                
                # Find the next heading or end of text
                next_heading_pos = float('inf')
                for heading_marker in ["# ", "## "]:
                    pos = markdown.find(heading_marker, section_start)
                    if pos != -1 and pos < next_heading_pos:
                        next_heading_pos = pos
                
                if next_heading_pos == float('inf'):
                    # No more headings, use the rest of the text
                    section_content = markdown[section_start:].strip()
                else:
                    section_content = markdown[section_start:next_heading_pos].strip()
                
                # Extract bullet points or numbered list items
                section_lines = section_content.split('\n')
                for line in section_lines:
                    line = line.strip()
                    if line.startswith('- ') or line.startswith('* '):
                        items.append(line[2:])
                    elif line.startswith('1. ') or line.startswith('2. ') or line.startswith('3. '):
                        # Extract numbered list items
                        items.append(line[line.find(' ')+1:])
                
                # If we found the section, we can return
                if items:
                    return items
        
        return items
