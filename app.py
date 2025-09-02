import os
import streamlit as st
from dotenv import load_dotenv
import pandas as pd
import tempfile
from pathlib import Path
import time
import base64

# Import our custom modules
from agents.data_processor_agent import DataProcessorAgent
from agents.code_generator_agent import CodeGeneratorAgent
from agents.report_generator_agent import ReportGeneratorAgent
from utils.file_handlers import process_uploaded_file, process_url
from utils.pdf_generator import generate_pdf
from utils.code_executor import execute_python_code
from config.settings import SIDEBAR_INFO, APP_TITLE, APP_DESCRIPTION

# Load environment variables
load_dotenv()

def init_session_state():
    """Initialize session state variables if they don't exist."""
    if "data" not in st.session_state:
        st.session_state.data = None
    if "data_source" not in st.session_state:
        st.session_state.data_source = None
    if "generated_code" not in st.session_state:
        st.session_state.generated_code = None
    if "code_execution_result" not in st.session_state:
        st.session_state.code_execution_result = None
    if "report_content" not in st.session_state:
        st.session_state.report_content = None
    if "pdf_data" not in st.session_state:
        st.session_state.pdf_data = None
    if "data_description" not in st.session_state:
        st.session_state.data_description = None
    if "processing_status" not in st.session_state:
        st.session_state.processing_status = None

def setup_page():
    """Configure the Streamlit page layout and sidebar."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📊",
        layout="wide"
    )
    
    st.title(APP_TITLE)
    st.markdown(APP_DESCRIPTION)
    
    # Sidebar information
    st.sidebar.title("About")
    st.sidebar.info(SIDEBAR_INFO)
    
    # Add Gemini API key input in sidebar
    api_key = st.sidebar.text_input("Enter your Gemini API Key:", 
                                    value=os.getenv("GEMINI_API_KEY", ""), 
                                    type="password")
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key

def data_upload_section():
    """Create the data upload section of the app."""
    st.header("1. Upload Your Data")
    
    upload_tab, url_tab = st.tabs(["Upload File", "Fetch from URL"])
    
    with upload_tab:
        uploaded_file = st.file_uploader(
            "Upload a CSV, Excel, Sheets or PDF file", 
            type=["csv", "xlsx", "xls", "pdf"]
        )
        
        if uploaded_file is not None:
            with st.spinner("Processing your file..."):
                try:
                    # Save the file info in the session state
                    st.session_state.data_source = {
                        "type": "file",
                        "name": uploaded_file.name,
                        "extension": Path(uploaded_file.name).suffix.lower()
                    }
                    
                    # Process the file
                    data, data_description = process_uploaded_file(uploaded_file)
                    st.session_state.data = data
                    st.session_state.data_description = data_description
                    
                    st.success(f"Successfully processed {uploaded_file.name}")
                    if hasattr(data, 'head'):
                        st.dataframe(data.head())
                    
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
    
    with url_tab:
        url = st.text_input("Enter a URL to a data source (CSV, JSON, HTML table):")
        if url and st.button("Fetch Data"):
            with st.spinner("Fetching data from URL..."):
                try:
                    # Save the URL info in the session state
                    st.session_state.data_source = {
                        "type": "url",
                        "url": url
                    }
                    
                    # Process the URL
                    data, data_description = process_url(url)
                    st.session_state.data = data
                    st.session_state.data_description = data_description
                    
                    st.success(f"Successfully fetched data from URL")
                    if hasattr(data, 'head'):
                        st.dataframe(data.head())
                    
                except Exception as e:
                    st.error(f"Error fetching data: {str(e)}")

def analysis_section():
    """Create the analysis section of the app."""
    st.header("2. Generate Analysis")
    
    if st.session_state.data is None:
        st.info("Please upload data or provide a URL first.")
        return
    
    analysis_query = st.text_area(
        "What would you like to analyze in this data?",
        placeholder="For example: 'Create a trend analysis of sales over time, including visualizations for top products.'"
    )
    
    if analysis_query and st.button("Generate Analysis"):
        # Create the code generator agent
        code_agent = CodeGeneratorAgent()
        
        with st.spinner("Generating analysis code..."):
            # Update status
            st.session_state.processing_status = "Generating Python code for analysis..."
            
            # Generate code based on the query and data
            generated_code = code_agent.generate_code(
                query=analysis_query,
                data_description=st.session_state.data_description,
                data_sample=st.session_state.data.head(10) if hasattr(st.session_state.data, 'head') else str(st.session_state.data)[:1000]
            )
            
            st.session_state.generated_code = generated_code
            
            # Display the generated code
            st.subheader("Generated Analysis Code")
            st.code(generated_code, language="python")
            
        with st.spinner("Executing analysis..."):
            # Update status
            st.session_state.processing_status = "Executing analysis code..."
            
            # Execute the generated code
            execution_result = execute_python_code(
                generated_code, 
                data=st.session_state.data
            )
            
            st.session_state.code_execution_result = execution_result
            
            # Display execution results
            st.subheader("Analysis Results")
            st.markdown(execution_result['text_output'])
            
            # Display any figures that were generated
            for fig in execution_result['figures']:
                st.pyplot(fig)

def report_section():
    """Create the report generation section of the app."""
    st.header("3. Generate Report")
    
    if st.session_state.code_execution_result is None:
        st.info("Please complete the analysis first.")
        return
    
    report_prompt = st.text_area(
        "Specify any additional details for your report:",
        placeholder="For example: 'Include an executive summary and recommendations based on the analysis.'"
    )
    
    if st.button("Generate Report"):
        # Create the report generator agent
        report_agent = ReportGeneratorAgent()
        
        with st.spinner("Generating report..."):
            # Update status
            st.session_state.processing_status = "Generating comprehensive report..."
            
            # Generate report content
            report_content = report_agent.generate_report(
                analysis_result=st.session_state.code_execution_result,
                data_description=st.session_state.data_description,
                generated_code=st.session_state.generated_code,
                additional_instructions=report_prompt
            )
            
            st.session_state.report_content = report_content
            
            # Display the report
            st.subheader("Generated Report")
            st.markdown(report_content['markdown'])
            
            # Generate PDF
            pdf_data = generate_pdf(
                report_content=report_content,
                execution_result=st.session_state.code_execution_result
            )
            
            st.session_state.pdf_data = pdf_data
            
            # Create download button for the PDF
            st.download_button(
                label="Download Report as PDF",
                data=pdf_data,
                file_name="data_analysis_report.pdf",
                mime="application/pdf"
            )

def display_processing_status():
    """Display the current processing status."""
    if st.session_state.processing_status:
        st.sidebar.subheader("Processing Status")
        st.sidebar.info(st.session_state.processing_status)

def main():
    """Main application function."""
    # Initialize session state
    init_session_state()
    
    # Setup page layout
    setup_page()
    
    # Display processing status in sidebar
    display_processing_status()
    
    # Create main sections
    data_upload_section()
    
    st.markdown("---")
    
    analysis_section()
    
    st.markdown("---")
    
    report_section()

if __name__ == "__main__":
    main()
