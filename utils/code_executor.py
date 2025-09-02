import logging
import sys
import io
import os
from contextlib import redirect_stdout, redirect_stderr
from typing import Dict, Any, List
import ast
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import traceback
from matplotlib.figure import Figure

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log")
    ]
)

# Set default matplotlib style for better visualizations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('viridis')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

def execute_python_code(code: str, data: Any = None) -> Dict[str, Any]:
    """
    Execute the generated Python code.
    
    Args:
        code: The Python code to execute
        data: The data to make available to the code
        
    Returns:
        Dict[str, Any]: Results including captured output, figures, and any data returned
    """
    # Create a custom namespace for execution with enhanced visualization libraries
    namespace = {
        'pd': pd,
        'np': np,
        'plt': plt,
        'sns': sns,
        'data': data
    }
    
    # Capture standard output and standard error
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    
    # Store generated figures
    figures = []
    
    # Store returned data or variables
    returned_data = {}
    
    try:
        # Validate the code to ensure it's safe to execute
        validate_code_safety(code)
        
        # Modify the code to properly handle matplotlib figures
        modified_code = modify_code_for_figure_capture(code)
        
        # Add enhanced visualization styling to the code
        modified_code = add_visualization_enhancements(modified_code)
        
        # Execute the code with redirected output
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            # Execute the modified code
            exec(modified_code, namespace)
            
            # Check for any figures created
            if 'plt' in namespace and plt.get_fignums():
                current_figures = [plt.figure(i) for i in plt.get_fignums()]
                figures.extend(current_figures)
        
        # Extract any result variables
        for var_name, var_value in namespace.items():
            # Skip modules and built-ins
            if (var_name not in ['pd', 'np', 'plt', 'sns', 'data'] and 
                not var_name.startswith('__') and 
                not callable(var_value)):
                returned_data[var_name] = var_value
        
        # Get the output
        stdout_content = stdout_capture.getvalue()
        stderr_content = stderr_capture.getvalue()
        
        # Create the result
        result = {
            'success': True,
            'text_output': stdout_content,
            'figures': figures,
            'returned_data': returned_data,
            'error': None,
            'generated_code': modified_code  # Include the enhanced code
        }
        
        # Log any errors from stderr
        if stderr_content:
            logging.warning(f"Stderr output during code execution:\n{stderr_content}")
            result['error'] = stderr_content
        
        return result
        
    except Exception as e:
        # Capture the full traceback
        exc_type, exc_value, exc_traceback = sys.exc_info()
        traceback_str = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        
        stdout_content = stdout_capture.getvalue()
        stderr_content = stderr_capture.getvalue() + "\n" + traceback_str
        
        logging.error(f"Error executing Python code: {e}\n{traceback_str}")
        
        # Re-raise the exception as per user request
        raise Exception(f"Code execution failed: {str(e)}\n\nDetails:\n{stderr_content}")

def validate_code_safety(code: str) -> None:
    """
    Check if the code contains potentially unsafe operations.
    
    Args:
        code: The Python code to validate
        
    Raises:
        ValueError: If potentially unsafe operations are detected
    """
    # Parse the code into an abstract syntax tree
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ValueError(f"Syntax error in generated code: {e}")
    
    # Define a list of potentially unsafe operations
    unsafe_modules = ['os', 'subprocess', 'sys', 'shutil', 'importlib']
    unsafe_functions = ['eval', 'exec', 'compile', 'open', 'file', '__import__']
    
    # Check for imports of unsafe modules
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.name in unsafe_modules:
                    raise ValueError(f"Import of potentially unsafe module '{name.name}' is not allowed")
                    
        elif isinstance(node, ast.ImportFrom):
            if node.module in unsafe_modules:
                raise ValueError(f"Import from potentially unsafe module '{node.module}' is not allowed")
        
        # Check for calls to unsafe functions
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in unsafe_functions:
                raise ValueError(f"Call to potentially unsafe function '{node.func.id}' is not allowed")

def modify_code_for_figure_capture(code: str) -> str:
    """
    Modify the code to properly capture matplotlib figures.
    
    Args:
        code: The original Python code
        
    Returns:
        str: Modified code that properly handles figure capture
    """
    # Parse the code into an abstract syntax tree
    tree = ast.parse(code)
    
    # Find any 'plt.show()' calls and replace them
    class ShowRemover(ast.NodeTransformer):
        def visit_Call(self, node):
            # Transform the current node first
            self.generic_visit(node)
            
            # Check if this is a plt.show() call
            if (isinstance(node.func, ast.Attribute) and 
                isinstance(node.func.value, ast.Name) and
                node.func.value.id == 'plt' and 
                node.func.attr == 'show'):
                
                # Replace with plt.tight_layout()
                return ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id='plt', ctx=ast.Load()),
                        attr='tight_layout',
                        ctx=ast.Load()
                    ),
                    args=[],
                    keywords=[]
                )
            
            return node
    
    # Apply the transformation
    modified_tree = ShowRemover().visit(tree)
    
    # Add plt.tight_layout() at the end if there's no plt.show() call
    has_tight_layout = False
    for node in ast.walk(modified_tree):
        if (isinstance(node, ast.Call) and 
            isinstance(node.func, ast.Attribute) and 
            isinstance(node.func.value, ast.Name) and
            node.func.value.id == 'plt' and 
            node.func.attr == 'tight_layout'):
            has_tight_layout = True
            break
    
    if not has_tight_layout:
        # Create a new statement to call plt.tight_layout() at the end
        tight_layout_call = ast.Expr(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='plt', ctx=ast.Load()),
                    attr='tight_layout',
                    ctx=ast.Load()
                ),
                args=[],
                keywords=[]
            )
        )
        
        # Add the statement to the end of the module
        if isinstance(modified_tree, ast.Module):
            modified_tree.body.append(tight_layout_call)
    
    # Convert back to code
    modified_code = ast.unparse(modified_tree)
    
    return modified_code

def add_visualization_enhancements(code: str) -> str:
    """
    Add enhancements to the code to improve visualizations.
    
    Args:
        code: The original Python code
        
    Returns:
        str: Modified code with visualization enhancements
    """
    # Add initial style and configuration code
    enhancement_code = """
# Enhanced visualization settings
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better visualizations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("talk")
sns.set_palette("viridis")

# Better figure defaults
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

# Function to enhance plot aesthetics
def enhance_plot(ax, title=None, xlabel=None, ylabel=None, legend=True, grid=True):
    \"\"\"Enhance the aesthetics of a matplotlib plot.\"\"\"
    if title:
        ax.set_title(title, fontweight='bold')
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if legend and len(ax.get_legend_handles_labels()[0]) > 0:
        ax.legend(frameon=True, framealpha=0.9, fontsize=10)
    if grid:
        ax.grid(True, linestyle='--', alpha=0.7)
    return ax

"""
    
    # Check if code already has import statements
    if code.strip().startswith("import ") or code.strip().startswith("from "):
        # Find the last import statement
        lines = code.split('\n')
        last_import_line = 0
        
        for i, line in enumerate(lines):
            if line.strip().startswith("import ") or line.strip().startswith("from "):
                last_import_line = i
        
        # Insert the enhancement code after the last import
        enhanced_code = '\n'.join(lines[:last_import_line+1]) + '\n' + enhancement_code + '\n' + '\n'.join(lines[last_import_line+1:])
        return enhanced_code
    else:
        # Add the enhancement code at the beginning
        return enhancement_code + '\n' + code