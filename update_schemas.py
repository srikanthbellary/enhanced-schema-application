#!/usr/bin/env python3
"""
update_schemas.py - Script to standardize schema attribute names and generate a report

This script:
1. Standardizes all schema attribute names in the schemas/ directory
2. Updates the schemas with the standardized names
3. Generates a report of the changes
4. Optionally clears the output directory before processing
"""

import os
import sys
import json
import logging
import argparse
import shutil
from typing import Dict, Any
import pandas as pd
from tqdm import tqdm

# Add parent directory to path if running as script
parent_dir = os.path.dirname(os.path.abspath(__file__))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.utils.schema_standardizer import (
    standardize_all_schemas,
    find_all_schema_files,
    standardize_attribute_name
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def clear_directory(directory: str) -> bool:
    """
    Clear all files in a directory.
    
    Args:
        directory: Path to the directory to clear
        
    Returns:
        True if the directory was cleared successfully, False otherwise
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"Created directory: {directory}")
        return True
        
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
                logger.debug(f"Removed file: {file_path}")
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
                logger.debug(f"Removed directory: {file_path}")
        except Exception as e:
            logger.error(f"Error removing {file_path}: {str(e)}")
            return False
    
    logger.info(f"Cleared directory: {directory}")
    return True

def ensure_directory(directory: str) -> bool:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory: Path to the directory
        
    Returns:
        True if the directory exists or was created, False on error
    """
    try:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")
        return True
    except Exception as e:
        logger.error(f"Error creating directory {directory}: {str(e)}")
        return False

def generate_report(schema_directory: str, output_file: str = "schema_update_report.md"):
    """
    Generate a detailed report of schema standardization.
    
    Args:
        schema_directory: Directory containing schema files
        output_file: Path to the output report file
    """
    schema_files = find_all_schema_files(schema_directory)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# Schema Standardization Report\n\n")
        f.write(f"Total Schemas: {len(schema_files)}\n\n")
        
        f.write("## Common Attributes\n\n")
        
        # Collect common attributes across schemas
        all_attributes = {}
        
        for schema_path in tqdm(schema_files, desc="Analyzing schemas"):
            try:
                with open(schema_path, 'r', encoding='utf-8') as sf:
                    schema = json.load(sf)
                
                if "attributes" in schema:
                    for attr_name in schema["attributes"]:
                        if attr_name not in all_attributes:
                            all_attributes[attr_name] = 0
                        all_attributes[attr_name] += 1
            except Exception as e:
                logger.error(f"Error analyzing schema {schema_path}: {str(e)}")
        
        # Sort attributes by frequency
        sorted_attrs = sorted(all_attributes.items(), key=lambda x: x[1], reverse=True)
        
        f.write("| Attribute Name | Frequency | Standardized Form |\n")
        f.write("|---------------|-----------|------------------|\n")
        
        for attr_name, freq in sorted_attrs:
            std_name = standardize_attribute_name(attr_name)
            is_std = "✓" if std_name == attr_name else std_name
            f.write(f"| {attr_name} | {freq} | {is_std} |\n")
        
        f.write("\n## Schema Details\n\n")
        
        # Show details for each schema
        for schema_path in sorted(schema_files):
            schema_name = os.path.basename(schema_path)
            f.write(f"### {schema_name}\n\n")
            
            try:
                with open(schema_path, 'r', encoding='utf-8') as sf:
                    schema = json.load(sf)
                
                f.write(f"Category: {schema.get('category', 'Unknown')}\n\n")
                
                if "attributes" in schema:
                    f.write("| Attribute Name | Type | Required |\n")
                    f.write("|---------------|------|----------|\n")
                    
                    required = schema.get("required", [])
                    
                    for attr_name, attr_details in schema["attributes"].items():
                        attr_type = attr_details.get("type", "string")
                        is_required = "✓" if attr_name in required else ""
                        f.write(f"| {attr_name} | {attr_type} | {is_required} |\n")
                else:
                    f.write("No attributes defined.\n")
                
                f.write("\n")
            except Exception as e:
                f.write(f"Error processing schema: {str(e)}\n\n")
    
    logger.info(f"Report generated at {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Update schemas with standardized attribute names")
    parser.add_argument("--schema-dir", default="schemas", help="Directory containing schema files")
    parser.add_argument("--output-dir", default="output", help="Directory for output files")
    parser.add_argument("--no-backup", action="store_true", help="Don't create backups of original schema files")
    parser.add_argument("--report", default="schema_update_report.md", help="Path to the report file")
    parser.add_argument("--clear-output", action="store_true", help="Clear output directory before processing")
    
    args = parser.parse_args()
    
    # Clear output directory if requested
    if args.clear_output and args.output_dir:
        if clear_directory(args.output_dir):
            logger.info(f"Cleared output directory: {args.output_dir}")
        else:
            logger.error(f"Failed to clear output directory: {args.output_dir}")
    
    # Ensure output directory exists
    ensure_directory(args.output_dir)
    
    # Standardize schemas
    logger.info(f"Standardizing schema files in {args.schema_dir}")
    mappings = standardize_all_schemas(args.schema_dir, not args.no_backup)
    
    # Generate report
    logger.info(f"Generating report to {args.report}")
    generate_report(args.schema_dir, args.report)
    
    print("\nNext steps:")
    print("1. Review the generated report to understand the changes made")
    print("2. Test the schema applier with the updated schemas")
    print("3. Update any UI components that rely on specific attribute names")
    print()
    print("The schema_applier.py has been updated to use the standardized attribute names.")
    print("If you need to update the attribute aliases in schema_applier.py, run:")
    print("    python src/utils/schema_standardizer.py --generate-aliases")

if __name__ == "__main__":
    main() 