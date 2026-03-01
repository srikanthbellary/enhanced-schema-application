#!/usr/bin/env python3
"""
filter_retail_org.py - Remove "retail-org" and all its variations from output files

This script scans all JSONL output files and removes any mention of "retail-org"
(case-insensitive and including variations), replacing them with empty strings.
"""

import os
import sys
import json
import re
import argparse
import glob
from tqdm import tqdm

def filter_retail_org(data, is_key=False):
    """
    Recursively remove "retail-org" from any string value in the data structure.
    
    Args:
        data: The data to filter (can be dict, list, str, or primitive type)
        is_key: Whether this is a dictionary key (keys are not modified)
        
    Returns:
        Filtered data with all "retail-org" occurrences removed
    """
    # Don't modify keys, only values
    if is_key:
        return data
        
    # Handle different data types
    if isinstance(data, dict):
        return {
            filter_retail_org(k, is_key=True): filter_retail_org(v) 
            for k, v in data.items()
        }
    elif isinstance(data, list):
        return [filter_retail_org(item) for item in data]
    elif isinstance(data, str):
        # Case-insensitive pattern to match "retail-org" and common variations
        pattern = re.compile(r'retail-org|retail_org|retailorg|retail\s*org', re.IGNORECASE)
        return pattern.sub('', data)
    else:
        # For non-string primitives (int, float, bool, None), return as is
        return data

def process_file(input_path, output_path=None, backup=False):
    """
    Process a single JSONL file to remove all "retail-org" occurrences.
    
    Args:
        input_path: Path to input JSONL file
        output_path: Optional path for output (defaults to overwriting input)
        backup: Whether to create a backup of the original file
        
    Returns:
        Number of records modified
    """
    # If no output path specified, write to the same file
    if not output_path:
        output_path = input_path
        
    # Create backup if requested
    if backup and input_path == output_path:
        backup_path = f"{input_path}.bak"
        if not os.path.exists(backup_path):
            try:
                import shutil
                shutil.copy2(input_path, backup_path)
                print(f"Created backup: {backup_path}")
            except Exception as e:
                print(f"Warning: Failed to create backup: {str(e)}")
    
    # Process the file
    modified_count = 0
    temp_output_path = f"{output_path}.tmp"
    
    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(temp_output_path, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            try:
                # Parse the record
                record = json.loads(line.strip())
                
                # Check if record contains "retail-org" before filtering
                line_before = json.dumps(record)
                
                # Filter the record
                filtered_record = filter_retail_org(record)
                
                # Check if anything changed
                line_after = json.dumps(filtered_record)
                if line_before != line_after:
                    modified_count += 1
                
                # Write the filtered record
                outfile.write(json.dumps(filtered_record) + '\n')
                
            except json.JSONDecodeError:
                # If we can't parse the line, write it as is
                outfile.write(line)
    
    # Replace the original file with the temp file
    if os.path.exists(temp_output_path):
        os.replace(temp_output_path, output_path)
    
    return modified_count

def process_directory(directory_path, backup=False):
    """
    Process all JSONL files in a directory (recursively).
    
    Args:
        directory_path: Path to directory containing JSONL files
        backup: Whether to create backups of original files
        
    Returns:
        Statistics about the operation
    """
    stats = {
        "total_files": 0,
        "files_modified": 0,
        "records_modified": 0
    }
    
    # Find all JSONL files in the directory (recursively)
    file_pattern = os.path.join(directory_path, "**", "*.jsonl")
    json_files = glob.glob(file_pattern, recursive=True)
    stats["total_files"] = len(json_files)
    
    print(f"Found {len(json_files)} JSONL files to process")
    
    # Process each file with a progress bar
    for file_path in tqdm(json_files, desc="Processing files"):
        modified_count = process_file(file_path, backup=backup)
        
        if modified_count > 0:
            stats["files_modified"] += 1
            stats["records_modified"] += modified_count
    
    return stats

def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Remove 'retail-org' and all its variations from output files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all files in the output directory
  python filter_retail_org.py --output-dir output

  # Process with backup of original files
  python filter_retail_org.py --output-dir output --backup
"""
    )
    
    parser.add_argument("--output-dir", default="output", help="Directory containing output JSONL files")
    parser.add_argument("--backup", action="store_true", help="Create backup of original files")
    
    args = parser.parse_args()
    
    print(f"Processing output files in {args.output_dir} to remove 'retail-org'...")
    stats = process_directory(args.output_dir, backup=args.backup)
    
    print("\nSummary:")
    print(f"  • Total files processed: {stats['total_files']}")
    print(f"  • Files modified: {stats['files_modified']}")
    print(f"  • Records modified: {stats['records_modified']}")
    
    if stats['records_modified'] > 0:
        print("\nSuccess! All mentions of 'retail-org' have been removed.")
    else:
        print("\nNo occurrences of 'retail-org' were found in the files.")

if __name__ == "__main__":
    main()
