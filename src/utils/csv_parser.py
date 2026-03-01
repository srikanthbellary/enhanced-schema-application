#!/usr/bin/env python3
"""
csv_parser.py - Enhanced CSV parsing utilities

This module provides robust CSV parsing capabilities for complex data structures,
including support for embedded JSON and proper handling of quoted fields.
"""

import os
import logging
import pandas as pd
import json
import re
import io
import traceback
from typing import Dict, List, Any, Optional, Union, Tuple, Iterator, TextIO, BinaryIO, Generator
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CSVParser:
    """
    Enhanced CSV parser for complex data structures.
    
    This class provides methods for efficiently parsing large CSV files
    with embedded JSON data, handling quoted fields, and extracting relevant
    information.
    """
    
    def __init__(self, chunk_size: int = 50000, n_threads: int = 8, batch_size: int = 1000):
        """
        Initialize the CSV parser.
        
        Args:
            chunk_size: Number of rows to process in each chunk
            n_threads: Number of threads to use for parallel processing
            batch_size: Number of records to yield in each batch
        """
        self.chunk_size = chunk_size
        self.n_threads = n_threads
        self.batch_size = batch_size
    
    def estimate_total_rows(self, file_path: str) -> int:
        """
        Estimate the total number of rows in a CSV file.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Estimated total rows
        """
        # Get file size
        file_size = os.path.getsize(file_path)
        
        # Read a small sample to estimate row size
        sample_size = min(file_size, 1024 * 1024)  # 1MB max sample
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                sample = f.read(sample_size)
                
            # Count newlines in sample
            newlines = sample.count('\n')
            if newlines == 0:
                return 0
                
            # Estimate bytes per line
            bytes_per_line = sample_size / newlines
            
            # Estimate total lines
            estimated_lines = int(file_size / bytes_per_line)
            
            return estimated_lines
            
        except Exception as e:
            traceback.print_exc()
            return 0
    
    def parse_file(self, file_path: str) -> Generator[List[Dict[str, Any]], None, None]:
        """Parse a CSV file and yield batches of records.
        
        Args:
            file_path: Path to CSV file
            
        Yields:
            Batches of records as dictionaries
        """
        try:
            # Read CSV in chunks
            chunk_iterator = pd.read_csv(
                file_path,
                chunksize=self.chunk_size,
                encoding='utf-8',
                on_bad_lines='warn'
            )
            
            # Process each chunk
            current_batch = []
            for chunk in chunk_iterator:
                # Convert chunk to list of dictionaries
                records = chunk.to_dict('records')
                
                # Process each record
                for record in records:
                    current_batch.append(record)
                    
                    # Yield batch when it reaches batch_size
                    if len(current_batch) >= self.batch_size:
                        yield current_batch
                        current_batch = []
            
            # Yield any remaining records
            if current_batch:
                yield current_batch
                
        except Exception as e:
            logger.error(f"Error parsing CSV file: {str(e)}")
            raise
    
    def parse_csv(self, file_path: str) -> Generator[List[Dict[str, Any]], None, None]:
        """Parse a CSV file efficiently and yield chunks directly.
        
        This is an optimized version of parse_file that skips the intermediate batching
        step and returns whole chunks for better performance.
        
        Args:
            file_path: Path to CSV file
            
        Yields:
            Chunks of records as dictionaries
        """
        try:
            # Read CSV in chunks with minimal processing
            chunk_iterator = pd.read_csv(
                file_path,
                chunksize=self.chunk_size,
                encoding='utf-8',
                on_bad_lines='skip',  # Skip bad lines instead of warning
                low_memory=True,      # Use less memory
                dtype=str             # Load everything as strings initially for speed
            )
            
            # Process each chunk
            for chunk in chunk_iterator:
                # Handle numeric columns that should be numbers
                for col in chunk.columns:
                    if col.lower() in ['upc', 'sku']:
                        # Try to convert to numeric, but don't force errors
                        try:
                            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
                        except:
                            pass
                
                # Replace NaN values with appropriate defaults before converting to records
                # This is faster than handling NaNs in individual records
                for col in chunk.columns:
                    if pd.isna(chunk[col]).any():
                        col_lower = col.lower()
                        # Choose appropriate defaults based on column name
                        if any(term in col_lower for term in ['price', 'cost', 'amount', 'weight', 'count']):
                            chunk[col] = chunk[col].fillna(0)
                        elif col_lower in ['sku', 'upc'] or any(term in col_lower for term in ['id', 'code', 'identifier']):
                            chunk[col] = chunk[col].fillna("")
                        elif any(term in col_lower for term in ['is_', 'has_', 'available', 'enabled', 'active']):
                            chunk[col] = chunk[col].fillna(False)
                        else:
                            chunk[col] = chunk[col].fillna("")
                
                # Convert chunk to list of dictionaries - faster than record-by-record processing
                # Replace any remaining NaN values with None, which will be converted to null in JSON
                chunk = chunk.replace({pd.NA: None})
                records = chunk.to_dict('records')
                
                yield records
                
        except Exception as e:
            logger.error(f"Error parsing CSV file: {str(e)}")
            traceback.print_exc()
            # Yield empty list to allow processing to continue
            yield []
    
    def extract_record_from_row(self, 
                              row: pd.Series, 
                              json_column: str = 'keyval') -> Optional[Dict[str, Any]]:
        """
        Extract and process a record from a pandas Series (row).
        
        Args:
            row: Pandas Series representing a row from the CSV
            json_column: Name of the column containing JSON data
            
        Returns:
            Processed record with extracted JSON data or None if error
        """
        try:
            # Start with basic fields (excluding JSON)
            record = {}
            
            # Add all non-JSON columns
            for col in row.index:
                if col != json_column and not pd.isna(row[col]):
                    # Special handling for keycat field
                    if col.lower() == 'keycat':
                        # Fast path for keycat handling
                        if isinstance(row[col], str):
                            record[col] = row[col].strip()
                        elif pd.isna(row[col]):
                            record[col] = 'unknown'
                        else:
                            # Simple conversion for other types
                            try:
                                record[col] = str(row[col]).strip()
                            except:
                                record[col] = 'unknown'
                    
                    # Special handling for UPC field
                    elif col.lower() == 'upc':
                        value = row[col]
                        if isinstance(value, (int, float)):
                            record[col] = int(value)
                        elif isinstance(value, str):
                            # Remove non-numeric characters
                            clean_value = re.sub(r'[^0-9]', '', value)
                            if clean_value:
                                record[col] = int(clean_value)
                            else:
                                record[col] = 0
                        else:
                            record[col] = 0
                    else:
                        record[col] = row[col]
            
            # Parse JSON column if available
            if json_column in row and not pd.isna(row[json_column]):
                try:
                    # The JSON data is already properly quoted from PostgreSQL
                    json_data = json.loads(row[json_column])
                    
                    # If it's a list with one item, extract the item
                    if isinstance(json_data, list) and len(json_data) > 0:
                        json_data = json_data[0]
                    
                    # Add all JSON fields to the record
                    if isinstance(json_data, dict):
                        for key, value in json_data.items():
                            # Convert key to snake_case for consistency
                            snake_key = re.sub(r'(?<!^)(?=[A-Z])', '_', key).lower()
                            
                            # Special handling for UPC field
                            if snake_key.lower() == 'upc':
                                if isinstance(value, (int, float)):
                                    record[snake_key] = int(value)
                                elif isinstance(value, str):
                                    # Remove non-numeric characters
                                    clean_value = re.sub(r'[^0-9]', '', value)
                                    if clean_value:
                                        record[snake_key] = int(clean_value)
                                    else:
                                        record[snake_key] = 0
                                elif isinstance(value, list) and value:
                                    # If UPC is a list, take the first valid value
                                    for item in value:
                                        if item is not None:
                                            if isinstance(item, (int, float)):
                                                record[snake_key] = int(item)
                                                break
                                            elif isinstance(item, str):
                                                clean_value = re.sub(r'[^0-9]', '', item)
                                                if clean_value:
                                                    record[snake_key] = int(clean_value)
                                                    break
                                    else:
                                        # If no valid value found in the list
                                        record[snake_key] = 0
                                else:
                                    record[snake_key] = 0
                            else:
                                record[snake_key] = value
                    
                except json.JSONDecodeError as e:
                    # Store raw JSON string if parsing fails
                    record[json_column] = row[json_column]
            
            return record
            
        except Exception as e:
            return None

# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Parse a CSV file with embedded JSON")
    parser.add_argument("csv_file", help="Path to the CSV file")
    parser.add_argument("--chunk-size", type=int, default=50000, help="Chunk size for processing")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads")
    parser.add_argument("--batch-size", type=int, default=1000, help="Batch size for yielding records")
    parser.add_argument("--limit", type=int, default=10, help="Limit records for testing")
    
    args = parser.parse_args()
    
    # Create parser
    parser = CSVParser(chunk_size=args.chunk_size, n_threads=args.threads, batch_size=args.batch_size)
    
    # Process a limited number of records for testing
    print(f"Processing first {args.limit} records from {args.csv_file}")
    
    count = 0
    for batch in parser.parse_file(args.csv_file):
        for record in batch:
            print(f"Record {count + 1}:")
            print(json.dumps(record, indent=2)[:500] + "..." if len(json.dumps(record)) > 500 else json.dumps(record, indent=2))
            print("-" * 80)
            
            count += 1
            if count >= args.limit:
                break
                
    print(f"Processed {count} records successfully")
