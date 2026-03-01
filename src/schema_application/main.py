#!/usr/bin/env python3
"""
main.py - Main entry point for enhanced schema application processing

This script provides a unified interface for applying schemas to product data,
with optimized performance for processing large files and advanced NLP capabilities.
"""

import os
import sys
import json
import logging
import argparse
import time
import datetime
import csv
import shutil  # Add shutil for directory operations
from typing import Dict, List, Any, Optional
import traceback
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from colorama import Fore, Style
import pandas as pd
import numpy as np

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import components
from src.utils.csv_parser import CSVParser
from src.schema_application.schema_applier import SchemaApplier
from src.schema_application.category_matcher import CategoryMatcher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SchemaProcessor:
    """
    Main processor for schema application.
    
    This class orchestrates the entire schema application process, from
    parsing CSV files to applying schemas and generating standardized output.
    """
    
    def __init__(self, args: argparse.Namespace):
        """
        Initialize the schema processor.
        
        Args:
            args: Command line arguments
        """
        self.args = args
        
        # Only print debug info if we're in DEBUG mode
        log_level = logging.getLogger().level
        verbose_debug = log_level <= logging.DEBUG
        
        if verbose_debug:
            print("DEBUG: Initializing SchemaProcessor")
            print(f"DEBUG: Creating CSVParser with chunk_size={args.chunk_size}, n_threads={args.threads}")
        
        self.csv_parser = CSVParser(
            chunk_size=args.chunk_size,
            n_threads=args.threads
        )
        
        if verbose_debug:
            print("DEBUG: Creating SchemaApplier")
            
        self.schema_applier = SchemaApplier(
            schema_directory=args.schema_dir,
            mapping_directory=args.mapping_dir,
            use_nlp=not args.disable_nlp,
            cache_dir=args.cache_dir
        )
        
        if verbose_debug:
            print("DEBUG: SchemaApplier created")
        
        # Performance tracking
        self.timings = {}
        self.stats = {
            "total_records": 0,
            "processed_records": 0,
            "error_records": 0,
            "categories": {},
            "start_time": datetime.datetime.now().isoformat(),
            "error_details": []
        }
        
        if verbose_debug:
            print("DEBUG: SchemaProcessor initialization complete")
    
    def _track_time(self, operation: str):
        """Context manager for tracking operation time."""
        class Timer:
            def __init__(self, processor, operation):
                self.processor = processor
                self.operation = operation
                
            def __enter__(self):
                self.start_time = time.time()
                return self
                
            def __exit__(self, *args):
                end_time = time.time()
                duration = end_time - self.start_time
                self.processor.timings[self.operation] = duration
                logger.debug(f"{self.operation} completed in {duration:.6f} seconds")
                
        return Timer(self, operation)
    
    def _clear_directory(self, directory_path: str):
        """
        Clear all contents of a directory.
        Creates the directory if it doesn't exist.
        
        Args:
            directory_path: Path to directory to clear
        """
        # Only print debug info if we're in DEBUG mode
        log_level = logging.getLogger().level
        verbose_debug = log_level <= logging.DEBUG
        
        if verbose_debug:
            print(f"DEBUG: Clearing directory: {directory_path}")
        
        # Create directory if it doesn't exist
        if not os.path.exists(directory_path):
            os.makedirs(directory_path, exist_ok=True)
            if verbose_debug:
                print(f"DEBUG: Created directory: {directory_path}")
            return
        
        # Remove all files and subdirectories
        for item in os.listdir(directory_path):
            item_path = os.path.join(directory_path, item)
            try:
                if os.path.isfile(item_path):
                    os.unlink(item_path)
                    if verbose_debug:
                        print(f"DEBUG: Removed file: {item_path}")
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    if verbose_debug:
                        print(f"DEBUG: Removed directory: {item_path}")
            except Exception as e:
                print(f"ERROR: Failed to remove {item_path}: {str(e)}")
            
        if verbose_debug:
            print(f"DEBUG: Directory cleared: {directory_path}")
    
    def process_file(self, input_file: str, output_path: str) -> None:
        """Process input file and write results to output path.
        
        Args:
            input_file: Path to input CSV file
            output_path: Path to output directory or file
        """
        # Initialize timing
        self.timings["start_time"] = time.time()
        
        # Only log at levels higher than DEBUG
        log_level = logging.getLogger().level
        verbose_debug = log_level <= logging.DEBUG
        
        # Determine if output is directory
        is_dir_output = not output_path.endswith('.jsonl')
        
        if is_dir_output:
            # Use the output path directly without adding another subdirectory
            output_dir = output_path
            
            # Clear output directory if requested
            if self.args.clear_output:
                self._clear_directory(output_dir)
            else:
                os.makedirs(output_dir, exist_ok=True)
        else:
            output_dir = output_path
            # Create parent directory if needed
            output_parent_dir = os.path.dirname(os.path.abspath(output_dir))
            
            # Clear output parent directory if requested
            if self.args.clear_output:
                self._clear_directory(output_parent_dir)
            else:
                os.makedirs(output_parent_dir, exist_ok=True)
        
        print(f"\n{Fore.BLUE + Style.BRIGHT}Enhanced Schema Application Pipeline{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Processing file: {input_file}{Style.RESET_ALL}\n")
        
        # Start timing
        start_time = time.time()
        
        # Process file
        try:
            # Parse CSV file in chunks for memory efficiency
            chunks = self.csv_parser.parse_csv(input_file)
            
            # Estimate total records for progress tracking
            try:
                # Try to get approximate row count
                total_rows = self.csv_parser.estimate_total_rows(input_file)
                self.stats["total_records"] = total_rows
                print(f"{Fore.CYAN}Estimated total records: {total_rows:,}{Style.RESET_ALL}")
            except Exception as e:
                # If estimate fails, we'll update as we go
                self.stats["total_records"] = 0
                if verbose_debug:
                    print(f"DEBUG: Could not estimate total rows: {str(e)}")
            
            # Process all chunks
            chunk_num = 0
            global_batch_num = 0  # Use a continuous batch counter across all chunks
            total_records = 0
            processing_start = time.time()
            
            for chunk in chunks:
                chunk_num += 1
                chunk_start = time.time()
                total_records += len(chunk)
                
                # Update total records if needed
                if self.stats["total_records"] < total_records:
                    self.stats["total_records"] = total_records
                
                # Calculate processing rate so far
                elapsed = time.time() - processing_start
                overall_rate = total_records / elapsed if elapsed > 0 else 0
                
                # Print chunk header
                print(f"\n{Fore.YELLOW + Style.BRIGHT}Chunk {chunk_num}{Style.RESET_ALL} "
                      f"({len(chunk):,} records, "
                      f"{total_records:,} total, "
                      f"{overall_rate:.1f} rec/s average)")
                
                # Process chunk in batches
                batch_size = self.args.batch_size
                local_batch_num = 0
                
                for i in range(0, len(chunk), batch_size):
                    local_batch_num += 1
                    global_batch_num += 1  # Increment global counter for unique filenames
                    batch = chunk[i:i+batch_size]
                    
                    # Process and write batch - pass both counters
                    batch_stats = self._process_and_write_batch(
                        batch, 
                        local_batch_num,
                        global_batch_num, 
                        chunk_num,
                        output_path, 
                        is_dir_output
                    )
                    self._update_stats(batch_stats)
                
                # Print chunk summary
                chunk_duration = time.time() - chunk_start
                chunk_rate = len(chunk) / chunk_duration if chunk_duration > 0 else 0
                print(f"{Fore.YELLOW}Chunk {chunk_num} completed in {chunk_duration:.2f}s "
                      f"({chunk_rate:.1f} rec/s){Style.RESET_ALL}")
            
            # Save final report
            self.stats["total_records"] = total_records
            print(f"\nProcessed {self.stats['processed_records']:,} records out of {total_records:,}")
            
            if is_dir_output:
                self._save_report_as_csv(output_path)
                self._save_report_as_json(output_path)
            else:
                output_dir = os.path.dirname(output_path)
                self._save_report_as_csv(output_dir)
                self._save_report_as_json(output_dir)
            
            # Print summary
            self._print_summary()
            
        except Exception as e:
            logger.error(f"Error processing file: {str(e)}")
            traceback.print_exc()
            raise

    def _process_and_write_batch(self, batch: List[Dict[str, Any]], 
                                local_batch_num: int,
                                global_batch_num: int,
                                chunk_num: int,
                                output_path: str, 
                                is_dir_output: bool) -> Dict[str, Any]:
        """
        Process a batch of records and write them to the output path.
        
        Args:
            batch: List of records to process
            local_batch_num: Batch number within current chunk
            global_batch_num: Unique batch number across all chunks
            chunk_num: Current chunk number
            output_path: Path to output directory or file
            is_dir_output: Whether the output is a directory
            
        Returns:
            Batch statistics
        """
        batch_start_time = time.time()
        
        # Set up batch statistics
        batch_stats = {
            "total": len(batch),
            "processed": 0,
            "errors": 0,
            "categories": {},
            "batch_num": global_batch_num,  # Use global batch number for stats
            "chunk_num": chunk_num,
            "error_details": []  # Track specific error reasons
        }
        
        # Process records - use parallel processing if threads > 1
        if self.args.threads > 1:
            standardized_records = self._process_batch_parallel(batch)
        else:
            standardized_records = self._process_batch_sequential(batch)
        
        # Filter valid records efficiently
        valid_records = []
        
        for i, record in enumerate(standardized_records):
            if record is None:
                batch_stats["errors"] += 1
            else:
                valid_records.append(record)
                # Update category stats
                category = record.get("keycat", "unknown")
                batch_stats["categories"][category] = batch_stats["categories"].get(category, 0) + 1
        
        # Skip writing if no valid records
        if not valid_records:
            print(f"  No valid records in chunk {chunk_num}, batch {local_batch_num} (global: {global_batch_num})")
            return batch_stats
        
        # Write results with unique filenames
        if is_dir_output:
            # Create a unique filename that won't overwrite previous batches
            output_file = os.path.join(output_path, f"chunk_{chunk_num:04d}_batch_{local_batch_num:04d}.jsonl")
        else:
            output_file = output_path
            
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
            
            # Write records in a single operation with faster bulk writing
            batch_stats["processed"] = len(valid_records)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                for record in valid_records:
                    # Final sanitization to ensure no NaN values in output JSON
                    sanitized_record = self._sanitize_json_record(record)
                    f.write(json.dumps(sanitized_record) + '\n')
            
            # Calculate metrics
            batch_duration = time.time() - batch_start_time
            records_per_sec = len(valid_records) / batch_duration if batch_duration > 0 else 0
            
            # Calculate progress estimate
            progress_pct = (global_batch_num * self.args.batch_size) / self.stats.get("total_records", 1) * 100
            progress_pct = min(progress_pct, 99.9)  # Cap at 99.9% since we might not know exact total
            
            # Use colorama for better output
            filename = os.path.basename(output_file)
            print(f"{Fore.GREEN}[{progress_pct:5.1f}%]{Style.RESET_ALL} {Fore.CYAN}Batch {global_batch_num}{Style.RESET_ALL}: "
                  f"Processed {len(valid_records):,}/{len(batch):,} records "
                  f"({records_per_sec:.1f} rec/s, {batch_duration:.2f}s) → {Fore.BLUE}{filename}{Style.RESET_ALL}")
                
        except Exception as e:
            logger.error(f"Error writing batch {global_batch_num}: {str(e)}")
            batch_stats["errors"] = len(valid_records)
            batch_stats["processed"] = 0
        
        return batch_stats

    def _sanitize_json_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize a record to ensure it contains no NaN values before JSON serialization.
        This is a final safety check to prevent NaN from appearing in JSON output.
        
        Args:
            record: Record to sanitize
            
        Returns:
            Sanitized record with no NaN values
        """
        if record is None:
            return {}
            
        def _sanitize_value(val):
            """Recursive helper to sanitize values"""
            # Handle NaN values
            if pd.isna(val) or (isinstance(val, float) and np.isnan(val)):
                return None
                
            # Handle lists
            if isinstance(val, list):
                return [_sanitize_value(item) for item in val]
                
            # Handle dictionaries
            if isinstance(val, dict):
                return {k: _sanitize_value(v) for k, v in val.items()}
                
            # Handle special numeric values that might cause JSON serialization issues
            if isinstance(val, float):
                if np.isposinf(val):
                    return "Infinity"
                if np.isneginf(val):
                    return "-Infinity"
                    
            # Return value as is
            return val
            
        # Apply sanitization to the entire record
        return _sanitize_value(record)

    def _process_batch_parallel(self, batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a batch of records in parallel.
        
        Args:
            batch: List of records to process
            
        Returns:
            List of standardized records
        """
        standardized_records = [None] * len(batch)  # Pre-allocate the list
        with ThreadPoolExecutor(max_workers=self.args.threads) as executor:
            futures = []
            record_indices = []
            
            # Submit tasks - only submit records that have a keycat
            for i, record in enumerate(batch):
                keycat = record.get('keycat')
                if keycat:
                    futures.append(executor.submit(self.schema_applier.apply_schema, record, keycat))
                    record_indices.append(i)
            
            # Collect results - put them back in the original order
            for i, future in enumerate(futures):
                try:
                    result = future.result()
                    standardized_records[record_indices[i]] = result
                except Exception:
                    # Silently ignore errors in parallel processing - they'll be counted as None records
                    pass
        
        return standardized_records

    def _process_batch_sequential(self, batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a batch of records sequentially.
        
        Args:
            batch: List of records to process
            
        Returns:
            List of standardized records
        """
        standardized_records = []
        
        for i, record in enumerate(batch):
            try:
                keycat = record.get('keycat')
                if keycat:
                    result = self.schema_applier.apply_schema(record, keycat)
                    standardized_records.append(result)
                else:
                    logger.error(f"No keycat found in record {i}")
                    standardized_records.append(None)
            except Exception as e:
                logger.error(f"Error processing record {i}: {str(e)}")
                traceback.print_exc()
                standardized_records.append(None)
        
        return standardized_records
    
    def _update_stats(self, batch_stats: Dict[str, Any]):
        """
        Update overall statistics with batch statistics.
        
        Args:
            batch_stats: Statistics for a batch
        """
        self.stats["processed_records"] += batch_stats["processed"]
        self.stats["error_records"] += batch_stats["errors"]
        
        # Update category stats
        for category, count in batch_stats["categories"].items():
            if category in self.stats["categories"]:
                self.stats["categories"][category] += count
            else:
                self.stats["categories"][category] = count
        
        # Update error details
        self.stats["error_details"].extend(batch_stats["error_details"])
    
    def _save_report_as_csv(self, output_path: str):
        """
        Save the final report as a CSV file in the output/report directory.
        
        Args:
            output_path: Path to output directory or file
        """
        # Determine report directory path
        if os.path.isdir(output_path):
            report_dir = os.path.join(output_path, "report")
        else:
            output_dir = os.path.dirname(output_path)
            report_dir = os.path.join(output_dir, "report")
        
        # Create report directory if it doesn't exist
        os.makedirs(report_dir, exist_ok=True)
        
        # Determine report file path
        report_file = os.path.join(report_dir, "report.csv")
        
        # Prepare report data
        report_data = []
        
        # Add summary information
        report_data.append(["Processing Summary", ""])
        report_data.append(["Total records", self.stats['total_records']])
        report_data.append(["Processed records", self.stats['processed_records']])
        report_data.append(["Error records", self.stats['error_records']])
        
        duration = self.timings.get("total_processing", 0)
        records_per_second = self.stats["processed_records"] / duration if duration > 0 else 0
        
        report_data.append(["Processing time (seconds)", f"{duration:.2f}"])
        report_data.append(["Records per second", f"{records_per_second:.2f}"])
        report_data.append(["", ""])
        
        # Add performance breakdown
        report_data.append(["Performance Breakdown", "Time (seconds)", "Percentage"])
        for operation, time_taken in sorted(self.timings.items(), key=lambda x: x[1], reverse=True):
            if operation != "total_processing":
                percentage = (time_taken / duration) * 100 if duration > 0 else 0
                report_data.append([operation, f"{time_taken:.2f}", f"{percentage:.1f}%"])
        
        report_data.append(["", "", ""])
        
        # Add category breakdown
        report_data.append(["Top Categories", "Count", "Percentage"])
        if len(self.stats['categories']) > 0:
            sorted_categories = sorted(self.stats['categories'].items(), key=lambda x: x[1], reverse=True)
            for category, count in sorted_categories:
                percentage = (count / self.stats['processed_records']) * 100 if self.stats['processed_records'] > 0 else 0
                report_data.append([category, count, f"{percentage:.1f}%"])
        
        report_data.append(["", "", ""])
        
        # Add error details if available
        if self.stats['error_records'] > 0 and 'error_details' in self.stats and self.stats['error_details']:
            report_data.append(["Error Details", "Occurrences"])
            error_counts = {}
            for error in self.stats['error_details']:
                error_counts[error] = error_counts.get(error, 0) + 1
            for error, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
                report_data.append([error, count])
        
        # Write report to CSV file
        with open(report_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(report_data)
        
        print(f"\n{Fore.GREEN}Report saved to:{Style.RESET_ALL} {report_file}")

    def _save_report_as_json(self, output_path: str):
        """
        Save the final report as a JSON file in the output/report directory.
        
        Args:
            output_path: Path to output directory or file
        """
        # Determine report directory path
        if os.path.isdir(output_path):
            report_dir = os.path.join(output_path, "report")
        else:
            output_dir = os.path.dirname(output_path)
            report_dir = os.path.join(output_dir, "report")
        
        # Create report directory if it doesn't exist
        os.makedirs(report_dir, exist_ok=True)
        
        # Determine report file path
        report_file = os.path.join(report_dir, "report.json")
        
        # Create JSON report structure
        json_report = {
            "summary": {
                "total_records": self.stats['total_records'],
                "processed_records": self.stats['processed_records'],
                "error_records": self.stats['error_records'],
                "processing_time_seconds": self.timings.get("total_processing", 0),
                "records_per_second": (
                    self.stats["processed_records"] / self.timings.get("total_processing", 1)
                ),
                "timestamp": datetime.datetime.now().isoformat()
            },
            "performance": {
                operation: time_taken 
                for operation, time_taken in sorted(
                    self.timings.items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )
            },
            "categories": {
                category: count 
                for category, count in sorted(
                    self.stats['categories'].items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )
            }
        }
        
        # Add error details if available
        if self.stats['error_records'] > 0 and 'error_details' in self.stats and self.stats['error_details']:
            error_counts = {}
            for error in self.stats['error_details']:
                error_counts[error] = error_counts.get(error, 0) + 1
            
            json_report["errors"] = {
                error: count 
                for error, count in sorted(
                    error_counts.items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )
            }
        
        # Write report to JSON file
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(json_report, f, indent=2)
        
        print(f"{Fore.GREEN}JSON report saved to:{Style.RESET_ALL} {report_file}")

    def _print_summary(self):
        """Print processing summary."""
        # Calculate total duration
        duration = time.time() - self.timings.get("start_time", time.time())
        self.timings["total_processing"] = duration
        
        # Ensure duration is not zero to avoid division by zero
        if duration < 0.001:  # If less than 1 millisecond, set to a small value
            duration = 0.001
        
        # Calculate records per second
        records_per_second = self.stats["processed_records"] / duration
        
        # Print summary header with box border
        width = 80
        print(f"\n{'=' * width}")
        print(f"{Fore.GREEN + Style.BRIGHT}{'Processing Summary':^{width}}{Style.RESET_ALL}")
        print(f"{'-' * width}")
        
        # Print basic statistics
        print(f"{Fore.CYAN}Records:{Style.RESET_ALL}")
        print(f"  {Fore.WHITE}• Total:{Style.RESET_ALL}     {self.stats['total_records']:,}")
        
        # Color the processed count based on success rate
        success_rate = self.stats['processed_records'] / self.stats['total_records'] if self.stats['total_records'] > 0 else 0
        success_color = Fore.GREEN if success_rate > 0.95 else (Fore.YELLOW if success_rate > 0.8 else Fore.RED)
        print(f"  {Fore.WHITE}• Processed:{Style.RESET_ALL} {success_color}{self.stats['processed_records']:,}{Style.RESET_ALL} " 
              f"({success_rate*100:.1f}%)")
        
        # Color the error count
        error_rate = self.stats['error_records'] / self.stats['total_records'] if self.stats['total_records'] > 0 else 0
        error_color = Fore.GREEN if error_rate < 0.05 else (Fore.YELLOW if error_rate < 0.2 else Fore.RED)
        print(f"  {Fore.WHITE}• Errors:{Style.RESET_ALL}    {error_color}{self.stats['error_records']:,}{Style.RESET_ALL} "
              f"({error_rate*100:.1f}%)")
        
        # Print timing information
        print(f"\n{Fore.CYAN}Performance:{Style.RESET_ALL}")
        
        hours, remainder = divmod(duration, 3600)
        minutes, seconds = divmod(remainder, 60)
        time_format = f"{int(hours):02}:{int(minutes):02}:{seconds:05.2f}" if hours > 0 else f"{int(minutes):02}:{seconds:05.2f}"
        
        print(f"  {Fore.WHITE}• Total time:{Style.RESET_ALL}      {time_format}")
        print(f"  {Fore.WHITE}• Records/second:{Style.RESET_ALL}  {records_per_second:.1f}")
            
        # Display category breakdown
        if len(self.stats['categories']) > 0:
            print(f"\n{Fore.CYAN}Top Categories:{Style.RESET_ALL}")
            sorted_categories = sorted(self.stats['categories'].items(), key=lambda x: x[1], reverse=True)
            for i, (category, count) in enumerate(sorted_categories[:10]):
                percentage = (count / self.stats['processed_records']) * 100 if self.stats['processed_records'] > 0 else 0
                bar_length = int(percentage / 2)  # Scale to max 50 chars
                bar = "█" * bar_length
                print(f"  {Fore.WHITE}• {category}:{Style.RESET_ALL} {count:,} ({percentage:.1f}%) {Fore.BLUE}{bar}{Style.RESET_ALL}")
            
            if len(sorted_categories) > 10:
                print(f"  {Fore.WHITE}• ...and {len(sorted_categories) - 10} more categories{Style.RESET_ALL}")
                
        # Print timing breakdown
        print(f"\n{Fore.CYAN}Performance Breakdown:{Style.RESET_ALL}")
        for operation, time_taken in sorted(self.timings.items(), key=lambda x: x[1], reverse=True)[:5]:
            if operation != "total_processing" and operation != "start_time":
                percentage = (time_taken / duration) * 100
                bar_length = int(percentage / 2)  # Scale to max 50 chars
                bar = "█" * bar_length
                
                if time_taken < 1:
                    print(f"  {Fore.WHITE}• {operation}:{Style.RESET_ALL} {time_taken*1000:.0f}ms ({percentage:.1f}%) {Fore.YELLOW}{bar}{Style.RESET_ALL}")
                else:
                    print(f"  {Fore.WHITE}• {operation}:{Style.RESET_ALL} {time_taken:.2f}s ({percentage:.1f}%) {Fore.YELLOW}{bar}{Style.RESET_ALL}")
        
        # Print error details if available
        if self.stats['error_records'] > 0 and 'error_details' in self.stats and self.stats['error_details']:
            print(f"\n{Fore.CYAN}Top Errors:{Style.RESET_ALL}")
            error_counts = {}
            for error in self.stats['error_details']:
                error_counts[error] = error_counts.get(error, 0) + 1
                
            for i, (error, count) in enumerate(sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5]):
                percentage = (count / self.stats['error_records']) * 100
                print(f"  {Fore.WHITE}• {error}:{Style.RESET_ALL} {count:,} ({percentage:.1f}%)")
                
            if len(error_counts) > 5:
                print(f"  {Fore.WHITE}• ...and {len(error_counts) - 5} more error types{Style.RESET_ALL}")
        
        # Print bottom border
        print(f"{'=' * width}\n")
        
        # Provide next steps
        print(f"{Fore.GREEN}Results have been saved to the output directory.{Style.RESET_ALL}")
        print(f"{Fore.GREEN}Detailed reports are available in the report subfolder.{Style.RESET_ALL}\n")

    def _save_statistics(self, output_path: str):
        """
        Save detailed statistics to a file.
        
        Args:
            output_path: Path to output directory or file
        """
        # Determine stats file path
        if os.path.isdir(output_path):
            stats_file = os.path.join(output_path, "processing_stats.json")
        else:
            output_dir = os.path.dirname(output_path)
            stats_file = os.path.join(output_dir, "processing_stats.json")
        
        # Save stats
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=2)
            
        print(f"\n{Fore.GREEN}Detailed statistics saved to:{Style.RESET_ALL} {stats_file}")


def main():
    """Main entry point for the script."""
    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Enhanced Schema Application Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a CSV file with default settings
  python -m src.schema_application.main data.csv --schema-dir schemas/

  # Process a file with optimal performance (recommended settings)
  python -m src.schema_application.main data.csv --schema-dir schemas/ --threads 16 --chunk-size 100000 --batch-size 10000 --log-level WARNING

  # Process a file and clear the output directory first
  python -m src.schema_application.main data.csv --schema-dir schemas/ --clear-output
"""
    )
    
    # Add arguments with performance-optimized defaults
    parser.add_argument("input_file", help="CSV file containing product data")
    parser.add_argument("--schema-dir", default="schemas", help="Directory containing schema files")
    parser.add_argument("--mapping-dir", default="mappings", help="Directory containing category mapping files")
    parser.add_argument("--output-dir", default="output", help="Directory for output files")
    parser.add_argument("--output-file", help="Output file name (default: directory based on input file)")
    parser.add_argument("--json-column", default="keyval", help="Name of column containing JSON data")
    parser.add_argument("--chunk-size", type=int, default=100000, help="Chunk size for reading CSV (larger = faster but more memory)")
    parser.add_argument("--batch-size", type=int, default=10000, help="Batch size for processing (larger = faster)")
    parser.add_argument("--threads", type=int, default=16, help="Number of parallel threads (more = faster on multi-core systems)")
    parser.add_argument("--disable-nlp", action="store_true", help="Disable NLP capabilities (faster processing)")
    parser.add_argument("--cache-dir", help="Directory for model caching")
    parser.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], 
                      help="Logging level (WARNING is faster)")
    parser.add_argument("--clear-output", action="store_true", help="Clear output directory before processing")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Set log level
    log_level = getattr(logging, args.log_level, logging.WARNING)  # Default to WARNING for better performance
    logging.getLogger().setLevel(log_level)
    
    # Only print debug info if we're in DEBUG mode
    if log_level <= logging.DEBUG:
        print(f"DEBUG: Arguments parsed: {args}")
        print(f"DEBUG: Set logging level to {log_level}")
    
    # Create output directory path based on input file
    input_file_name = os.path.basename(args.input_file)
    base_name = os.path.splitext(input_file_name)[0]
    
    # Use a cleaner output path structure
    if args.output_file:
        output_path = args.output_file
    else:
        output_path = os.path.join(args.output_dir, f"{base_name}")
    
    if log_level <= logging.DEBUG:
        print(f"DEBUG: Using output path: {output_path}")
    
    # Create processor and process file
    processor = SchemaProcessor(args)
    processor.process_file(args.input_file, output_path)
    
    if log_level <= logging.DEBUG:
        print("DEBUG: Processing complete")


if __name__ == "__main__":
    try:
        print("DEBUG: Entering main guard")
        main()
        print("DEBUG: Exiting successfully")
    except Exception as e:
        print(f"DEBUG: Uncaught exception in main: {type(e).__name__}: {str(e)}")
        traceback.print_exc()
        sys.exit(1)
