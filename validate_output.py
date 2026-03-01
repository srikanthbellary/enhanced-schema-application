#!/usr/bin/env python3
"""
validate_output.py - Validate output JSON files for common data issues

This script scans JSONL output files to identify common data issues like:
1. Duplicate price values (e.g., "$38.99$38.99")
2. Missing SKU values when they should be present
3. NaN values in any field
4. Other data validation issues

Run this after processing to identify any remaining issues.
"""

import os
import sys
import json
import re
import argparse
import glob
from collections import defaultdict
import pandas as pd

class OutputValidator:
    """
    Validator for output JSONL files.
    
    This class scans output files to identify common data issues,
    providing summary statistics and detailed error reports.
    """
    
    def __init__(self, output_dir):
        """
        Initialize the validator.
        
        Args:
            output_dir: Directory containing output files
        """
        self.output_dir = output_dir
        self.issues = defaultdict(list)
        self.stats = {
            "total_files": 0,
            "total_records": 0,
            "files_with_issues": 0,
            "records_with_issues": 0,
            "issue_counts": defaultdict(int)
        }
    
    def _check_duplicate_price(self, value):
        """Check for duplicate price patterns like $X.XX$X.XX."""
        if not isinstance(value, str):
            return False
            
        # Pattern: $X.XX$X.XX or similar
        return bool(re.search(r'\$\d+\.\d+\$\d+\.\d+', value))
    
    def _check_empty_sku(self, record):
        """Check for empty SKU when other identifiers are present."""
        data_items = record.get("data", [])
        for item in data_items:
            # If SKU is empty but we have other identifiers, flag it
            if item.get("sku", "") == "" and (
                    item.get("asin") or 
                    item.get("url") or 
                    (item.get("upc") and not pd.isna(item.get("upc")))):
                return True
        return False
    
    def _check_nan_values(self, obj, path=""):
        """Recursively check for NaN values in any field."""
        issues = []
        
        if isinstance(obj, dict):
            for key, value in obj.items():
                current_path = f"{path}.{key}" if path else key
                
                # Check if value is NaN
                if isinstance(value, float) and pd.isna(value):
                    issues.append(current_path)
                # Check if value is "NaN" string
                elif value == "NaN" or value == "nan":
                    issues.append(current_path)
                # Recursively check nested structures
                elif isinstance(value, (dict, list)):
                    issues.extend(self._check_nan_values(value, current_path))
                    
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                current_path = f"{path}[{i}]"
                
                # Check if item is NaN
                if isinstance(item, float) and pd.isna(item):
                    issues.append(current_path)
                # Recursively check nested structures
                elif isinstance(item, (dict, list)):
                    issues.extend(self._check_nan_values(item, current_path))
        
        return issues
    
    def validate_file(self, filepath):
        """
        Validate a single output file.
        
        Args:
            filepath: Path to JSONL file
            
        Returns:
            List of issues found
        """
        file_issues = []
        record_count = 0
        issue_count = 0
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        record = json.loads(line.strip())
                        record_count += 1
                        record_issues = []
                        
                        # Check for duplicate price values
                        data_items = record.get("data", [])
                        for item in data_items:
                            if "price" in item and self._check_duplicate_price(item["price"]):
                                record_issues.append({
                                    "type": "duplicate_price",
                                    "value": item["price"],
                                    "line": line_num
                                })
                                self.stats["issue_counts"]["duplicate_price"] += 1
                        
                        # Check for empty SKU values when they should be present
                        if self._check_empty_sku(record):
                            record_issues.append({
                                "type": "empty_sku",
                                "line": line_num
                            })
                            self.stats["issue_counts"]["empty_sku"] += 1
                        
                        # Check for NaN values
                        nan_paths = self._check_nan_values(record)
                        if nan_paths:
                            record_issues.append({
                                "type": "nan_values",
                                "paths": nan_paths,
                                "line": line_num
                            })
                            self.stats["issue_counts"]["nan_values"] += 1
                        
                        # If any issues found, add to file issues
                        if record_issues:
                            file_issues.extend(record_issues)
                            issue_count += 1
                        
                    except json.JSONDecodeError as e:
                        file_issues.append({
                            "type": "json_error",
                            "message": str(e),
                            "line": line_num
                        })
                        self.stats["issue_counts"]["json_error"] += 1
                        issue_count += 1
            
            self.stats["total_records"] += record_count
            if issue_count > 0:
                self.stats["files_with_issues"] += 1
                self.stats["records_with_issues"] += issue_count
                
            return file_issues
                
        except Exception as e:
            self.stats["issue_counts"]["file_error"] += 1
            return [{
                "type": "file_error",
                "message": str(e)
            }]
    
    def validate_all(self):
        """
        Validate all JSONL files in the output directory.
        
        Returns:
            Dictionary of issues by file
        """
        pattern = os.path.join(self.output_dir, "**", "*.jsonl")
        files = glob.glob(pattern, recursive=True)
        self.stats["total_files"] = len(files)
        
        for filepath in files:
            print(f"Validating {filepath}...")
            file_issues = self.validate_file(filepath)
            if file_issues:
                self.issues[filepath] = file_issues
        
        return self.issues
    
    def print_summary(self):
        """Print summary of validation results."""
        print("\n" + "="*80)
        print(f"VALIDATION SUMMARY")
        print("="*80)
        print(f"Scanned {self.stats['total_files']} files with {self.stats['total_records']} records")
        print(f"Files with issues: {self.stats['files_with_issues']} ({self.stats['files_with_issues']/self.stats['total_files']*100:.1f}% of files)")
        print(f"Records with issues: {self.stats['records_with_issues']} ({self.stats['records_with_issues']/self.stats['total_records']*100:.1f}% of records)")
        
        print("\nIssue breakdown:")
        for issue_type, count in sorted(self.stats["issue_counts"].items(), key=lambda x: x[1], reverse=True):
            print(f"  • {issue_type}: {count}")
        
        print("\nTop files with most issues:")
        files_by_issues = sorted(self.issues.items(), key=lambda x: len(x[1]), reverse=True)
        for filepath, issues in files_by_issues[:10]:
            print(f"  • {filepath}: {len(issues)} issues")
        
        print("\n" + "="*80)
    
    def save_report(self, output_file="validation_report.json"):
        """
        Save validation report to a file.
        
        Args:
            output_file: Path to output report file
        """
        report = {
            "stats": self.stats,
            "issues": {k: v for k, v in self.issues.items()}
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nDetailed report saved to {output_file}")

def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Validate output JSONL files for common data issues",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate all files in the output directory
  python validate_output.py --output-dir output

  # Validate and save a detailed report
  python validate_output.py --output-dir output --report validation_report.json
"""
    )
    
    parser.add_argument("--output-dir", default="output", help="Directory containing output JSONL files")
    parser.add_argument("--report", help="Path to save detailed report (JSON format)")
    
    args = parser.parse_args()
    
    print(f"Validating output files in {args.output_dir}...")
    validator = OutputValidator(args.output_dir)
    validator.validate_all()
    validator.print_summary()
    
    if args.report:
        validator.save_report(args.report)
    
    # Return non-zero exit code if issues found
    if validator.stats["records_with_issues"] > 0:
        sys.exit(1)
    else:
        print("No issues found!")
        sys.exit(0)

if __name__ == "__main__":
    main() 