#!/usr/bin/env python3
"""
schema_standardizer.py - Utility for standardizing schemas and handling NaN values

This script provides tools to:
1. Standardize attribute names across all schemas to use consistent naming (snake_case)
2. Convert NaN values to proper nulls
3. Update schema files with the standardized names
"""

import os
import sys
import json
import re
import logging
import glob
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from tqdm import tqdm

# Add parent directory to path if running as script
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Standard attribute names mapping
ATTRIBUTE_STANDARDIZATION = {
    # Product name variations
    "productname": "product_name",
    "product_title": "product_name",
    "item_name": "product_name",
    "name": "product_name",
    "title": "product_name",
    
    # Image variations
    "imageurl0": "image_url0",
    "imageurl1": "image_url1",
    "imageurl2": "image_url2",
    "imageurl3": "image_url3",
    "imageurl4": "image_url4",
    "imageurl5": "image_url5",
    "image0": "image_url0",
    "image1": "image_url1",
    "image2": "image_url2",
    "image3": "image_url3",
    "image4": "image_url4",
    "image5": "image_url5",
    
    # Description variations
    "shortdescription": "short_description",
    "productdescription": "product_description",
    "itemdescription": "product_description",
    "summary": "short_description",
    "description": "product_description",
    
    # Price variations
    "priceamount": "price",
    "itemprice": "price",
    "cost": "price",
    "finalprice": "price",
    "saleprice": "sale_price",
    
    # Brand variations
    "brandname": "brand",
    "manufacturer": "brand",
    "maker": "brand",
    "vendor": "brand",
    "company": "brand",
    
    # Color variations
    "itemcolor": "color",
    "colour": "color",
    "primarycolor": "primary_color",
    
    # Size variations
    "itemsize": "size",
    "productsize": "size",
    
    # Material variations
    "itemmaterial": "material",
    "primarymaterial": "primary_material",
    "materials": "material",
    "fabric": "material",
    
    # Category variations
    "productcategory": "category",
    "department": "category",
    "itemcategory": "category",
    
    # Model number variations
    "model": "model_number",
    "modelno": "model_number",
    "mpn": "model_number",
    "itemmodelnumber": "model_number",
    
    # Weight variations
    "productweight": "weight",
    "shippingweight": "shipping_weight",
    "itemweight": "weight",
    
    # Dimensions variations
    "productdimensions": "dimensions",
    "sizedimensions": "dimensions",
    "itemdimensions": "dimensions",
    
    # UPC variations
    "upccode": "upc",
    "universalproductcode": "upc",
    "barcode": "upc",
    
    # SKU variations
    "itemsku": "sku",
    "productsku": "sku",
    "sellersku": "sku",
}

def standardize_attribute_name(name: str) -> str:
    """
    Standardize an attribute name to snake_case and apply known mappings.
    
    Args:
        name: The attribute name to standardize
        
    Returns:
        Standardized attribute name
    """
    # Check if this name has a standard mapping first (efficient early exit)
    name_lower = name.lower()
    if name_lower in ATTRIBUTE_STANDARDIZATION:
        return ATTRIBUTE_STANDARDIZATION[name_lower]
    
    # Convert to lowercase
    attr_name = name_lower
    
    # Replace spaces and special characters with underscores
    attr_name = re.sub(r'[^a-z0-9]', '_', attr_name)
    
    # Convert camelCase to snake_case
    attr_name = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', attr_name).lower()
    
    # Remove duplicate underscores
    attr_name = re.sub(r'_+', '_', attr_name)
    
    # Remove leading/trailing underscores
    attr_name = attr_name.strip('_')
    
    # Final check against standard mapping with processed name
    if attr_name in ATTRIBUTE_STANDARDIZATION:
        return ATTRIBUTE_STANDARDIZATION[attr_name]
    
    return attr_name

def find_all_schema_files(schema_directory: str) -> List[str]:
    """
    Find all schema files in the given directory.
    
    Args:
        schema_directory: Path to the directory containing schema files
        
    Returns:
        List of schema file paths
    """
    schema_files = glob.glob(os.path.join(schema_directory, "*_schema.json"))
    logger.info(f"Found {len(schema_files)} schema files in {schema_directory}")
    return schema_files

def standardize_schema_file(schema_path: str, backup: bool = True) -> Tuple[int, Dict[str, str]]:
    """
    Standardize attribute names in a schema file.
    
    Args:
        schema_path: Path to the schema file
        backup: Whether to create a backup of the original file
        
    Returns:
        Tuple containing (number of changes, dict mapping original names to standardized names)
    """
    try:
        # Read schema file
        with open(schema_path, 'r', encoding='utf-8') as f:
            schema = json.load(f)
        
        # Create a backup if requested
        if backup:
            backup_path = f"{schema_path}.bak"
            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(schema, f, indent=2)
        
        changes = 0
        mappings = {}
        
        # Process attributes
        if "attributes" in schema:
            new_attributes = {}
            for attr_name, attr_details in schema["attributes"].items():
                std_name = standardize_attribute_name(attr_name)
                if std_name != attr_name:
                    mappings[attr_name] = std_name
                    changes += 1
                    new_attributes[std_name] = attr_details
                else:
                    new_attributes[attr_name] = attr_details
            
            schema["attributes"] = new_attributes
        
        # Write updated schema
        with open(schema_path, 'w', encoding='utf-8') as f:
            json.dump(schema, f, indent=2)
        
        return changes, mappings
    
    except Exception as e:
        logger.error(f"Error standardizing schema file {schema_path}: {str(e)}")
        return 0, {}

def standardize_all_schemas(schema_directory: str, backup: bool = True) -> Dict[str, Dict[str, str]]:
    """
    Standardize all schema files in the given directory.
    
    Args:
        schema_directory: Path to the directory containing schema files
        backup: Whether to create backups of original files
        
    Returns:
        Dictionary mapping schema file names to their attribute mappings
    """
    schema_files = find_all_schema_files(schema_directory)
    results = {}
    
    total_changes = 0
    for schema_path in tqdm(schema_files, desc="Standardizing schemas"):
        changes, mappings = standardize_schema_file(schema_path, backup)
        schema_name = os.path.basename(schema_path)
        results[schema_name] = mappings
        total_changes += changes
    
    logger.info(f"Standardized {len(schema_files)} schema files with {total_changes} total attribute name changes")
    return results

def convert_nan_to_null(data_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Convert NaN values in a dataset to proper null values.
    
    Args:
        data_path: Path to the CSV or JSON data file
        output_path: Optional path to save the processed data
        
    Returns:
        DataFrame with NaN values converted to nulls
    """
    try:
        # Determine file type and load data
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path, low_memory=False)
        elif data_path.endswith('.json'):
            df = pd.read_json(data_path)
        else:
            logger.error(f"Unsupported file format: {data_path}")
            return None
        
        # Count NaN values before conversion
        nan_count_before = df.isna().sum().sum()
        
        # Replace NaN values with None (which will be serialized as null in JSON)
        df = df.replace({np.nan: None})
        
        # Save processed data if output path is provided
        if output_path:
            if output_path.endswith('.csv'):
                df.to_csv(output_path, index=False)
            elif output_path.endswith('.json'):
                df.to_json(output_path, orient='records', date_format='iso')
            else:
                logger.error(f"Unsupported output format: {output_path}")
        
        logger.info(f"Converted {nan_count_before} NaN values to null")
        return df
    
    except Exception as e:
        logger.error(f"Error processing data file {data_path}: {str(e)}")
        return None

def update_schema_applier_aliases():
    """
    Generate code to update the attribute_aliases dictionary in schema_applier.py.
    """
    aliases = {}
    for alias, canonical in ATTRIBUTE_STANDARDIZATION.items():
        if canonical not in aliases:
            aliases[canonical] = []
        aliases[canonical].append(alias)
    
    code = "# Update this in schema_applier.py _build_attribute_aliases method\n"
    code += "aliases = {}\n\n"
    
    for canonical, alias_list in aliases.items():
        code += f"# {canonical.title()} variations\n"
        code += f"for alias in {alias_list + [canonical]}:\n"
        code += f"    aliases[alias] = \"{canonical}\"\n\n"
    
    return code

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Standardize schema attribute names and handle NaN values")
    parser.add_argument("--schema-dir", default="schemas", help="Directory containing schema files")
    parser.add_argument("--data-file", help="Data file to process for NaN values (CSV or JSON)")
    parser.add_argument("--output-file", help="Output file path for processed data")
    parser.add_argument("--no-backup", action="store_true", help="Don't create backups of original schema files")
    parser.add_argument("--generate-aliases", action="store_true", help="Generate updated aliases code for schema_applier.py")
    
    args = parser.parse_args()
    
    if args.generate_aliases:
        print(update_schema_applier_aliases())
    
    if os.path.isdir(args.schema_dir):
        mappings = standardize_all_schemas(args.schema_dir, not args.no_backup)
        print(f"Schema standardization complete. Processed {len(mappings)} schema files.")
    
    if args.data_file:
        data = convert_nan_to_null(args.data_file, args.output_file)
        if data is not None:
            print(f"Data processing complete. Processed {len(data)} records.") 