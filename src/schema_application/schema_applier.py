#!/usr/bin/env python3
"""
schema_applier.py - Enhanced schema applier with NLP-powered attribute mapping

This module provides functionality to standardize product data by applying
the appropriate schema based on product category, with improved attribute mapping.
"""

import os
import sys
import json
import logging
import time
import re
import shutil
from typing import Dict, List, Any, Optional, Union, Tuple, Set
import datetime
from collections import defaultdict, Counter
import concurrent.futures
from tqdm import tqdm
from bson import ObjectId
import traceback
import pandas as pd

# Add parent directory to path if running as script
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import the CategoryMatcher and NLP utilities
from src.schema_application.category_matcher import CategoryMatcher
from src.utils.nlp_utils import NLPProcessor, normalize_attribute_name
from src.utils.broad_category_mapping import get_broad_category, get_mapper
from src.utils.schema_standardizer import standardize_attribute_name, ATTRIBUTE_STANDARDIZATION

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SchemaApplier:
    """
    Enhanced schema applier for product data standardization.
    
    This class combines category matching and schema application to transform
    raw product data into standardized format, using advanced NLP techniques
    for improved attribute mapping and value normalization.
    """
    
    def __init__(self, schema_directory: str, mapping_directory: str = "mappings",
                use_nlp: bool = True, cache_dir: Optional[str] = None,
                min_confidence: float = 0.5):
        """
        Initialize the SchemaApplier with schemas from the given directory.
        
        Args:
            schema_directory: Path to the directory containing schema files
            mapping_directory: Path to the directory containing category mapping files
            use_nlp: Whether to use NLP capabilities
            cache_dir: Optional directory for model caching
            min_confidence: Minimum confidence for attribute mapping
        """
        self.schema_directory = schema_directory
        self.mapping_directory = mapping_directory
        self.use_nlp = use_nlp
        self.cache_dir = cache_dir
        self.min_confidence = min_confidence
        
        # Initialize the category matcher
        self.category_matcher = CategoryMatcher(schema_directory, mapping_directory, use_nlp=use_nlp, cache_dir=cache_dir)
        
        # Initialize NLP processor if enabled
        self.nlp = NLPProcessor(cache_dir=cache_dir) if use_nlp else None
        
        # Initialize broad category mapper with correct path
        broad_categories_path = os.path.join(mapping_directory, "BroadCategoriesCSV.csv")
        self.broad_category_mapper = get_mapper(broad_categories_path)
        
        # Type converters for different attribute types
        self.type_converters = {
            'string': self._convert_to_string,
            'integer': self._convert_to_integer,
            'float': self._convert_to_float,
            'boolean': self._convert_to_boolean,
            'date': self._convert_to_date,
            'array': self._convert_to_array,
            'object': self._convert_to_object,
            'integer_string': self._convert_to_integer_string,
            'number_string': self._convert_to_number_string,
            'boolean_string': self._convert_to_boolean_string
        }
        
        # Common attribute mappings (aliases)
        self.attribute_aliases = self._build_attribute_aliases()
        
        # Cache for attribute mapping results
        self.attribute_mapping_cache = {}
        
        # Performance tracking
        self.timings = {}
        
        logger.info(f"Initialized SchemaApplier with schemas from {schema_directory}")
        logger.info(f"Using category mappings from {mapping_directory}")
        if use_nlp:
            logger.info("NLP capabilities enabled")
    
    def _track_time(self, operation: str):
        """Context manager for tracking operation time."""
        class Timer:
            def __init__(self, applier, operation):
                self.applier = applier
                self.operation = operation
                
            def __enter__(self):
                self.start_time = time.time()
                return self
                
            def __exit__(self, *args):
                duration = time.time() - self.start_time
                self.applier.timings[self.operation] = duration
                logger.debug(f"{self.operation} completed in {duration:.4f} seconds")
                
        return Timer(self, operation)
    
    def _build_attribute_aliases(self) -> Dict[str, str]:
        """
        Build a dictionary of attribute aliases to handle common variations.
        
        Returns:
            Dictionary mapping attribute aliases to canonical names
        """
        aliases = {}
        
        # Product name variations
        for alias in ["title", "product_title", "product_name", "item_name", "name"]:
            aliases[alias] = "name"
            
        # Brand variations
        for alias in ["brand_name", "manufacturer", "maker", "vendor", "company"]:
            aliases[alias] = "brand"
            
        # Price variations
        for alias in ["price_amount", "item_price", "cost", "final_price", "sale_price", "price"]:
            aliases[alias] = "price"
            
        # Description variations
        for alias in ["product_description", "item_description", "summary", "description"]:
            aliases[alias] = "description"
            
        # Color variations
        for alias in ["item_color", "colour", "primary_color", "color"]:
            aliases[alias] = "color"
            
        # Size variations
        for alias in ["item_size", "product_size", "size"]:
            aliases[alias] = "size"
            
        # Material variations
        for alias in ["item_material", "primary_material", "materials", "fabric", "material"]:
            aliases[alias] = "material"
            
        # Category variations
        for alias in ["product_category", "department", "item_category", "category"]:
            aliases[alias] = "category"
            
        # Model number variations
        for alias in ["model", "model_number", "model_no", "mpn", "item_model_number"]:
            aliases[alias] = "model_number"
            
        # Weight variations
        for alias in ["product_weight", "weight", "shipping_weight", "item_weight"]:
            aliases[alias] = "weight"
            
        # Dimensions variations
        for alias in ["product_dimensions", "dimensions", "size_dimensions", "item_dimensions"]:
            aliases[alias] = "dimensions"
            
        # UPC variations
        for alias in ["upc_code", "universal_product_code", "barcode", "upc"]:
            aliases[alias] = "upc"
            
        # SKU variations
        for alias in ["item_sku", "product_sku", "seller_sku", "sku"]:
            aliases[alias] = "sku"
            
        return aliases
    
    def apply_schema(self, product_data: Dict[str, Any], keycat: Optional[str] = None) -> Dict[str, Any]:
        """Apply schema to product data.
        
        Args:
            product_data: Product data to standardize
            keycat: Optional keycat to use for category matching
            
        Returns:
            Standardized product data
        """
        # Fast path validation with early returns
        # Get original keycat from input data
        original_keycat = keycat if keycat else product_data.get('keycat')
        if not original_keycat:
            return None
            
        # Fast path for handling non-string keycat
        if not isinstance(original_keycat, str):
            # Handle NaN efficiently
            if pd.isna(original_keycat):
                return None
            # Simple conversion
            try:
                original_keycat = str(original_keycat)
            except:
                return None

        # Get broad category efficiently
        broad_category = None
        try:
            broad_category = self.broad_category_mapper.get_broad_category(original_keycat)
        except:
            pass  # Continue even if broad category lookup fails

        # Prepare standardized output
        output = {
            "_id": str(ObjectId()),
            "keycat": original_keycat,
            "broad_category": broad_category,
            "data": []
        }

        # Parse keyval JSON if present, with minimal processing
        keyval_data = []
        if 'keyval' in product_data:
            try:
                if isinstance(product_data['keyval'], str):
                    try:
                        keyval_data = json.loads(product_data['keyval'])
                    except:
                        keyval_data = []  # Silently fail on JSON parse errors
                elif isinstance(product_data['keyval'], dict):
                    keyval_data = [product_data['keyval']]
                elif isinstance(product_data['keyval'], list):
                    keyval_data = product_data['keyval']
            except:
                keyval_data = []  # Silently fail on any keyval processing errors

        # Handle empty keyval data
        if not keyval_data:
            keyval_data = [{}]  # Ensure we process at least one item

        for item in keyval_data:
            # Create data item
            data_item = {}

            # Process UPC and SKU first (highest priority attributes)
            # Process UPC from item or product_data
            for field in ['upc', 'UPC']:
                if field in item:
                    data_item['upc'] = self._process_upc_value(item[field])
                    break
                elif field in product_data:
                    data_item['upc'] = self._process_upc_value(product_data[field])
                    break
            
            # Process SKU from item or product_data
            for field in ['sku', 'SKU', 'skuid', 'skuId']:
                if field in item and item[field] is not None and not pd.isna(item[field]):
                    if isinstance(item[field], (int, float)):
                        data_item['sku'] = str(item[field])
                    else:
                        data_item['sku'] = str(item[field])
                    break
                elif field in product_data and product_data[field] is not None and not pd.isna(product_data[field]):
                    if isinstance(product_data[field], (int, float)):
                        data_item['sku'] = str(product_data[field])
                    else:
                        data_item['sku'] = str(product_data[field])
                    break

            # If SKU is still not set, use empty string as a last resort
            if 'sku' not in data_item:
                data_item['sku'] = ""

            # Track processed attributes
            processed_std_attributes = set(['upc', 'sku'])
            
            # Fast attribute processing with standardization
            # Process keyval item attributes first
            for key, value in item.items():
                if key.lower() not in ['upc', 'sku', 'skuid']:
                    # Clean price values if the key is related to price
                    if key.lower() in ['price', 'priceamount', 'amount', 'pricetag', 'regularprice', 'saleprice', 'retail_price', 'retail']:
                        if isinstance(value, str):
                            value = self._clean_price_value(value)
                    
                    # Skip null/NaN values or convert them to appropriate defaults
                    if value is None or pd.isna(value):
                        sanitized_value = self._sanitize_value(key, None)
                    else:
                        sanitized_value = self._sanitize_value(key, value)
                    
                    std_key = standardize_attribute_name(key)
                    if std_key not in processed_std_attributes:
                        data_item[std_key] = sanitized_value
                        processed_std_attributes.add(std_key)
                    else:
                        # Use original prefixed key for duplicates
                        data_item[f"orig_{key}"] = sanitized_value

            # Process product_data attributes
            for key, value in product_data.items():
                if (key not in ['_id', 'keycat', 'keyval'] and 
                    key.lower() not in ['upc', 'sku', 'skuid']):
                    # Clean price values if the key is related to price
                    if key.lower() in ['price', 'priceamount', 'amount', 'pricetag', 'regularprice', 'saleprice', 'retail_price', 'retail']:
                        if isinstance(value, str):
                            value = self._clean_price_value(value)
                    
                    # Skip null/NaN values or convert them to appropriate defaults
                    if value is None or pd.isna(value):
                        sanitized_value = self._sanitize_value(key, None)
                    else:
                        sanitized_value = self._sanitize_value(key, value)
                    
                    std_key = standardize_attribute_name(key)
                    if std_key not in processed_std_attributes:
                        data_item[std_key] = sanitized_value
                        processed_std_attributes.add(std_key)
                    else:
                        # Use original prefixed key for duplicates
                        data_item[f"orig_{key}"] = sanitized_value

            output["data"].append(data_item)

        # Final sanitization pass to ensure no NaN values in output
        output = self._sanitize_output(output)
        
        return output
    
    def _process_upc_value(self, value):
        """Process UPC value to ensure it's a numeric value and take only the first UPC if multiple are present.
        
        Args:
            value: The UPC value to process
            
        Returns:
            Processed UPC value as an integer
        """
        try:
            # Handle different input types
            if value is None or pd.isna(value):
                return None
            elif isinstance(value, (int, float)):
                if pd.isna(value):  # Check for NaN/None
                    return None
                return int(value)
            elif isinstance(value, str):
                # Skip empty strings or strings with only whitespace
                if not value.strip():
                    return None
                    
                # Split by common delimiters and take the first value
                for delimiter in [' ', ',', ';', '|']:
                    if delimiter in value:
                        value = value.split(delimiter)[0].strip()
                
                # Remove non-numeric characters
                clean_value = re.sub(r'[^0-9]', '', value)
                if clean_value:
                    return int(clean_value)
                else:
                    return None
            elif isinstance(value, list) and value:
                # If UPC is a list, take the first valid value
                for item in value:
                    if item is not None and not pd.isna(item):
                        return self._process_upc_value(item)
                return None
            else:
                return None
        except (ValueError, TypeError):
            return None
    
    def _transform_data(self, product_data: Dict[str, Any], 
                       schema: Dict[str, Any],
                       category: str,
                       confidence: float) -> Dict[str, Any]:
        """
        Transform product data according to the schema.
        
        Args:
            product_data: Dictionary containing product attributes and values
            schema: Schema definition for the product category
            category: The identified category
            confidence: Confidence score of the category matching
            
        Returns:
            Standardized product data
        """
        with self._track_time("transform_data"):
            result = {
                "_schema": {
                    "category": category,
                    "confidence": confidence,
                    "version": schema.get("version", "1.0"),
                    "timestamp": datetime.datetime.now().isoformat(),
                    "broad_category": get_broad_category(category)
                }
            }
            
            # Create a normalized view of product data with aliases resolved
            normalized_data = self._normalize_attribute_names(product_data)
            
            # Get schema attributes and determine the mapping approach
            schema_attrs = set(schema.get("attributes", {}).keys())
            required_attrs = set(schema.get("required", []))
            optional_attrs = set(schema.get("optional", []))
            
            # Combine all target attributes
            all_target_attrs = schema_attrs | required_attrs | optional_attrs
            
            # Map attributes using traditional methods first
            attr_mapping = self._map_attributes_traditional(normalized_data, all_target_attrs)
            
            # If NLP is enabled and we have unmapped attributes, try NLP mapping
            if self.use_nlp and len(attr_mapping) < len(all_target_attrs):
                unmapped_attrs = all_target_attrs - set(attr_mapping.keys())
                nlp_mapping = self._map_attributes_with_nlp(normalized_data, unmapped_attrs, schema)
                attr_mapping.update(nlp_mapping)
            
            # Apply the mapping to create standardized data
            for target_attr in all_target_attrs:
                if target_attr in attr_mapping:
                    source_attr, confidence = attr_mapping[target_attr]
                    
                    # Get the schema for this attribute
                    attr_schema = schema.get("attributes", {}).get(target_attr, {})
                    
                    # Get the value from normalized data
                    value = normalized_data.get(source_attr)
                    
                    # Process the value according to the schema
                    if value is not None:
                        # Special handling for UPC field
                        if target_attr.lower() == "upc":
                            result[target_attr] = self._process_upc_value(value)
                        else:
                            # Normal attribute processing
                            processed_value = self._process_attribute(target_attr, value, attr_schema)
                            result[target_attr] = processed_value
            
            # If schema has an "include_unmapped" flag, include attributes not in the schema
            if schema.get("include_unmapped", True):  # Default to True to include unmapped attributes
                mapped_attrs = set(result.keys()) | {"_schema"}
                for attr, value in normalized_data.items():
                    if attr not in mapped_attrs and not attr.startswith("_") and attr != "keyval":
                        # Special handling for UPC field
                        if attr.lower() == "upc":
                            result[attr] = self._process_upc_value(value)
                        else:
                            # Include but mark it as unmapped
                            result[attr] = value
            
            # Ensure all attribute keys are consistently formatted
            result = self._ensure_consistent_attribute_format(result)
            
            return result
    
    def _map_attributes_traditional(self, 
                                  normalized_data: Dict[str, Any],
                                  target_attrs: Set[str]) -> Dict[str, Tuple[str, float]]:
        """
        Map attributes using traditional methods (direct matching and aliases).
        
        Args:
            normalized_data: Normalized product data
            target_attrs: Set of target attribute names from schema
            
        Returns:
            Dictionary mapping target attributes to (source_attribute, confidence) tuples
        """
        mapping = {}
        
        # First pass: direct matches
        for source_attr in normalized_data:
            if source_attr in target_attrs:
                mapping[source_attr] = (source_attr, 1.0)
        
        # Second pass: try aliases
        for source_attr in normalized_data:
            # Skip already mapped attributes
            if source_attr in mapping:
                continue
                
            # Try to find a matching alias
            source_normalized = normalize_attribute_name(source_attr)
            for target_attr in target_attrs:
                if target_attr in mapping:
                    continue
                    
                target_normalized = normalize_attribute_name(target_attr)
                
                # Exact match on normalized names
                if source_normalized == target_normalized:
                    mapping[target_attr] = (source_attr, 0.9)
                    break
                    
                # Check if source is an alias of target
                if source_attr in self.attribute_aliases and self.attribute_aliases[source_attr] == target_attr:
                    mapping[target_attr] = (source_attr, 0.9)
                    break
                    
                # Check if target is an alias of source
                if target_attr in self.attribute_aliases and self.attribute_aliases[target_attr] == source_attr:
                    mapping[target_attr] = (source_attr, 0.9)
                    break
        
        # Third pass: fuzzy matching for remaining attributes
        for target_attr in target_attrs:
            if target_attr in mapping:
                continue
                
            best_match = None
            best_score = 0
            
            for source_attr in normalized_data:
                # Skip already mapped sources to avoid conflicts
                if any(source_attr == src for tgt, (src, _) in mapping.items()):
                    continue
                    
                # Calculate string similarity
                from thefuzz import fuzz
                ratio = fuzz.ratio(target_attr, source_attr) / 100
                partial_ratio = fuzz.partial_ratio(target_attr, source_attr) / 100
                score = max(ratio, partial_ratio)
                
                if score > best_score and score > 0.7:  # 70% threshold
                    best_score = score
                    best_match = source_attr
            
            if best_match:
                mapping[target_attr] = (best_match, best_score)
        
        return mapping
    
    def _map_attributes_with_nlp(self,
                               normalized_data: Dict[str, Any],
                               target_attrs: Set[str],
                               schema: Dict[str, Any]) -> Dict[str, Tuple[str, float]]:
        """
        Map attributes using NLP techniques for semantic matching.
        
        Args:
            normalized_data: Normalized product data
            target_attrs: Set of target attribute names from schema
            schema: Schema dictionary with attribute type information
            
        Returns:
            Dictionary mapping target attributes to (source_attribute, confidence) tuples
        """
        # Check if we have the necessary NLP components
        if not self.nlp:
            return self._map_attributes_traditional(normalized_data, target_attrs)
            
        # Get unique cache key for this mapping operation
        cache_key = (
            frozenset(normalized_data.keys()),
            frozenset(target_attrs),
            schema.get("category", "unknown")
        )
        
        # Check if we have a cached result
        if cache_key in self.attribute_mapping_cache:
            return self.attribute_mapping_cache[cache_key]
            
        # Start with traditional mapping as a baseline
        mapping = self._map_attributes_traditional(normalized_data, target_attrs)
        unmapped_targets = {t for t in target_attrs if t not in mapping}
        
        # If all targets are mapped, return early
        if not unmapped_targets:
            self.attribute_mapping_cache[cache_key] = mapping
            return mapping
            
        # Get all unmapped source attributes
        mapped_sources = {source for target, (source, conf) in mapping.items()}
        unmapped_sources = {s for s in normalized_data if s not in mapped_sources}
        
        # If no unmapped sources or targets, return early
        if not unmapped_sources or not unmapped_targets:
            self.attribute_mapping_cache[cache_key] = mapping
            return mapping
        
        # Convert sets to lists for NLP processing
        source_attrs = list(unmapped_sources)
        target_attrs_list = list(unmapped_targets)
        
        # Calculate semantic similarity for all pairs
        similarity_matrix = {}
        for source_attr in source_attrs:
            source_values = [normalized_data[source_attr]] if not isinstance(normalized_data[source_attr], list) else normalized_data[source_attr]
            
            for target_attr in target_attrs_list:
                # Get target schema if available
                target_schema = schema.get("attributes", {}).get(target_attr, {})
                target_values = []
                
                # If schema has example values, use them
                if "examples" in target_schema:
                    target_values = target_schema["examples"]
                    
                # Calculate hybrid similarity score
                similarity = self.nlp.calculate_hybrid_similarity(
                    source_attr, 
                    target_attr,
                    source_values,
                    target_values
                )
                
                # Store similarity
                similarity_matrix[(source_attr, target_attr)] = similarity
        
        # Find best matches
        available_sources = set(source_attrs)
        
        for target_attr in target_attrs_list:
            if not available_sources:
                break
                
            # Find best source match for this target
            best_source = None
            best_score = 0
            
            for source_attr in available_sources:
                # Skip already mapped sources to avoid conflicts
                if any(source_attr == src for tgt, (src, _) in mapping.items()):
                    continue
                    
                # Calculate string similarity
                from thefuzz import fuzz
                ratio = fuzz.ratio(target_attr, source_attr) / 100
                partial_ratio = fuzz.partial_ratio(target_attr, source_attr) / 100
                score = max(ratio, partial_ratio)
                
                if score > best_score and score > 0.7:  # 70% threshold
                    best_score = score
                    best_match = source_attr
            
            if best_match:
                mapping[target_attr] = (best_match, best_score)
                available_sources.remove(best_match)
                
        # Cache and return the results
        self.attribute_mapping_cache[cache_key] = mapping
        return mapping
    
    def _normalize_attribute_names(self, product_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize attribute names using aliases and clean formatting.
        
        Args:
            product_data: Product data with original attribute names
            
        Returns:
            Product data with normalized attribute names
        """
        from src.utils.schema_standardizer import standardize_attribute_name, ATTRIBUTE_STANDARDIZATION
        
        with self._track_time("normalize_attributes"):
            normalized = {}
            
            # Use the standardized attribute names mapping
            for attr, value in product_data.items():
                # Skip internal attributes, keyval, and None values
                if attr.startswith("_") or attr == "keyval" or value is None or pd.isna(value) or value == "":
                    continue
                    
                # Apply standardization
                std_attr = standardize_attribute_name(attr)
                normalized[std_attr] = value
            
            # Special handling for parsed_json field if it exists
            if "parsed_json" in product_data and isinstance(product_data["parsed_json"], dict):
                for attr, value in product_data["parsed_json"].items():
                    # Skip if already processed or null value
                    if attr in normalized or value is None or pd.isna(value) or value == "":
                        continue
                    
                    # Apply standardization
                    std_attr = standardize_attribute_name(attr)
                    normalized[std_attr] = value
            
            return normalized
    
    def _process_attribute(self, attr_name: str, 
                          value: Any, 
                          attr_schema: Dict[str, Any]) -> Any:
        """
        Process a single attribute according to its schema definition.
        
        Args:
            attr_name: Name of the attribute
            value: Value of the attribute
            attr_schema: Schema definition for this attribute
            
        Returns:
            Processed attribute value
        """
        # Handle null/missing values
        if value is None:
            return attr_schema.get("default", None)
        
        # Special handling for price fields
        if attr_name.lower() == 'price' and isinstance(value, str):
            return self._clean_price_value(value)
        
        # Get the expected type
        expected_type = attr_schema.get("type", "string")
        
        # Apply normalization if defined in schema
        if "normalization" in attr_schema:
            value = self._apply_normalization(value, attr_schema["normalization"])
        
        # Convert value to the expected type
        converter = self.type_converters.get(expected_type, self._convert_to_string)
        converted_value = converter(value, attr_schema)
        
        # Apply validation if defined in schema
        if "validation" in attr_schema and not self._validate_value(converted_value, attr_schema["validation"]):
            logger.warning(f"Validation failed for attribute {attr_name}")
            if "default" in attr_schema:
                return attr_schema["default"]
        
        # Apply enumeration if defined (map to standard values)
        if "enum" in attr_schema and converted_value is not None:
            str_value = str(converted_value).lower()
            for enum_value, aliases in attr_schema["enum"].items():
                if str_value in [a.lower() for a in aliases]:
                    return enum_value
        
        return converted_value
    
    def _apply_normalization(self, value: Any, normalization: Dict[str, Any]) -> Any:
        """
        Apply normalization rules to a value.
        
        Args:
            value: The value to normalize
            normalization: Normalization rules
            
        Returns:
            Normalized value
        """
        if not isinstance(value, str):
            value = str(value)
        
        # Apply lowercase/uppercase transformation
        if normalization.get("case") == "lower":
            value = value.lower()
        elif normalization.get("case") == "upper":
            value = value.upper()
        
        # Apply trim
        if normalization.get("trim", False):
            value = value.strip()
        
        # Apply regex replacement
        if "replace" in normalization:
            for pattern, replacement in normalization["replace"].items():
                value = re.sub(pattern, replacement, value)
        
        return value
    
    def _validate_value(self, value: Any, validation: Dict[str, Any]) -> bool:
        """
        Validate a value against validation rules.
        
        Args:
            value: The value to validate
            validation: Validation rules
            
        Returns:
            True if validation passes, False otherwise
        """
        # Skip validation for None values
        if value is None:
            return True
        
        # Type validation is already handled by conversion
        
        # Check minimum/maximum for numeric values
        if isinstance(value, (int, float)):
            if "minimum" in validation and value < validation["minimum"]:
                return False
            if "maximum" in validation and value > validation["maximum"]:
                return False
        
        # Check min/max length for strings
        if isinstance(value, str):
            if "minLength" in validation and len(value) < validation["minLength"]:
                return False
            if "maxLength" in validation and len(value) > validation["maxLength"]:
                return False
            
            # Check pattern for strings
            if "pattern" in validation and not re.match(validation["pattern"], value):
                return False
        
        # Check array constraints
        if isinstance(value, list):
            if "minItems" in validation and len(value) < validation["minItems"]:
                return False
            if "maxItems" in validation and len(value) > validation["maxItems"]:
                return False
        
        return True
    
    def _create_minimal_standardized_data(self, 
                                        product_data: Dict[str, Any], 
                                        schema: Dict[str, Any],
                                        broad_category: Optional[str] = None) -> Dict[str, Any]:
        """Create minimal standardized data from product data and schema.
        
        Args:
            product_data: Product data to standardize
            schema: Schema to apply
            broad_category: Optional broad category
            
        Returns:
            Standardized product data
        """
        try:
            # Parse keyval JSON if present
            keyval_data = {}
            if 'keyval' in product_data:
                try:
                    keyval_data = json.loads(product_data['keyval'])[0]
                except (json.JSONDecodeError, IndexError) as e:
                    logger.warning(f"Error parsing keyval JSON: {str(e)}")

            # Convert numeric UPC to string
            upc = product_data.get('upc', '')
            if isinstance(upc, (int, float)):
                upc = str(int(upc))
            
            # Initialize standardized data with core fields
            standardized = {
                "id": product_data.get('sku', ''),
                "name": str(keyval_data.get('product_name', '')),
                "description": str(keyval_data.get('description', keyval_data.get('Product Description', ''))),
                "brand": str(keyval_data.get('brand', keyval_data.get('Brand', ''))),
                "category": schema['category'],
                "broad_category": broad_category,
                "attributes": {},
                "metadata": {
                    "upc": upc,
                    "sku": str(product_data.get('sku', '')),
                    "retailer": str(product_data.get('retailer_name', '')),
                    "data_source": str(product_data.get('data_source', '')),
                    "country": str(product_data.get('country_name', '')),
                    "export_timestamp": str(product_data.get('export_timestamp', ''))
                },
                "images": [
                    str(value) for key, value in keyval_data.items() 
                    if key.startswith('image url') and value
                ],
                "schema_version": schema.get("version", "1.0")
            }
            
            # Add attributes based on schema definition
            if "attributes" in schema:
                for attr_name, attr_details in schema["attributes"].items():
                    # Use standardized attribute name from schema
                    std_name = attr_name.lower()
                    
                    # Look for the attribute value in keyval data with various possible keys
                    possible_keys = [
                        std_name,
                        attr_name,
                        attr_name.title(),
                        f"product_{std_name}",
                        f"item_{std_name}"
                    ]
                    
                    value = None
                    for key in possible_keys:
                        if key in keyval_data:
                            value = keyval_data[key]
                            break
                    
                    # Add the attribute if we found a value
                    if value is not None:
                        standardized["attributes"][std_name] = str(value)
                    else:
                        # Add empty string as default value
                        standardized["attributes"][std_name] = ""
            
            return standardized
            
        except Exception as e:
            logger.error(f"Error creating standardized data: {str(e)}")
            return None
    
    def batch_apply_schemas(self, products: List[Dict[str, Any]],
                          use_keycat: bool = True,
                          num_workers: int = 4,
                          show_progress: bool = True) -> List[Dict[str, Any]]:
        """
        Apply schemas to a batch of products in parallel.
        
        Args:
            products: List of product dictionaries
            use_keycat: Whether to use keycat field as a hint
            num_workers: Number of parallel workers
            show_progress: Whether to show a progress bar
            
        Returns:
            List of standardized product dictionaries
        """
        standardized_products = []
        
        # Process in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Create tasks
            futures = []
            for product in products:
                keycat = product.get('keycat') if use_keycat else None
                futures.append(executor.submit(self.apply_schema, product, keycat))
            
            # Process results with optional progress bar
            if show_progress:
                futures_iterator = tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc="Applying schemas",
                    unit="product"
                )
            else:
                futures_iterator = concurrent.futures.as_completed(futures)
            
            # Collect results
            for future in futures_iterator:
                standardized_products.append(future.result())
        
        return standardized_products
    
    # Type conversion methods with enhanced handling
    def _convert_to_string(self, value: Any, schema: Dict[str, Any]) -> Optional[str]:
        """Convert value to string."""
        if value is None:
            return None
        return str(value)
    
    def _convert_to_integer(self, value: Any, schema: Dict[str, Any]) -> Optional[int]:
        """Convert value to integer."""
        if value is None or pd.isna(value):
            return None
        try:
            if isinstance(value, str):
                # Skip empty strings or strings with only whitespace
                if not value.strip():
                    return None
                # Remove non-numeric characters except for negation
                value = re.sub(r'[^0-9\-]', '', value)
                if not value:
                    return schema.get("default", None)
            return int(float(value))
        except (ValueError, TypeError):
            logger.warning(f"Failed to convert '{value}' to integer")
            return schema.get("default", None)
    
    def _convert_to_float(self, value: Any, schema: Dict[str, Any]) -> Optional[float]:
        """Convert value to float."""
        if value is None or pd.isna(value):
            return None
        try:
            if isinstance(value, str):
                # Skip empty strings or strings with only whitespace
                if not value.strip():
                    return None
                # Remove non-numeric characters except decimal point and negation
                value = re.sub(r'[^0-9\.\-]', '', value)
                if not value or value == '.':
                    return schema.get("default", None)
            return float(value)
        except (ValueError, TypeError):
            logger.warning(f"Failed to convert '{value}' to float")
            return schema.get("default", None)
    
    def _convert_to_boolean(self, value: Any, schema: Dict[str, Any]) -> Optional[bool]:
        """Convert value to boolean."""
        if value is None or pd.isna(value):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            value = value.lower().strip()
            if not value:
                return None
            return value in ('true', 'yes', 'y', '1', 'on')
        return bool(value)
    
    def _convert_to_date(self, value: Any, schema: Dict[str, Any]) -> Optional[str]:
        """Convert value to ISO format date string."""
        if value is None or pd.isna(value):
            return None
        
        if isinstance(value, (datetime.date, datetime.datetime)):
            return value.isoformat()
        
        if isinstance(value, str):
            # Try different date formats
            formats = [
                "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y",
                "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
                "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S"
            ]
            
            for fmt in formats:
                try:
                    dt = datetime.datetime.strptime(value, fmt)
                    return dt.isoformat()
                except ValueError:
                    continue
        
        logger.warning(f"Failed to convert '{value}' to date")
        return value
    
    def _convert_to_array(self, value: Any, schema: Dict[str, Any]) -> List[Any]:
        """Convert value to array."""
        if value is None:
            return []
        
        if isinstance(value, list):
            return value
        
        if isinstance(value, str):
            # Try to parse as JSON array
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                # Try splitting by common delimiters
                for delimiter in [',', ';', '|']:
                    if delimiter in value:
                        return [item.strip() for item in value.split(delimiter) if item.strip()]
        
        # If all else fails, wrap in list
        return [value]

    def _convert_to_object(self, value: Any, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Convert value to object."""
        if value is None:
            return {}
        
        if isinstance(value, dict):
            return value
        
        if isinstance(value, str):
            # Try to parse as JSON object
            try:
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        
        logger.warning(f"Failed to convert '{value}' to object")
        return {}
        
    def _convert_to_integer_string(self, value: Any, schema: Dict[str, Any]) -> Optional[str]:
        """Convert value to string that represents an integer."""
        if value is None:
            return None
        try:
            # Special handling for UPC field
            is_upc = False
            if schema and "name" in schema:
                is_upc = schema["name"].lower() == "upc"
            
            if is_upc:
                # Use our dedicated UPC processing method
                return self._process_upc_value(value)
            
            if isinstance(value, (int, float)):
                return str(int(value))
            elif isinstance(value, str):
                # Remove non-numeric characters except for negation
                clean_value = re.sub(r'[^0-9\-]', '', value)
                if not clean_value:
                    return schema.get("default", "0")
                return clean_value
            else:
                return str(int(float(value)))
        except (ValueError, TypeError):
            logger.warning(f"Failed to convert '{value}' to integer_string")
            if schema and "name" in schema and schema["name"].lower() == "upc":
                return 0  # Return as integer for UPC
            return schema.get("default", "0")
    
    def _convert_to_number_string(self, value: Any, schema: Dict[str, Any]) -> Optional[str]:
        """Convert value to string that represents a number."""
        if value is None:
            return None
        try:
            if isinstance(value, (int, float)):
                return str(value)
            elif isinstance(value, str):
                # Remove non-numeric characters except decimal point and negation
                clean_value = re.sub(r'[^0-9\.\-]', '', value)
                if not clean_value or clean_value == '.':
                    return schema.get("default", "0.0")
                return clean_value
            else:
                return str(float(value))
        except (ValueError, TypeError):
            logger.warning(f"Failed to convert '{value}' to number_string")
            return schema.get("default", "0.0")
    
    def _convert_to_boolean_string(self, value: Any, schema: Dict[str, Any]) -> Optional[str]:
        """Convert value to string that represents a boolean."""
        if value is None:
            return None
        
        if isinstance(value, bool):
            return str(value).lower()
        
        if isinstance(value, (int, float)):
            return "true" if value else "false"
        
        if isinstance(value, str):
            value = value.lower().strip()
            if value in ('true', 'yes', 'y', '1', 'on'):
                return "true"
            elif value in ('false', 'no', 'n', '0', 'off'):
                return "false"
        
        # Default behavior for anything else
        return "true" if value else "false"

    def _ensure_consistent_attribute_format(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensure all attribute names in the data are consistently formatted as lowercase with underscores.
        
        Args:
            data: Dictionary containing product attributes and values
            
        Returns:
            Dictionary with consistently formatted attribute names
        """
        from src.utils.schema_standardizer import standardize_attribute_name
        
        result = {}
        
        # Process all keys except special ones
        for key, value in data.items():
            if key == "_schema":
                # Keep schema information as is
                result[key] = value
            else:
                # Format key using the standardized attribute name function
                formatted_key = standardize_attribute_name(key)
                
                # Handle NaN values
                if pd.isna(value):
                    result[formatted_key] = None
                # Handle nested dictionaries
                elif isinstance(value, dict):
                    result[formatted_key] = self._ensure_consistent_attribute_format(value)
                # Handle lists of dictionaries
                elif isinstance(value, list) and value and isinstance(value[0], dict):
                    result[formatted_key] = [
                        self._ensure_consistent_attribute_format(item) if isinstance(item, dict) else 
                        (None if pd.isna(item) else item)
                        for item in value
                    ]
                else:
                    result[formatted_key] = value
        
        return result

    def _clean_price_value(self, price_value):
        """Clean price values by removing duplicates and separating discount information.
        
        Args:
            price_value: The price value to clean
            
        Returns:
            Cleaned price value (just the current price)
        """
        if not price_value or not isinstance(price_value, str):
            return price_value
        
        try:
            # Extract the first price value if there are duplicates
            # Pattern: $X.XX$X.XX or similar
            import re
            
            # First, check if there's a discount pattern like "-XX% $X.XX$X.XXList:$Y.YY"
            discount_match = re.search(r'(-\d+%)\s+(\$\d+\.\d+).*?List:.*?(\$\d+\.\d+)', price_value)
            if discount_match:
                # Just return the current price, the calling method will handle adding the other attributes
                return discount_match.group(2)
            
            # Check for simple duplicate price pattern like "$X.XX$X.XX"
            duplicate_match = re.search(r'(\$\d+\.\d+)\$\d+\.\d+', price_value)
            if duplicate_match:
                return duplicate_match.group(1)
            
            # If no patterns match, return the original value
            return price_value
        except Exception as e:
            logger.warning(f"Error cleaning price value '{price_value}': {str(e)}")
            return price_value

    def _sanitize_value(self, key: str, value: Any) -> Any:
        """Sanitize a value to ensure it contains no NaN values.
        
        Args:
            key: The attribute key (for type inference)
            value: The value to sanitize
            
        Returns:
            Sanitized value (never NaN)
        """
        # Handle None and NaN
        if value is None or pd.isna(value):
            # Determine best default based on key name
            key_lower = key.lower()
            
            # Numeric fields
            if any(term in key_lower for term in ['price', 'cost', 'amount', 'weight', 'count', 'quantity', 'number']):
                return 0
            # ID fields
            elif any(term in key_lower for term in ['id', 'sku', 'upc', 'code', 'identifier']):
                return ""
            # Boolean fields
            elif any(term in key_lower for term in ['is_', 'has_', 'available', 'enabled', 'active']):
                return False
            # String fields
            else:
                return ""
        
        # Handle various value types
        if isinstance(value, (list, dict)):
            return value  # Keep complex types as-is
        elif isinstance(value, (int, float)):
            # Check for NaN again in case of float
            if pd.isna(value):
                return 0
            return value
        elif isinstance(value, str):
            return value
        elif isinstance(value, bool):
            return value
        
        # Convert any other types to string
        try:
            return str(value)
        except:
            return ""
    
    def _sanitize_output(self, output: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize the entire output structure to ensure no NaN values.
        
        Args:
            output: The output data structure
            
        Returns:
            Sanitized output with no NaN values
        """
        if isinstance(output, dict):
            sanitized = {}
            for key, value in output.items():
                if pd.isna(value):
                    # Determine default based on key name
                    key_lower = key.lower()
                    if any(term in key_lower for term in ['price', 'cost', 'amount', 'weight', 'count']):
                        sanitized[key] = 0
                    elif key_lower in ['sku', 'upc', 'id']:
                        sanitized[key] = ""
                    else:
                        sanitized[key] = None
                elif isinstance(value, (dict, list)):
                    sanitized[key] = self._sanitize_output(value)
                else:
                    sanitized[key] = value
            return sanitized
        elif isinstance(output, list):
            return [self._sanitize_output(item) if isinstance(item, (dict, list)) else 
                    (None if pd.isna(item) else item) for item in output]
        else:
            return None if pd.isna(output) else output


# Example usage
if __name__ == "__main__":
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(description="Test SchemaApplier with sample product data")
    parser.add_argument("schema_dir", help="Directory containing schema files")
    parser.add_argument("--mapping-dir", default="mappings", help="Directory containing category mapping files")
    parser.add_argument("--sample", help="JSON file containing sample product data", required=True)
    parser.add_argument("--keycat", help="Optional keycat value to use", default=None)
    parser.add_argument("--output", help="Output file for standardized data", default=None)
    parser.add_argument("--use-nlp", action="store_true", help="Enable NLP capabilities")
    parser.add_argument("--clear-output", action="store_true", help="Clear output directory before processing")
    parser.add_argument("--clear-all", action="store_true", help="Clear all files in the output directory, not just the target file")
    
    args = parser.parse_args()
    
    # Clear output based on the requested options
    if args.output:
        output_file = args.output
        output_dir = os.path.dirname(output_file)
        
        # Create output directory if it doesn't exist
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.info(f"Created directory: {output_dir}")
        
        # Remove the specific output file if it exists and --clear-output is specified
        if args.clear_output and os.path.exists(output_file):
            try:
                os.remove(output_file)
                logger.info(f"Removed existing output file: {output_file}")
            except Exception as e:
                logger.error(f"Error removing output file {output_file}: {str(e)}")
        
        # If --clear-all is specified, clear all files in the output directory
        if args.clear_all and output_dir and os.path.exists(output_dir):
            try:
                # Clear existing files in the directory
                for filename in os.listdir(output_dir):
                    file_path = os.path.join(output_dir, filename)
                    try:
                        if os.path.isfile(file_path):
                            os.unlink(file_path)
                            logger.info(f"Removed file: {file_path}")
                        elif os.path.isdir(file_path):
                            shutil.rmtree(file_path)
                            logger.info(f"Removed directory: {file_path}")
                    except Exception as e:
                        logger.error(f"Error removing {file_path}: {str(e)}")
                
                logger.info(f"Cleared all files in output directory: {output_dir}")
            except Exception as e:
                logger.error(f"Error clearing output directory {output_dir}: {str(e)}")
    
    # Initialize the applier
    applier = SchemaApplier(args.schema_dir, args.mapping_dir, use_nlp=args.use_nlp)
    
    # Load sample data
    with open(args.sample, 'r', encoding='utf-8') as f:
        sample_data = json.load(f)
    
    print(f"Processing sample with {len(sample_data)} attributes...")
    
    # Apply schema with timing
    start_time = time.time()
    standardized = applier.apply_schema(sample_data, args.keycat)
    duration = time.time() - start_time
    
    print(f"Schema application completed in {duration:.4f} seconds")
    print(f"Standardized data has {len(standardized)} attributes")
    
    # Output results
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(standardized, f, indent=2)
        print(f"Standardized data written to {args.output}")
    else:
        print(json.dumps(standardized, indent=2))
        
    # Print timing information
    print("\nTiming information:")
    for operation, time_taken in applier.timings.items():
        print(f"  {operation}: {time_taken:.4f} seconds")
