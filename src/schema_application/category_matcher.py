#!/usr/bin/env python3
"""
category_matcher.py - Enhanced category matcher with NLP capabilities

This module provides functionality to identify the most appropriate category for a product
based on its attributes, using advanced NLP techniques alongside traditional methods.
"""

import os
import json
import logging
import re
import time
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional, Union, Any
import concurrent.futures
from tqdm import tqdm

# Import NLP utilities
import sys
import os

# Add parent directory to path if running as script
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.utils.nlp_utils import NLPProcessor, normalize_attribute_name
from src.utils.broad_category_mapping import get_broad_category

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CategoryMatcher:
    """
    Enhanced matcher that identifies the most appropriate category for a product.
    
    This class uses a combination of traditional attribute matching, text similarity,
    and NLP techniques to find the best category for a product.
    """
    
    def __init__(self, schema_directory: str, mapping_directory: str = "mappings", 
                 use_nlp: bool = True, cache_dir: Optional[str] = None):
        """
        Initialize the CategoryMatcher with schemas from the given directory.
        
        Args:
            schema_directory: Path to the directory containing schema files
            mapping_directory: Path to the directory containing category mapping files
            use_nlp: Whether to use NLP capabilities
            cache_dir: Optional directory for model caching
        """
        self.schema_directory = schema_directory
        self.mapping_directory = mapping_directory
        self.use_nlp = use_nlp
        self.cache_dir = cache_dir
        
        # Schema data structures
        self.schemas = {}
        self.category_attributes = defaultdict(set)
        self.attribute_to_categories = defaultdict(set)
        self.category_keywords = defaultdict(set)
        
        # Category mapping data
        self.category_mapping = {}
        self.regex_patterns = []
        
        # Initialize NLP processor if enabled
        self.nlp = NLPProcessor(cache_dir=cache_dir) if use_nlp else None
        
        # Performance tracking
        self.timings = {}
        
        # Load schemas and build lookup data structures
        self._load_schemas()
        self._load_category_mapping()
        self._build_lookup_tables()
        
        logger.info(f"Initialized CategoryMatcher with {len(self.schemas)} schemas")
        if use_nlp:
            logger.info("NLP capabilities enabled")
    
    def _track_time(self, operation: str):
        """Context manager for tracking operation time."""
        class Timer:
            def __init__(self, matcher, operation):
                self.matcher = matcher
                self.operation = operation
                
            def __enter__(self):
                self.start_time = time.time()
                return self
                
            def __exit__(self, *args):
                duration = time.time() - self.start_time
                self.matcher.timings[self.operation] = duration
                logger.debug(f"{self.operation} completed in {duration:.4f} seconds")
                
        return Timer(self, operation)
    
    def _load_schemas(self) -> None:
        """Load all schema files from the schema directory."""
        with self._track_time("load_schemas"):
            schema_files = [f for f in os.listdir(self.schema_directory) 
                            if f.endswith('.json') and not f.startswith('.')]
            
            logger.info(f"Found {len(schema_files)} schema files")
            
            for filename in schema_files:
                try:
                    category_name = os.path.splitext(filename)[0]
                    file_path = os.path.join(self.schema_directory, filename)
                    
                    with open(file_path, 'r', encoding='utf-8') as f:
                        schema = json.load(f)
                    
                    self.schemas[filename] = schema
                    
                except Exception as e:
                    logger.error(f"Error loading schema from {filename}: {str(e)}")
    
    def _load_category_mapping(self) -> None:
        """Load category mapping file if available."""
        with self._track_time("load_category_mapping"):
            mapping_file = os.path.join(self.mapping_directory, "category_mapping.json")
            if os.path.exists(mapping_file):
                try:
                    with open(mapping_file, 'r', encoding='utf-8') as f:
                        mapping_data = json.load(f)
                        self.category_mapping = mapping_data.get("category_mapping", {})
                        
                        # Compile regex patterns for efficient matching
                        for pattern, schema in mapping_data.get("regex_patterns", {}).items():
                            try:
                                compiled_pattern = re.compile(pattern, re.IGNORECASE)
                                self.regex_patterns.append((compiled_pattern, schema))
                            except re.error:
                                logger.warning(f"Invalid regex pattern in mapping: {pattern}")
                    
                    logger.info(f"Loaded category mapping with {len(self.category_mapping)} exact matches and {len(self.regex_patterns)} regex patterns")
                except Exception as e:
                    logger.error(f"Error loading category mapping: {str(e)}")
    
    def _build_lookup_tables(self) -> None:
        """
        Build lookup tables for efficient category matching.
        
        Creates mappings between:
        - Categories and their attributes
        - Attributes and the categories they appear in
        - Categories and their keywords
        """
        with self._track_time("build_lookup_tables"):
            for category, schema in self.schemas.items():
                # Extract attributes from schema
                attributes = self._extract_attributes_from_schema(schema)
                
                # Add to category_attributes mapping
                self.category_attributes[category] = set(attributes)
                
                # Add to attribute_to_categories mapping
                for attr in attributes:
                    self.attribute_to_categories[attr].add(category)
                
                # Extract and add keywords from category name
                keywords = self._extract_keywords(category)
                self.category_keywords[category] = keywords
                
                # Extract and add keywords from common attribute values if available
                if 'common_values' in schema:
                    for attr, values in schema['common_values'].items():
                        for value in values:
                            if isinstance(value, str):
                                value_keywords = self._extract_keywords(value)
                                self.category_keywords[category].update(value_keywords)
    
    def _extract_attributes_from_schema(self, schema: Dict) -> List[str]:
        """
        Extract all attribute names from a schema.
        
        Args:
            schema: The schema dictionary
            
        Returns:
            List of attribute names
        """
        attributes = []
        
        if 'attributes' in schema:
            attributes.extend(schema['attributes'].keys())
        
        if 'required' in schema:
            attributes.extend([attr for attr in schema['required'] if attr not in attributes])
            
        if 'optional' in schema:
            attributes.extend([attr for attr in schema['optional'] if attr not in attributes])
        
        return attributes
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """
        Extract keywords from text by splitting on non-alphanumeric characters.
        
        Args:
            text: Text to extract keywords from
            
        Returns:
            Set of lowercase keywords
        """
        # Split on non-alphanumeric characters and convert to lowercase
        if not text:
            return set()
            
        keywords = set(re.split(r'[^a-zA-Z0-9]', text.lower()))
        # Remove empty strings
        keywords.discard('')
        # Remove common words and single characters (except certain meaningful ones)
        stop_words = {'and', 'or', 'the', 'in', 'on', 'at', 'by', 'for', 'with', 'about'}
        meaningful_single_chars = {'s', 'l', 'm', 'xl'}  # Size indicators and similar
        
        filtered_keywords = {kw for kw in keywords 
                            if (len(kw) > 1 or kw in meaningful_single_chars) 
                            and kw not in stop_words}
        
        return filtered_keywords
    
    def identify_category(self, product_data: Dict[str, Any], 
                          keycat: Optional[str] = None,
                          confidence_threshold: float = 0.3) -> Tuple[str, float]:
        """
        Identify the most appropriate category for a product.
        
        Args:
            product_data: Dictionary containing product attributes and values
            keycat: Optional category hint from the 'keycat' field
            confidence_threshold: Minimum confidence threshold for matches
            
        Returns:
            Tuple of (category_name, confidence_score)
        """
        with self._track_time("identify_category"):
            if keycat:
                # First try exact match with original keycat
                schema_name = f"{keycat}.json"
                if schema_name in self.schemas:
                    return keycat, 1.0

                # Try with original keycat and _schema suffix
                schema_name = f"{keycat}_schema.json"
                if schema_name in self.schemas:
                    return keycat, 1.0

                # Try with normalized name but preserve original keycat
                normalized_keycat = re.sub(r'[^a-zA-Z0-9]', '_', keycat.lower())
                schema_name = f"{normalized_keycat}.json"
                if schema_name in self.schemas:
                    return keycat, 0.95

                schema_name = f"{normalized_keycat}_schema.json"
                if schema_name in self.schemas:
                    return keycat, 0.95

                # Check category mapping
                if keycat in self.category_mapping:
                    schema_file = self.category_mapping[keycat]
                    return keycat, 1.0

                # Try regex patterns while preserving original keycat
                for pattern, schema_file in self.regex_patterns:
                    if pattern.match(keycat):
                        return keycat, 0.9

                # Try fuzzy matching while preserving original category names
                best_match = None
                best_score = 0
                original_keycat = keycat  # Store original for return

                # Normalize for matching but keep original for return
                keycat_normalized = re.sub(r'[^a-zA-Z0-9\s]', ' ', keycat.lower())
                keycat_words = set(keycat_normalized.split())

                # Find best matching schema
                for schema_file in self.schemas.keys():
                    if not schema_file.endswith('.json'):
                        continue

                    # Get original category name from schema
                    schema_data = self.schemas[schema_file]
                    original_category = schema_data.get('category', '')
                    if not original_category:
                        original_category = schema_file.replace('_schema.json', '').replace('.json', '')

                    # Normalize schema name for matching
                    schema_normalized = re.sub(r'[^a-zA-Z0-9\s]', ' ', original_category.lower())
                    schema_words = set(schema_normalized.split())

                    # Calculate word overlap
                    common_words = keycat_words.intersection(schema_words)
                    if common_words:
                        # Calculate score based on word overlap percentage
                        score = len(common_words) / max(len(keycat_words), len(schema_words))

                        # Boost score for exact word matches
                        if keycat.lower() in original_category.lower():
                            score += 0.2

                        # Update best match if better score
                        if score > best_score and score > 0.5:
                            best_score = score
                            best_match = original_category

                if best_match:
                    logger.info(f"Found fuzzy match for keycat '{keycat}': {best_match} (score: {best_score:.2f})")
                    return keycat, best_score  # Return original keycat

            # If no keycat match, proceed with attribute and value matching
            attributes = set(product_data.keys())
            attr_matches = self._match_by_attributes(attributes)
            keyword_matches = self._match_by_product_values(product_data)
            
            nlp_matches = {}
            if self.use_nlp and self.nlp:
                nlp_matches = self._match_by_nlp(product_data)
                
            combined_scores = self._combine_scores(attr_matches, keyword_matches, nlp_matches)
            
            if combined_scores:
                best_category = max(combined_scores.items(), key=lambda x: x[1])
                if best_category[1] >= confidence_threshold:
                    # Get original category name from schema
                    schema_file = f"{best_category[0]}.json"
                    if schema_file in self.schemas:
                        original_category = self.schemas[schema_file].get('category', best_category[0])
                        return original_category, best_category[1]
                    return best_category[0], best_category[1]
            
            logger.warning(f"No suitable category found for product")
            return ("generic", 0.1)
    
    def _match_by_attributes(self, product_attrs: Set[str]) -> Dict[str, float]:
        """
        Match product to categories based on attribute overlap.
        
        Args:
            product_attrs: Set of product attribute names
            
        Returns:
            Dictionary mapping category names to confidence scores
        """
        scores = {}
        
        for category, schema_attrs in self.category_attributes.items():
            if not schema_attrs:
                continue
                
            # Calculate Jaccard similarity: |A ∩ B| / |A ∪ B|
            intersection = len(product_attrs.intersection(schema_attrs))
            union = len(product_attrs.union(schema_attrs))
            
            if union > 0:
                similarity = intersection / union
                
                # Adjust score based on the number of matching required attributes
                required_attrs = set(self.schemas[category].get('required', []))
                if required_attrs:
                    required_match_ratio = len(product_attrs.intersection(required_attrs)) / len(required_attrs)
                    # Weight required attributes more heavily
                    similarity = (similarity + 2 * required_match_ratio) / 3
                
                scores[category] = similarity
        
        # Filter to top matches with reasonable confidence
        return {k: v for k, v in scores.items() if v > 0.3}
    
    def _match_by_keyword(self, text: str) -> Optional[Tuple[str, float]]:
        """
        Match text to categories based on keyword overlap.
        
        Args:
            text: Text to extract keywords from
            
        Returns:
            Tuple of (category_name, confidence_score) or None
        """
        if not text:
            return None
            
        text_keywords = self._extract_keywords(text)
        if not text_keywords:
            return None
            
        best_match = None
        best_score = 0
        
        for category, keywords in self.category_keywords.items():
            if not keywords:
                continue
                
            # Calculate keyword overlap
            overlap = len(text_keywords.intersection(keywords))
            if overlap > 0:
                # Score based on percentage of text keywords found in category
                score = overlap / len(text_keywords)
                
                if score > best_score:
                    best_score = score
                    best_match = category
        
        if best_match and best_score > 0.2:  # Minimum threshold
            return (best_match, best_score)
            
        return None
    
    def _match_by_product_values(self, product_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Match product to categories based on keywords in product values.
        
        Args:
            product_data: Dictionary containing product attributes and values
            
        Returns:
            Dictionary mapping category names to confidence scores
        """
        scores = defaultdict(float)
        
        # Extract keywords from product values
        all_value_text = ' '.join(str(v) for v in product_data.values() if v)
        value_keywords = self._extract_keywords(all_value_text)
        
        if not value_keywords:
            return {}
            
        # Match value keywords against category keywords
        for category, keywords in self.category_keywords.items():
            if not keywords:
                continue
                
            # Calculate keyword overlap
            overlap = len(value_keywords.intersection(keywords))
            if overlap > 0:
                # Score based on overlap and keyword significance
                score = overlap / max(len(keywords), 1)  # Avoid division by zero
                scores[category] += score
        
        # Normalize scores
        max_score = max(scores.values()) if scores else 1
        return {k: v/max_score for k, v in scores.items() if v > 0.2}
    
    def _match_by_nlp(self, product_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Match product to categories using NLP similarity.
        
        Args:
            product_data: Dictionary containing product attributes and values
            
        Returns:
            Dictionary mapping category names to confidence scores
        """
        scores = {}
        
        # Skip if NLP not available
        if not self.nlp:
            return scores
            
        # Try to find key attributes that would help identify the category
        key_attributes = ['name', 'title', 'product_name', 'category', 'keycat', 'description']
        
        # Collect values for key attributes
        product_text = ""
        for attr in key_attributes:
            if attr in product_data and product_data[attr]:
                product_text += str(product_data[attr]) + " "
        
        # If no key attributes found, concatenate all values
        if not product_text:
            product_text = " ".join(str(v) for v in product_data.values() if v)
        
        # Truncate very long text
        product_text = product_text[:1000]
        
        # Calculate similarity with each category
        for category in self.schemas:
            category_name = os.path.splitext(category)[0] if category.endswith('.json') else category
            
            # Calculate similarity
            similarity = self.nlp.calculate_semantic_similarity(product_text, category_name)
            
            # Only include significant matches
            if similarity > 0.3:
                scores[category] = similarity
        
        return scores
    
    def _combine_scores(self, attr_scores: Dict[str, float], 
                       keyword_scores: Dict[str, float],
                       nlp_scores: Dict[str, float] = None) -> Dict[str, float]:
        """
        Combine scores from different matching methods.
        
        Args:
            attr_scores: Scores from attribute matching
            keyword_scores: Scores from keyword matching
            nlp_scores: Scores from NLP matching
            
        Returns:
            Combined scores
        """
        combined = defaultdict(float)
        
        # Combine attribute matching scores (weight: 0.4)
        for category, score in attr_scores.items():
            combined[category] += score * 0.4
            
        # Combine keyword matching scores (weight: 0.3)
        for category, score in keyword_scores.items():
            combined[category] += score * 0.3
            
        # Combine NLP matching scores if available (weight: 0.3)
        if nlp_scores:
            for category, score in nlp_scores.items():
                combined[category] += score * 0.3
                
        return dict(combined)
    
    def get_schema_for_category(self, category: str) -> Optional[Dict]:
        """
        Get the schema for a specific category.
        
        Args:
            category: Category name
            
        Returns:
            Schema dictionary or None if not found
        """
        # First check if it's a direct match to a schema file
        if category in self.schemas:
            return self.schemas[category]
        
        # Check if it's a filename match (with .json extension)
        schema_filename = f"{category}.json"
        if schema_filename in self.schemas:
            return self.schemas[schema_filename]
        
        # Check if it's a schema filename
        schema_filename = f"{category}_schema.json"
        if schema_filename in self.schemas:
            return self.schemas[schema_filename]
        
        # Try using the category mapping
        if category in self.category_mapping:
            schema_file = self.category_mapping[category]
            return self.schemas.get(schema_file)
        
        # Try regex patterns for fuzzy matching
        for pattern, schema_file in self.regex_patterns:
            if pattern.match(category):
                return self.schemas.get(schema_file)
                
        return None
    
    def batch_identify_categories(self, products: List[Dict[str, Any]], 
                               use_keycat: bool = True,
                               num_workers: int = 4,
                               show_progress: bool = True) -> List[Tuple[str, float]]:
        """
        Identify categories for a batch of products in parallel.
        
        Args:
            products: List of product dictionaries
            use_keycat: Whether to use keycat field as a hint
            num_workers: Number of parallel workers
            show_progress: Whether to show a progress bar
            
        Returns:
            List of (category_name, confidence_score) tuples
        """
        results = []
        
        # Process in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Create tasks
            futures = []
            for product in products:
                keycat = product.get('keycat') if use_keycat else None
                futures.append(executor.submit(self.identify_category, product, keycat))
            
            # Process results with optional progress bar
            if show_progress:
                futures_iterator = tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc="Identifying categories",
                    unit="product"
                )
            else:
                futures_iterator = concurrent.futures.as_completed(futures)
            
            # Collect results
            for future in futures_iterator:
                results.append(future.result())
        
        return results


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test the CategoryMatcher with sample product data")
    parser.add_argument("schema_dir", help="Directory containing schema files")
    parser.add_argument("--mapping-dir", help="Directory containing category mapping files", default="mappings")
    parser.add_argument("--sample", help="JSON file containing sample product data", default=None)
    parser.add_argument("--keycat", help="Optional keycat value to use", default=None)
    parser.add_argument("--use-nlp", action="store_true", help="Enable NLP capabilities")
    
    args = parser.parse_args()
    
    # Initialize the matcher
    matcher = CategoryMatcher(args.schema_dir, args.mapping_dir, use_nlp=args.use_nlp)
    
    # If sample file is provided, test with it
    if args.sample:
        with open(args.sample, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)
            
        print(f"Sample product with {len(sample_data)} attributes")
        
        # Identify category with timing
        start_time = time.time()
        category, confidence = matcher.identify_category(sample_data, args.keycat)
        duration = time.time() - start_time
        
        print(f"Identified category: {category} (confidence: {confidence:.2f})")
        print(f"Identification took {duration:.4f} seconds")
        
        # Display schema for the identified category
        schema = matcher.get_schema_for_category(category)
        if schema:
            print(f"\nSchema for {category}:")
            print(f"Total attributes: {len(schema.get('attributes', {}))}")
            print(f"Required attributes: {len(schema.get('required', []))}")
            
            # Print timing information
            print("\nTiming information:")
            for operation, time_taken in matcher.timings.items():
                print(f"  {operation}: {time_taken:.4f} seconds")
    else:
        # Just print schema stats
        print(f"Loaded {len(matcher.schemas)} schemas from {args.schema_dir}")
        print(f"Top 5 categories by attribute count:")
        sorted_cats = sorted(matcher.category_attributes.items(), 
                           key=lambda x: len(x[1]), reverse=True)[:5]
        for cat, attrs in sorted_cats:
            print(f"  {cat}: {len(attrs)} attributes")
        
        if matcher.category_mapping:
            print(f"\nLoaded {len(matcher.category_mapping)} category mappings and {len(matcher.regex_patterns)} regex patterns")
