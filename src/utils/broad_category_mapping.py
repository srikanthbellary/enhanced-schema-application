#!/usr/bin/env python3
"""
broad_category_mapping.py - Utilities for mapping categories to broad categories

This module provides functions for loading and using the category to broad category mapping.
"""

import os
import pandas as pd
import logging
from typing import Dict, Optional

# Configure logging
logger = logging.getLogger(__name__)

class BroadCategoryMapper:
    """Utility class for mapping original categories to broad categories."""
    
    def __init__(self, csv_path: str = "BroadCategoriesCSV.csv"):
        """
        Initialize the mapper with the path to the mapping CSV.
        
        Args:
            csv_path: Path to the CSV file containing the mapping
        """
        self.csv_path = csv_path
        self.mapping = {}
        self.mapping_lower = {}  # Cache for lowercase keys
        self._load_mapping()
        
    def _load_mapping(self):
        """Load the mapping from the CSV file."""
        try:
            if not os.path.exists(self.csv_path):
                logger.warning(f"Broad category mapping file {self.csv_path} not found")
                return
                
            # Load CSV - expect columns: "Original Category" and "Broad Category"
            df = pd.read_csv(self.csv_path)
            
            # Validate columns
            if "Original Category" not in df.columns or "Broad Category" not in df.columns:
                logger.warning(f"CSV file {self.csv_path} does not have required columns")
                return
                
            # Create mapping
            for _, row in df.iterrows():
                original = row["Original Category"]
                broad = row["Broad Category"]
                
                if pd.notna(original) and pd.notna(broad):
                    orig_key = original.strip()
                    broad_value = broad.strip()
                    self.mapping[orig_key] = broad_value
                    self.mapping_lower[orig_key.lower()] = broad_value
            
            logger.info(f"Loaded {len(self.mapping)} category mappings")
            
        except Exception as e:
            logger.error(f"Error loading broad category mapping: {str(e)}")
            
    # Simple in-memory cache for frequently accessed categories 
    _category_cache = {}
            
    def get_broad_category(self, category: str) -> Optional[str]:
        """
        Get the broad category for a given category.
        
        Args:
            category: The original category
            
        Returns:
            The broad category, or None if not found
        """
        # Check cache first for best performance
        if category in self._category_cache:
            return self._category_cache[category]
            
        # Fast handling of non-string types
        if category is None:
            return None
            
        # Convert non-string types to string with minimal overhead
        if not isinstance(category, str):
            try:
                category = str(category)
                # Quick check for NaN string
                if category.lower() == "nan":
                    return None
            except:
                return None
            
        # Try direct lookup for best performance
        result = self.mapping.get(category)
        if result is not None:
            self._category_cache[category] = result
            return result
            
        # Case-insensitive lookup using pre-computed lowercase mapping
        category_lower = category.lower()
        result = self.mapping_lower.get(category_lower)
        if result is not None:
            self._category_cache[category] = result
            return result
                
        # Not found - cache negative result too
        self._category_cache[category] = None
        return None
        
# Create a singleton instance
_mapper = None

def get_mapper(csv_path: str = "BroadCategoriesCSV.csv") -> BroadCategoryMapper:
    """Get or create the singleton mapper instance."""
    global _mapper
    if _mapper is None:
        _mapper = BroadCategoryMapper(csv_path)
    return _mapper
    
def get_broad_category(category: str, csv_path: str = "BroadCategoriesCSV.csv") -> Optional[str]:
    """
    Get the broad category for a given original category.
    
    Args:
        category: Original category name
        csv_path: Path to the CSV file containing the mapping
        
    Returns:
        Broad category name or None if not found
    """
    mapper = get_mapper(csv_path)
    return mapper.get_broad_category(category)
