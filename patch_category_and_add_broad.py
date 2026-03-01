#!/usr/bin/env python3
"""
patch_category_and_add_broad.py - Patches the codebase to handle filename-specific schema matching
and add broad category support from CSV mapping.
"""

import os
import sys
import re
import pandas as pd

# 1. First let's create a utility script to load and parse the BroadCategoriesCSV.csv
def create_broad_category_utility():
    broad_category_path = os.path.join('src', 'utils', 'broad_category_mapping.py')
    
    with open(broad_category_path, 'w') as f:
        f.write('''#!/usr/bin/env python3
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
                    self.mapping[original.strip()] = broad.strip()
            
            logger.info(f"Loaded {len(self.mapping)} category mappings")
            
        except Exception as e:
            logger.error(f"Error loading broad category mapping: {str(e)}")
            
    def get_broad_category(self, category: str) -> Optional[str]:
        """
        Get the broad category for a given original category.
        
        Args:
            category: Original category name
            
        Returns:
            Broad category name or None if not found
        """
        if not category:
            return None
            
        # Try direct lookup
        if category in self.mapping:
            return self.mapping[category]
            
        # Try case-insensitive lookup
        category_lower = category.lower()
        for orig, broad in self.mapping.items():
            if orig.lower() == category_lower:
                return broad
                
        # Not found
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
''')
    print(f"Created broad category utility at src/utils/broad_category_mapping.py")

# 2. Now let's patch the CategoryMatcher to improve schema matching
def patch_category_matcher():
    category_matcher_path = os.path.join('src', 'schema_application', 'category_matcher.py')
    
    # Read the current file
    with open(category_matcher_path, 'r') as f:
        content = f.read()
    
    # Add import for the broad category mapping
    import_statement = 'from src.utils.nlp_utils import NLPProcessor, normalize_attribute_name'
    broad_import = 'from src.utils.broad_category_mapping import get_broad_category'
    
    if import_statement in content and broad_import not in content:
        content = content.replace(
            import_statement, 
            f"{import_statement}\n{broad_import}"
        )
    
    # Add improved schema matching logic to identify_category method
    identify_pattern = r'def identify_category\(self, product_data: Dict\[str, Any\],[^{]*\{[^}]*\}'
    identify_match = re.search(identify_pattern, content, re.DOTALL)
    
    if identify_match:
        old_method = identify_match.group(0)
        
        # Create improved method with smart schema filename matching
        improved_method = old_method.replace(
            "# Try to map keycat to a schema using the category mapping",
            """
        # Try smart filename matching for schemas
        if keycat:
            # Try direct match
            if keycat in self.schemas:
                return keycat, 1.0
                
            # Try with _schema suffix
            schema_name = f"{keycat}_schema.json"
            if schema_name in self.schemas:
                return keycat, 1.0
                
            # Try with normalized name
            normalized_keycat = re.sub(r'[^a-zA-Z0-9]', '_', keycat)
            if normalized_keycat in self.schemas:
                return normalized_keycat, 0.95
                
            # Try with normalized name and _schema suffix
            schema_name = f"{normalized_keycat}_schema.json"
            if schema_name in self.schemas:
                return normalized_keycat, 0.95
                
            # Try a fuzzy match approach for schema filenames
            best_match = None
            best_score = 0
            
            # Normalize the keycat for matching
            keycat_normalized = re.sub(r'[^a-zA-Z0-9]', '_', keycat.lower())
            keycat_words = set(keycat_normalized.split('_'))
            
            # Try to find the best matching schema
            for schema_file in self.schemas.keys():
                # Skip non-json files
                if not schema_file.endswith('.json'):
                    continue
                    
                # Remove _schema.json suffix if present
                schema_name = schema_file.replace('_schema.json', '').replace('.json', '')
                
                # Normalize schema name for matching
                schema_normalized = schema_name.lower()
                schema_words = set(schema_normalized.split('_'))
                
                # Calculate word overlap
                common_words = keycat_words.intersection(schema_words)
                if common_words:
                    # Calculate score based on word overlap percentage
                    score = len(common_words) / max(len(keycat_words), len(schema_words))
                    
                    # Boost score for category-specific schemas
                    if 'category' in self.schemas.get(schema_file, {}):
                        category_in_schema = self.schemas[schema_file]['category']
                        if category_in_schema and keycat.lower() in category_in_schema.lower():
                            score += 0.2
                    
                    # Update best match if better score
                    if score > best_score and score > 0.5:  # Threshold of 50%
                        best_score = score
                        best_match = schema_name
            
            if best_match:
                logger.info(f"Found fuzzy match for keycat '{keycat}': {best_match} (score: {best_score:.2f})")
                return best_match, best_score
                
        # Try to map keycat to a schema using the category mapping"""
        )
        
        # Replace the old method with the improved one
        content = content.replace(old_method, improved_method)
    
    # Save the patched file
    with open(category_matcher_path, 'w') as f:
        f.write(content)
    
    print(f"Patched category matcher at {category_matcher_path}")

# 3. Finally, let's patch the SchemaApplier to add broad category to output
def patch_schema_applier():
    schema_applier_path = os.path.join('src', 'schema_application', 'schema_applier.py')
    
    # Read the current file
    with open(schema_applier_path, 'r') as f:
        content = f.read()
    
    # Add import for the broad category mapping
    if 'from src.utils.nlp_utils import NLPProcessor, normalize_attribute_name' in content:
        if 'from src.utils.broad_category_mapping import get_broad_category' not in content:
            content = content.replace(
                'from src.utils.nlp_utils import NLPProcessor, normalize_attribute_name',
                'from src.utils.nlp_utils import NLPProcessor, normalize_attribute_name\nfrom src.utils.broad_category_mapping import get_broad_category'
            )
    
    # Add broad category to the transform_data method
    transform_pattern = r'def _transform_data\(self, product_data: Dict\[str, Any\],[^{]*\{[^}]*result\s*=\s*\{[^}]*\}'
    transform_match = re.search(transform_pattern, content, re.DOTALL)
    
    if transform_match:
        old_result_init = transform_match.group(0)
        
        # Add broad category to schema info in result
        new_result_init = old_result_init.replace(
            '"timestamp": datetime.datetime.now().isoformat()',
            '"timestamp": datetime.datetime.now().isoformat(),\n                "broad_category": get_broad_category(category)'
        )
        
        # Replace in content
        content = content.replace(old_result_init, new_result_init)
    
    # Save the patched file
    with open(schema_applier_path, 'w') as f:
        f.write(content)
    
    print(f"Patched schema applier at {schema_applier_path}")

# Run the patches
if __name__ == "__main__":
    # Create necessary directories
    os.makedirs(os.path.join('src', 'utils'), exist_ok=True)
    
    # Apply patches
    create_broad_category_utility()
    patch_category_matcher()
    patch_schema_applier()
    
    print("\nPatches applied successfully. The codebase now:")
    print("1. Handles schema files with different filename formats")
    print("2. Adds broad category attribute to output JSON based on BroadCategoriesCSV.csv")
    print("\nMake sure BroadCategoriesCSV.csv is in the project root directory.")
    print("You can now run your processing script with your data.")
