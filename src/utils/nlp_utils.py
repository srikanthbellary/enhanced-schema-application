#!/usr/bin/env python3
"""
nlp_utils.py - NLP utilities for schema matching

This module provides natural language processing capabilities for schema matching,
including text embedding, similarity calculation, and attribute type detection.
"""

import os
import logging
import re
import json
from typing import Dict, List, Any, Optional, Union, Tuple, Set
import time
from functools import lru_cache
from collections import Counter
import numpy as np
from thefuzz import fuzz

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global flag to control model loading behavior
ENABLE_MODELS = True

# Try to import NLP models, with graceful fallback
try:
    if ENABLE_MODELS:
        from sentence_transformers import SentenceTransformer
        from transformers import pipeline
        MODEL_IMPORTS_SUCCESSFUL = True
        logger.info("Successfully imported NLP model libraries")
    else:
        MODEL_IMPORTS_SUCCESSFUL = False
        logger.info("NLP models disabled by configuration")
except ImportError:
    MODEL_IMPORTS_SUCCESSFUL = False
    logger.warning("NLP model libraries not available. Using fallback methods.")


class NLPProcessor:
    """
    Natural Language Processing utilities for schema matching.
    
    This class provides utilities for text embedding, similarity calculation,
    and attribute type detection to improve schema matching accuracy.
    """
    
    def __init__(self, 
                model_name: str = 'all-MiniLM-L6-v2', 
                enable_llm: bool = True,
                cache_dir: Optional[str] = None,
                base_threshold: float = 0.5,
                high_threshold: float = 0.8):
        """
        Initialize the NLP processor.
        
        Args:
            model_name: Name of the sentence transformer model to use
            enable_llm: Whether to enable the LLM for validation
            cache_dir: Directory for model caching
            base_threshold: Base threshold for similarity matching
            high_threshold: High threshold for confident matches
        """
        self.base_threshold = base_threshold
        self.high_threshold = high_threshold
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.enable_llm = enable_llm
        
        # Initialize models if available
        self.model = None
        self.llm = None
        self.model_loaded = False
        
        # Enhanced type detection patterns
        self.type_patterns = {
            'dimension': re.compile(r'\b\d+\.?\d*\s*[x×]\s*\d+\.?\d*\b'),
            'measurement': re.compile(r'\b\d+\.?\d*\s*(?:in|inch|inches|cm|mm|oz|lbs|kg|g)\b', re.IGNORECASE),
            'currency': re.compile(r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b'),
            'date': re.compile(r'\b\d{4}-\d{2}-\d{2}\b'),
            'numeric': re.compile(r'^\d+\.?\d*$'),
            'boolean': re.compile(r'^(?:true|false|yes|no|0|1)$', re.IGNORECASE),
            'categorical': re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b')
        }
        
        # Cache for value type detection
        self.value_cache = lru_cache(maxsize=1024)(self._detect_value_type)
        
        # Type similarity matrix for partial matches
        self.type_similarity = {
            ('numeric', 'measurement'): 0.8,
            ('measurement', 'numeric'): 0.8,
            ('categorical', 'text'): 0.9,
            ('text', 'categorical'): 0.9,
            ('dimension', 'measurement'): 0.7,
            ('measurement', 'dimension'): 0.7,
        }
        
        # Performance tracking
        self.timings = {}
        
        # Try to load models if imports were successful
        if MODEL_IMPORTS_SUCCESSFUL:
            self._load_models()
    
    def _load_models(self):
        """Load NLP models with performance tracking."""
        start_time = time.time()
        
        try:
            logger.info(f"Loading sentence transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir)
            
            if self.enable_llm:
                logger.info("Loading LLM for validation")
                self.llm = pipeline(
                    "text2text-generation",
                    model="google/flan-t5-base",
                    do_sample=True,
                    max_length=200,
                    temperature=0.3,
                    model_kwargs={"cache_dir": self.cache_dir} if self.cache_dir else {}
                )
            
            self.model_loaded = True
            load_time = time.time() - start_time
            logger.info(f"Models loaded successfully in {load_time:.2f} seconds")
            self.timings['model_loading'] = load_time
            
        except Exception as e:
            logger.error(f"Error loading NLP models: {str(e)}")
            self.model_loaded = False
    
    def _detect_value_type(self, sample_str: Any) -> str:
        """
        Detect the type of a value based on patterns.
        
        Args:
            sample_str: Value to analyze
            
        Returns:
            Detected type as string ('dimension', 'numeric', 'text', etc.)
        """
        # Convert to string and handle None
        if sample_str is None:
            return 'null'
            
        sample_str = str(sample_str)
        
        # Check against patterns
        for pattern_name, pattern in self.type_patterns.items():
            if pattern.search(sample_str):
                return pattern_name
                
        # Default to text
        return 'text'
    
    def batch_detect_types(self, values: List[Any], limit: int = 50) -> List[str]:
        """
        Detect types for a batch of values.
        
        Args:
            values: List of values to analyze
            limit: Maximum number of values to process
            
        Returns:
            List of detected types
        """
        start_time = time.time()
        
        # Take at most 'limit' values
        sample_values = values[:limit]
        
        # Detect types for each value
        detected_types = [self.value_cache(v) for v in sample_values]
        
        self.timings['type_detection'] = time.time() - start_time
        return detected_types
    
    def calculate_type_compatibility(self, 
                                    source_values: List[Any], 
                                    target_values: List[Any],
                                    limit: int = 50) -> float:
        """
        Calculate type compatibility between source and target value sets.
        
        Args:
            source_values: Source attribute values
            target_values: Target attribute values
            limit: Maximum number of values to compare
            
        Returns:
            Compatibility score between 0.0 and 1.0
        """
        if not source_values or not target_values:
            return 0.0
            
        # Get types for source and target values
        source_types = self.batch_detect_types(source_values, limit)
        target_types = self.batch_detect_types(target_values, limit)
        
        if not source_types or not target_types:
            return 0.0
            
        # Get most common types
        source_type_counter = Counter(source_types)
        target_type_counter = Counter(target_types)
        
        most_common_source_type = source_type_counter.most_common(1)[0][0]
        most_common_target_type = target_type_counter.most_common(1)[0][0]
        
        # Calculate percentage match
        source_type_percentage = source_type_counter[most_common_source_type] / len(source_types)
        target_type_percentage = target_type_counter[most_common_target_type] / len(target_types)
        
        # Direct match: same most common type
        if most_common_source_type == most_common_target_type:
            # Scale by type purity
            return min(source_type_percentage, target_type_percentage)
            
        # Partial match: check type similarity
        similarity_key = (most_common_source_type, most_common_target_type)
        if similarity_key in self.type_similarity:
            # Scale by type similarity and purity
            return self.type_similarity[similarity_key] * min(source_type_percentage, target_type_percentage)
            
        # No match
        return 0.0
    
    def get_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Get embeddings for a list of texts.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for embedding
            
        Returns:
            NumPy array of embeddings
        """
        start_time = time.time()
        
        # If model not loaded, use fallback
        if not self.model_loaded or not MODEL_IMPORTS_SUCCESSFUL:
            logger.warning("Model not loaded, using fallback embedding method")
            # Simple fallback: one-hot encoding of words
            embeddings = []
            for text in texts:
                # Basic bag of words representation
                words = set(re.findall(r'\w+', text.lower()))
                embeddings.append(list(words))
            self.timings['embedding_generation'] = time.time() - start_time
            return np.array(embeddings, dtype=object)
        
        # Use the transformer model
        try:
            embeddings = self.model.encode(
                texts, 
                batch_size=batch_size,
                show_progress_bar=False
            )
            self.timings['embedding_generation'] = time.time() - start_time
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            # Return empty array on error
            return np.array([])
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0.0 and 1.0
        """
        # If model not loaded, use fallback
        if not self.model_loaded or not MODEL_IMPORTS_SUCCESSFUL:
            # Use fuzzy string matching as fallback
            ratio = fuzz.ratio(text1.lower(), text2.lower()) / 100
            partial_ratio = fuzz.partial_ratio(text1.lower(), text2.lower()) / 100
            return max(ratio, partial_ratio)
        
        # Use embeddings for similarity
        try:
            # Get embeddings
            embeddings = self.get_embeddings([text1, text2])
            
            if len(embeddings) < 2:
                return 0.0
                
            # Calculate cosine similarity
            emb1 = embeddings[0]
            emb2 = embeddings[1]
            
            # Normalize vectors
            emb1_norm = np.linalg.norm(emb1)
            emb2_norm = np.linalg.norm(emb2)
            
            if emb1_norm == 0 or emb2_norm == 0:
                return 0.0
                
            # Cosine similarity
            similarity = np.dot(emb1, emb2) / (emb1_norm * emb2_norm)
            
            # Ensure in range [0, 1]
            return float(max(0.0, min(1.0, similarity)))
            
        except Exception as e:
            logger.error(f"Error calculating similarity: {str(e)}")
            return 0.0
    
    def calculate_hybrid_similarity(self, 
                                  source_attr: str, 
                                  target_attr: str,
                                  source_values: Optional[List[Any]] = None,
                                  target_values: Optional[List[Any]] = None) -> float:
        """
        Calculate hybrid similarity using semantic and fuzzy matching.
        
        Args:
            source_attr: Source attribute name
            target_attr: Target attribute name
            source_values: Optional list of source values for context
            target_values: Optional list of target values for context
            
        Returns:
            Hybrid similarity score between 0.0 and 1.0
        """
        # Calculate semantic similarity
        semantic_sim = self.calculate_semantic_similarity(source_attr, target_attr)
        
        # Calculate fuzzy similarity
        fuzzy_sim = max(
            fuzz.ratio(source_attr, target_attr) / 100, 
            fuzz.partial_ratio(source_attr, target_attr) / 100
        )
        
        # Check for subword matches
        source_words = set(re.findall(r'\w+', source_attr.lower()))
        target_words = set(re.findall(r'\w+', target_attr.lower()))
        
        shared_words = source_words.intersection(target_words)
        context_boost = 0.1 if shared_words else 0.0
        
        # Calculate type compatibility if values provided
        type_compatibility = 0.0
        if source_values and target_values:
            type_compatibility = self.calculate_type_compatibility(
                source_values, target_values
            )
        
        # Weight components based on attribute length and type compatibility
        weight_semantic = 0.5
        weight_fuzzy = 0.3
        weight_type = 0.2 if type_compatibility > 0 else 0.0
        
        # Adjust weights to sum to 1.0
        if weight_type == 0.0:
            weight_semantic = 0.6
            weight_fuzzy = 0.4
        
        # Calculate weighted score
        score = (
            weight_semantic * semantic_sim + 
            weight_fuzzy * fuzzy_sim + 
            weight_type * type_compatibility +
            context_boost
        )
        
        # Ensure score is in range [0, 1]
        return min(1.0, score)
    
    def llm_validation(self, 
                      source_attr: str, 
                      target_attr: str, 
                      source_samples: List[Any], 
                      target_samples: List[Any]) -> float:
        """
        Validate attribute mapping using LLM.
        
        Args:
            source_attr: Source attribute name
            target_attr: Target attribute name
            source_samples: Sample values from source attribute
            target_samples: Sample values from target attribute
            
        Returns:
            Validation score between 0.0 and 1.0
        """
        # Skip if LLM not enabled or loaded
        if not self.enable_llm or not self.model_loaded or not MODEL_IMPORTS_SUCCESSFUL:
            logger.info("LLM validation skipped (not enabled or not loaded)")
            return 0.0
            
        if not self.llm:
            logger.warning("LLM not available for validation")
            return 0.0
            
        # Prepare samples as strings
        source_samples_str = ", ".join(str(s) for s in source_samples[:3])
        target_samples_str = ", ".join(str(s) for s in target_samples[:3])
        
        # Create prompt
        prompt = f"""Analyze mapping feasibility between:
        Source: {source_attr} (Values: {source_samples_str})
        Target: {target_attr} (Values: {target_samples_str})

        Consider:
        1. Semantic relationship (0-1)
        2. Value format compatibility (0-1)
        3. Business context alignment (0-1)

        Output format:
        Score: [0.0-1.0]
        """
        
        try:
            # Generate response
            response = self.llm(prompt)[0]['generated_text']
            
            # Extract score
            score_match = re.search(r"Score:\s*([0-1]\.\d+)", response)
            score = float(score_match.group(1)) if score_match else 0.0
            
            # Ensure in range [0, 1]
            return min(max(score, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error in LLM validation: {str(e)}")
            return 0.0


# Helper functions for text normalization
def normalize_attribute_name(attr_name: str) -> str:
    """
    Normalize attribute name for better matching.
    
    Args:
        attr_name: Attribute name to normalize
        
    Returns:
        Normalized attribute name
    """
    if not attr_name:
        return ""
        
    # Convert to string
    attr_name = str(attr_name)
    
    # Convert to lowercase
    normalized = attr_name.lower()
    
    # Replace special characters with spaces
    normalized = re.sub(r'[^a-z0-9]', ' ', normalized)
    
    # Replace multiple spaces with single space
    normalized = re.sub(r'\s+', ' ', normalized)
    
    # Strip leading/trailing spaces
    normalized = normalized.strip()
    
    # Replace spaces with underscores
    normalized = normalized.replace(' ', '_')
    
    return normalized


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test NLP utilities")
    parser.add_argument("--source", help="Source attribute name", default="product_title")
    parser.add_argument("--target", help="Target attribute name", default="name")
    parser.add_argument("--enable-models", action="store_true", help="Enable loading of ML models")
    
    args = parser.parse_args()
    
    # Set global flag
    ENABLE_MODELS = args.enable_models
    
    # Create processor
    processor = NLPProcessor(enable_llm=args.enable_models)
    
    # Test attribute similarity
    similarity = processor.calculate_hybrid_similarity(args.source, args.target)
    print(f"Hybrid similarity between '{args.source}' and '{args.target}': {similarity:.4f}")
    
    # Test type detection
    test_values = ["100", "12.5", "10 x 20", "2021-01-01", "red", "true", "1 kg", "$123.45"]
    for value in test_values:
        value_type = processor._detect_value_type(value)
        print(f"Value: '{value}' -> Type: {value_type}")
    
    # Test with values
    source_values = ["iPhone 12 Pro", "Samsung Galaxy S21", "Google Pixel 6"]
    target_values = ["Apple iPhone 12", "Samsung S21 Ultra", "Pixel 6 Pro"]
    
    enhanced_similarity = processor.calculate_hybrid_similarity(
        args.source, args.target, source_values, target_values
    )
    print(f"Enhanced similarity with values: {enhanced_similarity:.4f}")
    
    # Test LLM validation if enabled
    if args.enable_models:
        llm_score = processor.llm_validation(
            args.source, args.target, source_values, target_values
        )
        print(f"LLM validation score: {llm_score:.4f}")
    
    # Print performance metrics
    print("\nPerformance metrics:")
    for phase, duration in processor.timings.items():
        print(f"- {phase}: {duration:.4f} seconds")
