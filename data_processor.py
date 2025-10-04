import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple
import config

class MedicalDataProcessor:
    """Process and analyze medical patient data"""
    
    def __init__(self, data_path: str = config.DATA_PATH):
        self.df = pd.read_csv(data_path)
        self.processed_df = None
        
    def clean_data(self) -> pd.DataFrame:
        """Clean and preprocess the dataset"""
        df = self.df.copy()
        
        # Handle missing values
        df['age'] = pd.to_numeric(df['age'], errors='coerce')
        df['gender'] = df['gender'].fillna('Unknown')
        df['patient'] = df['patient'].fillna('No description available')
        
        # Standardize gender values
        gender_map = {
            'M': 'Male', 'F': 'Female', 'Male': 'Male', 
            'Female': 'Female', 'male': 'Male', 'female': 'Female'
        }
        df['gender'] = df['gender'].map(gender_map).fillna('Unknown')
        
        # Create age groups
        df['age_group'] = pd.cut(
            df['age'], 
            bins=config.AGE_BINS, 
            labels=config.AGE_LABELS,
            include_lowest=True
        )
        
        # Extract medical conditions from patient descriptions
        df['conditions'] = df['patient'].apply(self._extract_conditions)
        
        # Calculate text length
        df['description_length'] = df['patient'].str.len()
        
        self.processed_df = df
        return df
    
    def _extract_conditions(self, text: str) -> List[str]:
        """Extract medical conditions from patient description"""
        if pd.isna(text) or text == 'No description available':
            return []
        
        # Common medical keywords
        condition_keywords = [
            'diabetes', 'hypertension', 'cancer', 'tumor', 'infection',
            'pneumonia', 'fever', 'pain', 'disease', 'syndrome', 
            'disorder', 'injury', 'fracture', 'stroke', 'cardiac',
            'respiratory', 'failure', 'sepsis', 'bleeding', 'trauma'
        ]
        
        text_lower = text.lower()
        found_conditions = [kw for kw in condition_keywords if kw in text_lower]
        
        return found_conditions
    
    def get_statistics(self) -> Dict:
        """Get basic statistics about the dataset"""
        df = self.processed_df if self.processed_df is not None else self.df
        
        stats = {
            'total_patients': len(df),
            'avg_age': df['age'].mean(),
            'gender_distribution': df['gender'].value_counts().to_dict(),
            'age_group_distribution': df['age_group'].value_counts().to_dict() if 'age_group' in df.columns else {},
            'patients_with_similar_cases': df['similar_patients'].notna().sum(),
            'unique_articles': df['PMID'].nunique(),
            'avg_description_length': df['description_length'].mean() if 'description_length' in df.columns else 0
        }
        
        return stats
    
    def get_condition_frequency(self, top_n: int = config.TOP_CONDITIONS) -> pd.Series:
        """Get frequency of medical conditions"""
        if 'conditions' not in self.processed_df.columns:
            return pd.Series()
        
        all_conditions = [cond for conds in self.processed_df['conditions'] for cond in conds]
        return pd.Series(all_conditions).value_counts().head(top_n)
    
    def get_age_gender_analysis(self) -> pd.DataFrame:
        """Analyze age distribution by gender"""
        df = self.processed_df if self.processed_df is not None else self.df
        return df.groupby(['gender', 'age_group']).size().reset_index(name='count')
    
    def search_patients(self, condition: str = None, age_range: Tuple[int, int] = None, 
                       gender: str = None) -> pd.DataFrame:
        """Search patients by criteria"""
        df = self.processed_df if self.processed_df is not None else self.df
        filtered_df = df.copy()
        
        if condition:
            filtered_df = filtered_df[
                filtered_df['patient'].str.contains(condition, case=False, na=False)
            ]
        
        if age_range:
            filtered_df = filtered_df[
                (filtered_df['age'] >= age_range[0]) & 
                (filtered_df['age'] <= age_range[1])
            ]
        
        if gender:
            filtered_df = filtered_df[filtered_df['gender'] == gender]
        
        return filtered_df
    
    def get_sample_patients(self, n: int = 5) -> pd.DataFrame:
        """Get random sample of patients"""
        df = self.processed_df if self.processed_df is not None else self.df
        return df.sample(min(n, len(df)))