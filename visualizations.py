import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict
import config
from data_processor import MedicalDataProcessor

class MedicalVisualizer:
    """Generate visualizations for medical data"""
    
    def __init__(self, processor: MedicalDataProcessor):
        self.processor = processor
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def create_all_visualizations(self) -> Dict[str, str]:
        """Create all visualizations and return file paths"""
        viz_paths = {}
        
        viz_paths['age_distribution'] = self.plot_age_distribution()
        viz_paths['gender_distribution'] = self.plot_gender_distribution()
        viz_paths['condition_frequency'] = self.plot_condition_frequency()
        viz_paths['age_gender_heatmap'] = self.plot_age_gender_heatmap()
        
        return viz_paths
    
    def plot_age_distribution(self) -> str:
        """Plot age distribution histogram"""
        df = self.processor.processed_df
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['age'].dropna(), bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Age', fontsize=12)
        ax.set_ylabel('Number of Patients', fontsize=12)
        ax.set_title('Patient Age Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        filepath = f"{config.CHARTS_DIR}/age_distribution.png"
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_gender_distribution(self) -> str:
        """Plot gender distribution pie chart"""
        df = self.processor.processed_df
        gender_counts = df['gender'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 8))
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        ax.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
               startangle=90, colors=colors, textprops={'fontsize': 12})
        ax.set_title('Gender Distribution', fontsize=14, fontweight='bold')
        
        filepath = f"{config.CHARTS_DIR}/gender_distribution.png"
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_condition_frequency(self) -> str:
        """Plot top medical conditions"""
        condition_freq = self.processor.get_condition_frequency()
        
        if len(condition_freq) == 0:
            # Create empty plot with message
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'No conditions data available', 
                   ha='center', va='center', fontsize=14)
            ax.axis('off')
        else:
            fig, ax = plt.subplots(figsize=(12, 6))
            condition_freq.plot(kind='barh', ax=ax, color='coral')
            ax.set_xlabel('Number of Patients', fontsize=12)
            ax.set_ylabel('Medical Condition', fontsize=12)
            ax.set_title('Top 10 Medical Conditions', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
        
        filepath = f"{config.CHARTS_DIR}/condition_frequency.png"
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_age_gender_heatmap(self) -> str:
        """Plot age-gender distribution heatmap"""
        age_gender_data = self.processor.get_age_gender_analysis()
        
        # Pivot for heatmap
        pivot_data = age_gender_data.pivot(index='age_group', 
                                           columns='gender', 
                                           values='count').fillna(0)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(pivot_data, annot=True, fmt='.0f', cmap='YlOrRd', 
                   cbar_kws={'label': 'Number of Patients'}, ax=ax)
        ax.set_title('Age Group vs Gender Distribution', fontsize=14, fontweight='bold')
        ax.set_xlabel('Gender', fontsize=12)
        ax.set_ylabel('Age Group', fontsize=12)
        
        filepath = f"{config.CHARTS_DIR}/age_gender_heatmap.png"
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def create_interactive_dashboard(self) -> go.Figure:
        """Create interactive Plotly dashboard"""
        df = self.processor.processed_df
        
        # Create subplots
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Age Distribution', 'Gender Distribution',
                          'Age Group Distribution', 'Patient Count by Gender & Age'),
            specs=[[{'type': 'histogram'}, {'type': 'pie'}],
                   [{'type': 'bar'}, {'type': 'bar'}]]
        )
        
        # Age histogram
        fig.add_trace(
            go.Histogram(x=df['age'].dropna(), name='Age', marker_color='skyblue'),
            row=1, col=1
        )
        
        # Gender pie
        gender_counts = df['gender'].value_counts()
        fig.add_trace(
            go.Pie(labels=gender_counts.index, values=gender_counts.values, name='Gender'),
            row=1, col=2
        )
        
        # Age group bar
        age_group_counts = df['age_group'].value_counts()
        fig.add_trace(
            go.Bar(x=age_group_counts.index, y=age_group_counts.values, 
                  marker_color='coral', name='Age Groups'),
            row=2, col=1
        )
        
        # Age-gender grouped bar
        age_gender_data = self.processor.get_age_gender_analysis()
        for gender in age_gender_data['gender'].unique():
            data = age_gender_data[age_gender_data['gender'] == gender]
            fig.add_trace(
                go.Bar(x=data['age_group'], y=data['count'], name=gender),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=True, 
                         title_text="Medical Patient Analysis Dashboard")
        
        return fig