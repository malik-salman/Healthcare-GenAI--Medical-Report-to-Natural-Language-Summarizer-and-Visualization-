import streamlit as st
import pandas as pd
from datetime import datetime
import config
from data_processor import MedicalDataProcessor
from langraph_agents import MedicalAnalysisAgent
from visualizations import MedicalVisualizer

# Page configuration
st.set_page_config(
    page_title="Medical AI Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E88E5;
    }
    .stAlert {
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'report_data' not in st.session_state:
    st.session_state.report_data = None

# Title
st.markdown('<p class="main-header">🏥 Medical AI Analysis System</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/hospital.png", width=100)
    st.title("Navigation")
    page = st.radio("Select Page", 
                   ["📊 Dashboard", "🤖 AI Analysis", "🔍 Patient Search", "📈 Visualizations"])
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    This system uses **LangGraph** and **Gemini AI** to analyze medical patient data and generate comprehensive reports.
    
    **Features:**
    - AI-powered analysis
    - Interactive visualizations
    - Pattern recognition
    - Automated reporting
    """)

# Initialize processor
@st.cache_resource
def load_data():
    processor = MedicalDataProcessor()
    processor.clean_data()
    return processor

processor = load_data()

# Page: Dashboard
if page == "📊 Dashboard":
    st.markdown('<p class="sub-header">📊 Dataset Overview</p>', unsafe_allow_html=True)
    
    stats = processor.get_statistics()
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients", f"{stats['total_patients']:,}")
    with col2:
        st.metric("Average Age", f"{stats['avg_age']:.1f} years")
    with col3:
        st.metric("Unique Articles", f"{stats['unique_articles']:,}")
    with col4:
        st.metric("With Similar Cases", stats['patients_with_similar_cases'])
    
    st.markdown("---")
    
    # Data preview
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Gender Distribution")
        gender_df = pd.DataFrame(list(stats['gender_distribution'].items()), 
                                columns=['Gender', 'Count'])
        st.dataframe(gender_df, use_container_width=True)
    
    with col2:
        st.markdown("### Age Group Distribution")
        age_df = pd.DataFrame(list(stats['age_group_distribution'].items()), 
                             columns=['Age Group', 'Count'])
        st.dataframe(age_df, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### Sample Patient Records")
    sample_df = processor.get_sample_patients(5)[['patient_id', 'age', 'gender', 'title']]
    st.dataframe(sample_df, use_container_width=True)

# Page: AI Analysis
elif page == "🤖 AI Analysis":
    st.markdown('<p class="sub-header">🤖 AI-Powered Medical Analysis</p>', unsafe_allow_html=True)
    
    st.info("Click the button below to start AI analysis using LangGraph and Gemini AI.")
    
    if st.button("🚀 Start AI Analysis", type="primary"):
        with st.spinner("🔄 Running LangGraph workflow... This may take a minute."):
            try:
                agent = MedicalAnalysisAgent()
                result = agent.run_analysis()
                st.session_state.report_data = result
                st.session_state.analysis_complete = True
                st.success("✅ Analysis complete!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
    
    if st.session_state.analysis_complete and st.session_state.report_data:
        result = st.session_state.report_data
        
        st.markdown("---")
        
        # Display analysis results
        tabs = st.tabs(["📋 Executive Summary", "👥 Demographics", "🏥 Conditions", "🔬 Patterns"])
        
        with tabs[0]:
            st.markdown("### Executive Summary")
            st.markdown(result['final_report'])
            
            # Download report
            st.download_button(
                label="📥 Download Full Report",
                data=result['final_report'],
                file_name=f"medical_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
        
        with tabs[1]:
            st.markdown("### Demographic Analysis")
            st.markdown(result['demographic_analysis'])
            
            # Show statistics
            st.markdown("#### Key Statistics")
            stats_col1, stats_col2 = st.columns(2)
            with stats_col1:
                st.metric("Total Patients", result['statistics']['total_patients'])
                st.metric("Average Age", f"{result['statistics']['avg_age']:.1f} years")
            with stats_col2:
                gender_dist = result['statistics']['gender_distribution']
                st.write("**Gender Distribution:**")
                for gender, count in gender_dist.items():
                    st.write(f"- {gender}: {count}")
        
        with tabs[2]:
            st.markdown("### Medical Condition Analysis")
            st.markdown(result['condition_analysis'])
            
            # Show condition frequency
            condition_freq = processor.get_condition_frequency()
            if len(condition_freq) > 0:
                st.markdown("#### Top Conditions")
                condition_df = pd.DataFrame({
                    'Condition': condition_freq.index,
                    'Frequency': condition_freq.values
                })
                st.dataframe(condition_df, use_container_width=True)
        
        with tabs[3]:
            st.markdown("### Pattern Insights & Recommendations")
            st.markdown(result['pattern_insights'])

# Page: Patient Search
elif page == "🔍 Patient Search":
    st.markdown('<p class="sub-header">🔍 Advanced Patient Search</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        condition_search = st.text_input("Search by Condition", placeholder="e.g., diabetes, cancer")
    
    with col2:
        age_min = st.number_input("Min Age", min_value=0, max_value=120, value=0)
        age_max = st.number_input("Max Age", min_value=0, max_value=120, value=120)
    
    with col3:
        gender_search = st.selectbox("Gender", ["All", "Male", "Female", "Unknown"])
    
    if st.button("🔎 Search Patients"):
        # Apply filters
        age_range = (age_min, age_max) if age_min < age_max else None
        gender_filter = None if gender_search == "All" else gender_search
        
        results = processor.search_patients(
            condition=condition_search if condition_search else None,
            age_range=age_range,
            gender=gender_filter
        )
        
        st.markdown(f"### Found {len(results)} patients")
        
        if len(results) > 0:
            # Display results
            display_cols = ['patient_id', 'age', 'gender', 'title', 'patient']
            st.dataframe(results[display_cols], use_container_width=True)
            
            # Download results
            csv = results.to_csv(index=False)
            st.download_button(
                label="📥 Download Search Results (CSV)",
                data=csv,
                file_name=f"patient_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.warning("No patients found matching the criteria.")

# Page: Visualizations
elif page == "📈 Visualizations":
    st.markdown('<p class="sub-header">📈 Data Visualizations</p>', unsafe_allow_html=True)
    
    visualizer = MedicalVisualizer(processor)
    
    viz_type = st.selectbox(
        "Select Visualization Type",
        ["All Charts", "Age Distribution", "Gender Distribution", 
         "Condition Frequency", "Age-Gender Heatmap", "Interactive Dashboard"]
    )
    
    if st.button("📊 Generate Visualizations"):
        with st.spinner("Creating visualizations..."):
            try:
                if viz_type == "All Charts" or viz_type == "Age Distribution":
                    st.markdown("### Age Distribution")
                    path = visualizer.plot_age_distribution()
                    st.image(path, use_container_width=True)
                
                if viz_type == "All Charts" or viz_type == "Gender Distribution":
                    st.markdown("### Gender Distribution")
                    path = visualizer.plot_gender_distribution()
                    st.image(path, use_container_width=True)
                
                if viz_type == "All Charts" or viz_type == "Condition Frequency":
                    st.markdown("### Top Medical Conditions")
                    path = visualizer.plot_condition_frequency()
                    st.image(path, use_container_width=True)
                
                if viz_type == "All Charts" or viz_type == "Age-Gender Heatmap":
                    st.markdown("### Age Group vs Gender Heatmap")
                    path = visualizer.plot_age_gender_heatmap()
                    st.image(path, use_container_width=True)
                
                if viz_type == "Interactive Dashboard":
                    st.markdown("### Interactive Dashboard")
                    fig = visualizer.create_interactive_dashboard()
                    st.plotly_chart(fig, use_container_width=True)
                
                st.success("✅ Visualizations generated successfully!")
                
            except Exception as e:
                st.error(f"❌ Error generating visualizations: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>🏥 Medical AI Analysis System | Powered by LangGraph & Gemini AI</p>
    <p>Built with Streamlit | © 2025</p>
</div>
""", unsafe_allow_html=True)