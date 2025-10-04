from typing import TypedDict, Annotated, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage
import config
from data_processor import MedicalDataProcessor

# Define the state
class AnalysisState(TypedDict):
    """State for the medical analysis workflow"""
    raw_data: Dict[str, Any]
    statistics: Dict[str, Any]
    demographic_analysis: str
    condition_analysis: str
    pattern_insights: str
    final_report: str
    visualizations: Dict[str, str]
    error: str

class MedicalAnalysisAgent:
    """LangGraph-based medical analysis system"""
    
    def __init__(self):
        self.model = ChatGoogleGenerativeAI(
            model=config.MODEL_NAME,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS
        )
        self.processor = MedicalDataProcessor()
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AnalysisState)
        
        # Add nodes
        workflow.add_node("load_data", self.load_data)
        workflow.add_node("analyze_demographics", self.analyze_demographics)
        workflow.add_node("analyze_conditions", self.analyze_conditions)
        workflow.add_node("identify_patterns", self.identify_patterns)
        workflow.add_node("generate_report", self.generate_report)
        
        # Define edges
        workflow.set_entry_point("load_data")
        workflow.add_edge("load_data", "analyze_demographics")
        workflow.add_edge("analyze_demographics", "analyze_conditions")
        workflow.add_edge("analyze_conditions", "identify_patterns")
        workflow.add_edge("identify_patterns", "generate_report")
        workflow.add_edge("generate_report", END)
        
        return workflow.compile()
    
    def load_data(self, state: AnalysisState) -> AnalysisState:
        """Load and preprocess data"""
        try:
            self.processor.clean_data()
            stats = self.processor.get_statistics()
            
            state["raw_data"] = {
                "total_patients": stats['total_patients'],
                "demographics": stats['gender_distribution'],
                "age_distribution": stats['age_group_distribution']
            }
            state["statistics"] = stats
            return state
        except Exception as e:
            state["error"] = f"Data loading error: {str(e)}"
            return state
    
    def analyze_demographics(self, state: AnalysisState) -> AnalysisState:
        """Analyze patient demographics using AI"""
        try:
            stats = state["statistics"]
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a medical data analyst. Analyze the demographic data and provide insights."),
                ("human", """Analyze this patient demographic data:
                
Total Patients: {total}
Gender Distribution: {gender}
Age Group Distribution: {age_groups}
Average Age: {avg_age:.1f} years

Provide a brief demographic analysis with key insights.""")
            ])
            
            messages = prompt.format_messages(
                total=stats['total_patients'],
                gender=stats['gender_distribution'],
                age_groups=stats['age_group_distribution'],
                avg_age=stats['avg_age']
            )
            
            response = self.model.invoke(messages)
            state["demographic_analysis"] = response.content
            return state
            
        except Exception as e:
            state["error"] = f"Demographic analysis error: {str(e)}"
            return state
    
    def analyze_conditions(self, state: AnalysisState) -> AnalysisState:
        """Analyze medical conditions"""
        try:
            condition_freq = self.processor.get_condition_frequency()
            
            if len(condition_freq) == 0:
                state["condition_analysis"] = "No specific conditions identified in the dataset."
                return state
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a medical expert. Analyze these medical conditions and their prevalence."),
                ("human", """Analyze these medical conditions found in patient records:

{conditions}

Provide insights on:
1. Most common conditions
2. Potential correlations
3. Clinical significance
4. Risk factors to consider""")
            ])
            
            condition_text = "\n".join([f"- {cond}: {count} patients" 
                                       for cond, count in condition_freq.items()])
            
            messages = prompt.format_messages(conditions=condition_text)
            response = self.model.invoke(messages)
            state["condition_analysis"] = response.content
            return state
            
        except Exception as e:
            state["error"] = f"Condition analysis error: {str(e)}"
            return state
    
    def identify_patterns(self, state: AnalysisState) -> AnalysisState:
        """Identify patterns in patient data"""
        try:
            age_gender_data = self.processor.get_age_gender_analysis()
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a clinical researcher. Identify patterns and trends in medical data."),
                ("human", """Based on the demographic and condition analyses:

Demographic Insights:
{demographics}

Condition Analysis:
{conditions}

Identify:
1. Key patterns and trends
2. High-risk groups
3. Potential research areas
4. Clinical recommendations""")
            ])
            
            messages = prompt.format_messages(
                demographics=state["demographic_analysis"],
                conditions=state["condition_analysis"]
            )
            
            response = self.model.invoke(messages)
            state["pattern_insights"] = response.content
            return state
            
        except Exception as e:
            state["error"] = f"Pattern identification error: {str(e)}"
            return state
    
    def generate_report(self, state: AnalysisState) -> AnalysisState:
        """Generate comprehensive final report"""
        try:
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a senior medical data analyst. Create a comprehensive, 
                professional medical analysis report."""),
                ("human", """Create a comprehensive medical analysis report with the following sections:

DEMOGRAPHIC ANALYSIS:
{demographics}

CONDITION ANALYSIS:
{conditions}

PATTERN INSIGHTS:
{patterns}

Dataset Statistics:
- Total Patients: {total}
- Average Age: {avg_age:.1f} years

Generate a well-structured executive summary report with:
1. Executive Summary
2. Key Findings
3. Risk Assessment
4. Recommendations
5. Conclusion

Make it professional and actionable.""")
            ])
            
            messages = prompt.format_messages(
                demographics=state["demographic_analysis"],
                conditions=state["condition_analysis"],
                patterns=state["pattern_insights"],
                total=state["statistics"]["total_patients"],
                avg_age=state["statistics"]["avg_age"]
            )
            
            response = self.model.invoke(messages)
            state["final_report"] = response.content
            return state
            
        except Exception as e:
            state["error"] = f"Report generation error: {str(e)}"
            return state
    
    def run_analysis(self) -> Dict[str, Any]:
        """Run the complete analysis workflow"""
        initial_state = {
            "raw_data": {},
            "statistics": {},
            "demographic_analysis": "",
            "condition_analysis": "",
            "pattern_insights": "",
            "final_report": "",
            "visualizations": {},
            "error": ""
        }
        
        result = self.workflow.invoke(initial_state)
        return result